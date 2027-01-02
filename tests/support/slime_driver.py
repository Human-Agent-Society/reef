"""A Slime component whose driver processes train nothing, for tests and for the service processes that a test starts.

The component needs Ray, so importing this module skips a test module where Ray is missing.
"""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.training_jobs import JobStatus
from reef.storage.data.training_job import TrainingJob
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend.component import SlimeTrainingComponent
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.slime_stack import batch_for, parameters, worker_args

SETTINGS = SlimeSettings(
    arguments=("--seq-length=4096", "--hf-checkpoint=/models/test"),
    execution={"execution": {"training": "ray"}},
    ray_address="ray://head:10001",
    namespace="test",
)
#: ``driver.main`` over a runner that trains nothing. The runner saves one checkpoint for each job, as
#: ``SlimeJobRunner`` does, and adds a line ``<process ID> <event>`` to ``driver-events`` in the component's save root
#: when it starts, trains and closes. Its start replaces the handler of SIGTERM, as Ray can. It copies the file of the
#: last ``--megatron-config-path``, which Slime reads, to ``parsed-role-config`` in its first job's directory. An empty
#: file in the job's directory, the driver's working directory, changes a job: ``lost-worker`` fails the check of the
#: workers, ``skipping`` saves no checkpoint, ``failing`` stops the job after its training started, and the workers'
#: release hangs with ``stuck`` and raises with ``failing-close``. With ``leaving-child`` the job starts a process that
#: outlives the driver, and adds the event ``child <process ID>``. While ``held-start`` exists, the driver writes the
#: file ``starting`` after the component started it, and does not start its workers. While ``hanging`` exists, the job
#: trains and does not end. While ``held-close`` exists, the workers' release waits after the event ``closing``. Two
#: files change the process before it is ready: ``failing-import`` ends it, and while ``held-import`` exists, it writes
#: the file ``importing`` and waits. It writes the file ``ended`` when ``driver.main`` ends.
REUSABLE_DRIVER = """
import os, signal, subprocess, sys, time, types
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.dataset import save_root

class Runner:
    def __init__(self, settings, job, directory):
        paths = dict(a[2:].split("=", 1) for a in settings.arguments if a.startswith("--save"))
        self.starts, self.megatron = save_root(paths["save-hf"]) / "reef-starts", Path(paths["save"])
        self.events = directory.parent.parent / "driver-events"
        held = SlimeStart.read(Path(job.start)).rollout_id
        self.next_rollout_id = 0 if held is None else held + 1
        role_configs = [a.split("=", 1)[1] for a in settings.arguments if a.startswith("--megatron-config-path=")]
        if role_configs:
            (directory / "parsed-role-config").write_text(Path(role_configs[-1]).read_text())
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(70))
        self.record("start")

    def record(self, event):
        with open(self.events, "a") as events:
            events.write(f"{os.getpid()} {event}\\n")

    def prepare_next_job(self):
        if Path("lost-worker").exists():
            raise RuntimeError("a training worker died")

    def run(self, job, directory):
        print("training", job.job_id)
        if Path("skipping").exists():
            return {"skipped": 1}
        rollout_id = self.next_rollout_id
        write_json(directory / "rollout.json", {"rollout_id": rollout_id, "step": 2})
        self.record(f"train {job.job_id}")
        if Path("leaving-child").exists():
            # The child inherits each descriptor that the driver does not keep for itself.
            child = subprocess.Popen(["sleep", "600"], close_fds=False, start_new_session=True)
            self.record(f"child {child.pid}")
        if Path("failing").exists():
            raise RuntimeError("the training step failed")
        while Path("hanging").exists():
            time.sleep(0.01)
        start = self.starts / f"rollout_{rollout_id}"
        SlimeStart(rollout_id, None, {}, None).write(start)
        (self.megatron / f"iter_{rollout_id:07d}").mkdir(parents=True)
        (self.megatron / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
        write_json(directory / "checkpoints.json", {"checkpoints": [
            {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {}}]})
        self.next_rollout_id += 1
        return {"rollout_id": rollout_id}

    def close(self):
        if Path("stuck").exists():
            self.record("stuck")
            time.sleep(600)
        if Path("held-close").exists():
            self.record("closing")
            while Path("held-close").exists():
                time.sleep(0.01)
        self.record("close")
        if Path("failing-close").exists():
            raise RuntimeError("the workers did not end")

class SlimeWorkers:
    # Before the start there is nothing to release.
    is_released, has_closed, runner = True, False, None

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        self.runner = Runner(settings, job, directory)
        return self.runner

    def close(self):
        if not self.has_closed:
            self.has_closed = True
            if self.runner is not None:
                self.runner.close()
            self.is_released = True

runner = types.ModuleType("reef.train.slime_backend.runner")
runner.SlimeWorkers = SlimeWorkers
sys.modules[runner.__name__] = runner
from reef.train.slime_backend import driver

read_job = driver.read_job

def held_read_job(directory):
    while Path("held-start").exists():
        Path("starting").touch()
        time.sleep(0.01)
    return read_job(directory)

driver.read_job = held_read_job
if Path("failing-import").exists():
    raise ImportError("a library is missing")
while Path("held-import").exists():
    Path("importing").touch()
    time.sleep(0.01)
print("the imports ended")
try:
    driver.main()
finally:
    Path("ended").touch()
"""
#: The start of a driver's script that does not call ``driver.main``. As that call, it reports the ready process, waits
#: for its start and then writes its output to the job's log.
STANDBY = """
import os, sys
os.write(int(sys.argv[3]), b"\\n")
os.close(int(sys.argv[3]))
if not sys.stdin.readline():
    sys.exit()
with open("driver.log", "ab") as log:
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
"""


#: ``hold`` for the process of a disposal, whose working directory is the save root. While ``held-disposal`` exists
#: there, the call writes the file ``disposing`` and does not return. With ``short-deadline`` it leaves 1 second of the
#: deadline that the disposal set. It sets none itself.
HOLD = """
import signal, time
from pathlib import Path

def hold():
    while Path("held-disposal").exists():
        Path("disposing").touch()
        if Path("short-deadline").exists() and signal.getitimer(signal.ITIMER_REAL)[0] > 2:
            signal.alarm(1)
        time.sleep(0.01)
"""
#: A module in place of Ray, as ``ray.py`` in the save root, for the real command of a disposal. Its import calls
#: ``hold``. It has no ``init``, so a disposal that goes on after that call fails and never reaches a Ray cluster.
HELD_RAY = HOLD + "hold()\n"
#: ``disposal.main`` without a Ray cluster. The disposal of the session calls ``hold``, and then adds the event
#: ``disposed`` to ``driver-events`` in the save root. With ``leaving-child`` it starts a process that outlives it, and
#: adds the event ``child <process ID>`` first.
SERVING_DISPOSAL = (
    HOLD
    + """
import os, subprocess
import ray
from reef.train.slime_backend import disposal, runner

def dispose_serving(session, timeout_s):
    hold()
    with open("driver-events", "a") as events:
        if Path("leaving-child").exists():
            # The child inherits each descriptor that the disposal does not keep for itself.
            child = subprocess.Popen(["sleep", "600"], close_fds=False, start_new_session=True)
            events.write(f"{os.getpid()} child {child.pid}\\n")
        events.write(f"{os.getpid()} disposed\\n")

ray.init = lambda **options: None
ray.shutdown = lambda: None
runner.dispose_serving = dispose_serving
runner.retire_lease = lambda lease, nodes: None
disposal.main()
"""
)


class ScriptedComponent(SlimeTrainingComponent):
    """The component with a driver that runs ``script`` on the job's directory, after ``STANDBY`` unless the script
    calls ``driver.main``. The script ``disposal`` disposes the serving session, with the arguments of the real
    command. With None, the real command runs."""

    script = REUSABLE_DRIVER
    disposal: str | None = SERVING_DISPOSAL

    def driver_command(self, directory: Path) -> list[str]:
        start = "" if "driver.main()" in self.script else STANDBY
        return [sys.executable, "-c", start + self.script, str(directory)]

    def dispose_command(self, lease: str, *, keeps_record: bool) -> list[str]:
        command = super().dispose_command(lease, keeps_record=keeps_record)
        if self.disposal is None:
            return command
        # The arguments of the real command, after its ``-m`` and the module.
        return [sys.executable, "-c", self.disposal, *command[3:]]


def stub_slime_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Slime's parse of the deployment's arguments, without Slime: the arguments it got, in ``calls``."""
    calls: list[tuple[str, ...]] = []

    def prepare(arguments, **options):
        calls.append(tuple(arguments))
        # Slime keeps the checkpoint paths as written.
        paths = dict(
            argument[2:].split("=", 1) for argument in arguments if argument.startswith(("--save=", "--save-hf="))
        )
        roots = {"save": paths["save"], "save_hf": paths["save-hf"]} if paths else {}
        # The model as written: the last --hf-checkpoint, or none for a deployment that names none.
        models = [argument.split("=", 1)[1] for argument in arguments if argument.startswith("--hf-checkpoint=")]
        model = models[-1] if models else None
        args = worker_args(tmp_path, megatron_lora_rank=0, hf_checkpoint=model, **roots)
        args.keep_old_actor = "--keep-old-actor" in arguments
        args.ref_update_interval = 4 if "--ref-update-interval=4" in arguments else None
        # Slime sets these itself for a save root without a checkpoint, as in the service.
        args.no_load_optim = args.no_load_rng = args.finetune = True
        # As finalize_reef_slime_args does: Slime calls Reef's own hooks, which call the deployment's.
        args.custom_megatron_init_path = "reef.initialize"
        args.custom_megatron_before_train_step_hook_path = "reef.before_step"
        for argument in arguments:
            if argument.startswith("--megatron-config-path="):
                args.megatron_config_path = argument.split("=", 1)[1]
        return args, None

    monkeypatch.setattr(slime_component, "prepare_slime_arguments", prepare)
    monkeypatch.setattr(argument_module, "prepare_slime_arguments", prepare)
    # The job's loss family keeps the parsed arguments as they are.
    monkeypatch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
    monkeypatch.setattr(
        slime_component,
        "prepare_checkpoint_storage",
        lambda args, retention, check_capacity=True, jobs_root=None, reconcile=False: None,
    )
    # The LoRA module loads Megatron's LoRA stack; the component reads only whether the actor trains one.
    lora = types.ModuleType("reef.train.slime_backend.reef_adapters.megatron.lora")
    vars(lora)["megatron_lora_enabled"] = lambda args: False
    monkeypatch.setitem(sys.modules, lora.__name__, lora)
    return calls


def new_service() -> ScriptedComponent:
    """A component whose drivers run ``REUSABLE_DRIVER``, without its job thread, as after a restart of the service."""
    return ScriptedComponent(SETTINGS)


def sft_job(component: SlimeTrainingComponent, job_id: str = "job-0", start: str | None = None) -> TrainingJob:
    return TrainingJob(
        job_id,
        "slime",
        start or component.base_start,
        job_data_ref(batch_for(0)),
        parameters("sft"),
        scenario="s",
    )


def ran(component: SlimeTrainingComponent, job: TrainingJob) -> JobStatus:
    """Submit ``job`` to a component without a job thread, run it to its end in this thread and return its status."""
    component.submit(job)
    component.run_job(component.queue.popleft())
    return component.status(job.job_id)


def ended(component: SlimeTrainingComponent, job: TrainingJob) -> JobStatus:
    """Submit ``job`` and return its status once it ended."""
    component.submit(job)
    wait_until(lambda: component.status(job.job_id).state != "running")
    return component.status(job.job_id)


def continuing_job(component: SlimeTrainingComponent, previous: str, job_id: str) -> TrainingJob:
    """The job that continues the last checkpoint of the job ``previous``, as Reef submits it."""
    start = component.status(previous).checkpoints[-1].path
    return replace(sft_job(component, job_id, start), previous_job_id=previous)
