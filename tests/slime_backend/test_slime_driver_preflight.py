"""Checks of a save root before a Slime job starts, and a second training worker that continues a job."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE, job_kind
from reef.protocol.training.job_data import JobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.durable_files import write_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.local_jobs import JOB_FILE, RESULT_FILE
from reef.train.service.worker import TrainingJobWorker
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE
from reef.train.slime_backend.jobs import UNRELEASED_DRIVER_FILE
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.slime_driver import SETTINGS, ScriptedComponent, sft_job, stub_slime_parser
from tests.support.slime_driver_checks import Component, driver_events
from tests.support.slime_stack import parameters, worker_args


def write_slime_stub_dir(directory: Path) -> Path:
    """Write minimal fallback stub modules for missing optional Slime dependencies into ``directory``."""
    files = {
        "wandb": {"wandb.py": ""},
        "sglang": {
            "sglang/__init__.py": "",
            "sglang/srt/__init__.py": "",
            "sglang/srt/server_args.py": "class ServerArgs:\n    pass\n",
        },
        "sglang_router": {
            "sglang_router/__init__.py": "",
            "sglang_router/launch_router.py": "class RouterArgs:\n    pass\n",
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    for package, modules in files.items():
        spec = importlib.util.find_spec(package)
        # Earlier tests call install_slime_parser_stubs(), which leaves ModuleSpec(name, loader=None) in sys.modules
        # with no submodule_search_locations; child processes do not inherit those in-memory stubs.
        if spec is not None and (spec.loader is not None or spec.submodule_search_locations is not None):
            continue
        for rel_path, content in modules.items():
            path = directory / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return directory


COLOCATED_CANCEL_DRIVER = r"""
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
import ray

from slime.ray.placement_group import RolloutStartup
from slime.ray.rollout import RolloutManager
from slime.ray.training_recovery import RECOVERY_NAMESPACE
from reef.train.slime_backend import driver, runner as slime_runner
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, RetentionSettings
from reef.train.slime_backend.rollout_group import SERVING_FILE, SlimeRolloutGroup
from reef.train.slime_backend.runner import SlimeJobRunner

SlimeJobRunner.start_jobs = lambda self: None
root = Path(sys.argv[1]).parent.parent
colocated = @COLOCATED@
namespace = @NAMESPACE@
session = f"rollout:{namespace}"

def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if (root / "generating").exists():
        raise RuntimeError("the next job reached its rollout")
    (root / "generating").touch()
    time.sleep(600)

class Manager(RolloutManager.__ray_metadata__.modified_class):
    def __init__(self, serving):
        self.args = SimpleNamespace(
            rollout_batch_size=1,
            load_debug_rollout_data=None,
            rollout_data_transport="ray",
            ci_test=False,
            use_fault_tolerance=False,
        )
        self.serving, self.recovery, self.servers, self.data_source = serving, None, {}, [0, 1]
        self.batch_builder, self.generate_rollout = SimpleNamespace(), generate_rollout
        self._recovery_admission_was_paused = self.weight_version = None

class Serving:
    def health_monitoring_pause(self):
        pass

    def health_monitoring_resume(self):
        return {}

    def detach_training(self, job_id, timeout=None):
        pass

    def dispose(self, timeout=None):
        count_file = root / "disposed_count"
        count = int(count_file.read_text()) if count_file.exists() else 0
        count_file.write_text(str(count + 1))

class TrainGroup:
    train_parallel_config = {"dp_size": 1}

    def set_rollout_manager(self, rollout_manager):
        pass

    def update_weights(self):
        pass

    def async_train(self, rollout_id, rollout_data_ref, external_data=None):
        return [{"train/loss": 0.5}]

    def async_pop_metrics(self):
        return [{}]

    def save_model(self, rollout_id, force_sync=False):
        pass

    def release(self):
        pass

class Workers:
    is_released, runner = True, None

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        ray.init(
            address="@ADDRESS@",
            namespace=namespace,
            log_to_driver=False,
            runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"]}},
        )
        slime_runner.serving_session = lambda args: session
        slime_runner.retire_lease = lambda lease, nodes: None
        serving_file = root / SERVING_FILE
        lease = slime_runner.serving_record(SimpleNamespace(), root)
        options = dict(num_cpus=0, num_gpus=0, namespace=RECOVERY_NAMESPACE, lifetime="detached", get_if_exists=True)
        owner = ray.remote(Serving).options(name=f"{session}:serving", **options).remote()
        manager = ray.remote(Manager).options(name=session, **options).remote(owner)
        startup = RolloutStartup(SimpleNamespace(rollout_cleanup_timeout=60), manager=manager, serving=owner)
        group = SlimeRolloutGroup(
            startup,
            colocated=colocated,
            router_url="http://unused",
            serving_file=serving_file,
            lease=lease,
        )
        scenario_root = save_root([a for a in settings.arguments if a.startswith("--save-hf=")][-1].split("=", 1)[1])
        source = scenario_root / "source-hf"
        source.mkdir(parents=True, exist_ok=True)
        args = SlimeArguments(
            loss_family="slime",
            loss_type="policy_loss",
            advantage_estimator="grpo",
            rewards_normalization=True,
            n_samples_per_prompt=2,
            rollout_batch_size=1,
            over_sampling_batch_size=None,
            group_rm=False,
            reward_key=None,
            custom_generate_function_path=None,
            data_source_path=None,
            rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
            partial_rollout=False,
            dynamic_sampling_filter_path=None,
            rollout_top_p=1.0,
            use_rollout_routing_replay=False,
            log_passrate=False,
            use_score_centering=False,
            compute_advantages_and_returns=False,
            use_rollout_logprobs=False,
            custom_rollout_data_keys=("producing_artifact_ids",),
            reef_rollout_tensor_dtypes={},
            reef_external_batch_keys=(),
            reef_rollout_log_skip_keys=(),
            score_centering=False,
            global_batch_size=1,
            num_steps_per_rollout=1,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            hf_checkpoint=str(scenario_root / "model"),
            megatron_lora_rank=0,
            megatron_lora_alpha=8,
            megatron_lora_target_modules=None,
            save_hf=str(scenario_root / "hf" / "{rollout_id}"),
            save=str(scenario_root / "megatron"),
            load=None,
            megatron_to_hf_mode="raw",
            ref_load=None,
            start_rollout_id=0,
            use_critic=False,
            critic_save=None,
            critic_save_interval=1,
            critic_steps_per_actor=None,
            num_critic_only_steps=0,
            decoupled_lr=None,
            megatron_config_path=None,
            no_load_optim=False,
        )
        storage = CheckpointStorage(
            RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0),
            hf_template=args.save_hf,
            megatron_root=scenario_root / "megatron",
            critic_root=None,
            source_hf=source,
            measure=lambda path: 1,
            disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
            critic_save_interval=1,
            saves_optimizer=True,
        )
        processor = TrainingBatchProcessor(
            SlimeArguments(custom_rollout_data_keys=(), reef_rollout_tensor_dtypes={}, use_dynamic_batch_size=True),
            {"dp_size": 1, "vpp_size": 1},
        )
        self.runner = SlimeJobRunner(
            args,
            TrainGroup(),
            None,
            batch_processor=processor,
            storage=storage,
            lora=False,
            loss_family="slime",
            rollout_group=group,
        )
        return self.runner

    def close(self):
        if self.runner is not None and not self.is_released:
            self.runner.close()
            ray.shutdown()
            self.is_released = True

driver.SlimeWorkers = Workers
driver.main()
"""


@pytest.mark.parametrize("colocated", [False, True], ids=["separate", "colocated"])
def test_a_cancel_during_generation_leaves_the_deployment_able_to_train(
    tmp_path, monkeypatch, colocated, request
) -> None:
    ray = pytest.importorskip("ray")
    pytest.importorskip("slime")
    stub_dir = write_slime_stub_dir(tmp_path / "slime-stubs")
    existing_pythonpath = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*existing_pythonpath, str(stub_dir)]))
    stub_slime_parser(tmp_path, monkeypatch)
    namespace = f"slime-cancel-{colocated}"
    # Release this cluster even if closing the component reports a worker failure.
    request.addfinalizer(ray.shutdown)
    address = ray.init(num_cpus=2, include_dashboard=False, object_store_memory=80_000_000).address_info["address"]
    arguments = (*SETTINGS.arguments, f"--save={tmp_path}/megatron", f"--save-hf={tmp_path}/hf/{{rollout_id}}")
    component = ScriptedComponent(replace(SETTINGS, arguments=arguments))
    component.script = (
        COLOCATED_CANCEL_DRIVER.replace("@COLOCATED@", str(colocated))
        .replace("@NAMESPACE@", repr(namespace))
        .replace("@ADDRESS@", address)
    )
    (tmp_path / "prompts.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    parameters = {"objective": "slime_dataset", "dataset": {"path": str(tmp_path / "prompts.jsonl")}}

    def dataset_job(job_id: str, scenario: str):
        data = job_data_ref(JobData("empty", ()))
        return replace(sft_job(component, job_id), data=data, parameters=parameters, scenario=scenario)

    try:
        component.submit(dataset_job("job-0", "math"))
        deadline = time.monotonic() + 60
        component.start_jobs()
        while not (component.root / "generating").exists():
            status = component.status("job-0")
            if status.state != "running" or time.monotonic() >= deadline:
                log_path = component.job_directory("job-0") / "driver.log"
                detail = log_path.read_text()[-3000:] if log_path.exists() else (status.error or "no driver.log")
                raise AssertionError(f"job-0 did not reach generation ({status.state}): {detail}")
            time.sleep(0.1)
        started = time.monotonic()
        component.cancel("job-0")
        component.submit(dataset_job("job-1", "math"))
        while (status := component.status("job-1")).state == "running":
            assert time.monotonic() < started + 45
            time.sleep(0.1)
        assert component.driver_owner.release_failure is None
        assert not (component.root / UNRELEASED_DRIVER_FILE).exists()
        assert "the next job reached its rollout" in (status.error or "")
        if colocated:
            assert (component.root / "disposed_count").read_text() == "1"
        else:
            assert not (component.root / "disposed_count").exists()

        component.submit(dataset_job("job-2", "code"))
        while (code_status := component.status("job-2")).state == "running":
            assert time.monotonic() < started + 45
            time.sleep(0.1)
        assert component.driver_owner.release_failure is None
        assert "the next job reached its rollout" in (code_status.error or "")
    finally:
        component.driver_owner.release_failure = None
        component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=16, deadline=None)
@given(
    completed=st.integers(0, 3),
    pending=st.sampled_from(["none", "actor", "export"]),
    weights=st.binary(min_size=1, max_size=128),
)
@example(0, "none", b"a")
@example(1, "none", b"b")
@example(1, "actor", b"c")
@example(0, "actor", b"d")
@example(0, "export", b"e")
def test_only_the_first_unpublished_save_can_be_discarded_for_a_new_base_job(completed, pending, weights):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        check_base_submission(Path(root), patch, completed, pending, weights)


def check_base_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: int, pending: str, weights: bytes
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        MEGATRON_TRACKER,
        latest_megatron_iteration,
        write_hf_export_marker,
    )
    from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

    real_prepare_storage = slime_runner.prepare_checkpoint_storage
    component = Component(SETTINGS)
    job0 = sft_job(component, "job-0")
    job1 = sft_job(component, "job-1")
    save_root = component.save_root_of(job1)
    root_args = component.save_root_args(save_root)
    source_hf = tmp_path / "source-hf"
    source_hf.mkdir(parents=True, exist_ok=True)
    (source_hf / "model.safetensors").write_bytes(b"0" * 4096)
    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)
    storage = CheckpointStorage(
        retention,
        hf_template=root_args.save_hf,
        megatron_root=root_args.save,
        source_hf=source_hf,
        disk_usage=lambda _path: Namespace(total=1 << 40, used=0, free=1 << 40),
        jobs_root=component.jobs_root,
    )
    owner_dir = component.job_directory(job0.job_id)
    owner_dir.mkdir(parents=True, exist_ok=True)

    tracker = storage.megatron_root / MEGATRON_TRACKER
    count = completed + int(pending != "none")
    if not count:
        tracker.parent.mkdir(parents=True, exist_ok=True)
        tracker.write_text("0")
    for rollout in range(count):
        with storage.admit(rollout_id=rollout):
            if rollout == count - 1:
                storage.begin_save(job0.job_id, rollout, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(rollout)
            actor.mkdir(parents=True)
            (actor / "weights").write_bytes(weights)
            tracker.write_text(str(rollout))
            if rollout < completed or pending == "export":
                hf.mkdir(parents=True)
                (hf / "model.safetensors").write_bytes(weights)
                write_hf_export_marker(hf, rollout)
            if rollout < completed:
                storage.complete(job0.job_id, rollout, reward=0.5)

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in save_root.rglob("*") if p.is_file()}

    before = snapshot()
    assert storage.intent_path.exists() is bool(count)

    def rejected():
        with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
            component.submit(job1)
        assert not (component.job_directory(job1.job_id) / JOB_FILE).exists()
        assert snapshot() == before

    rejected()
    write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    if completed or pending == "none":
        rejected()
        return

    with pytest.raises(ValueError, match="startup weights hold no optimizer state"):
        component.submit(replace(job1, parameters={**parameters("sft"), "load_optimizer_state": True}))
    component.submit(job1)
    assert snapshot() == before
    assert latest_megatron_iteration(storage.megatron_root) == 0
    # The strict launch check still rejects while the tracker exists.
    strict_params = SlimeJobParameters.from_parameters(job1.parameters, is_submitted=True)
    with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
        component.check_start(job1, strict_params, defer_terminal_intent=False)

    # Once worker release is confirmed and driver_lock is held, check_launch reconciles and passes.
    import copy

    launch_args = copy.copy(root_args)
    launch_args.hf_checkpoint = str(source_hf)
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", real_prepare_storage)
    monkeypatch.setattr(slime_component, "job_slime_arguments", lambda *_a, **_kw: (launch_args, None, retention))
    files = slime_component.DriverFiles(None, component.save_root_settings(save_root, source_hf), None)
    driver_lock = driver_handoff.locked_file(component.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        component.driver_owner.driver_lock = driver_lock
        component.driver_owner.check_driver_record()
        component.check_launch(job1, files)
    finally:
        component.driver_owner.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf.exists()
    assert not actor.exists()
    assert latest_megatron_iteration(storage.megatron_root) is None


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(terminal=st.booleans(), chunks=st.lists(st.binary(min_size=1, max_size=128), min_size=2, max_size=6))
@example(False, [b"first", b"-second"])
@example(True, [b"first", b"-second"])
def test_repeated_preflights_preserve_live_writes_until_confirmed_release(terminal, chunks):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        check_live_writes(Path(root), patch, terminal, chunks)


def check_live_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool, chunks: list[bytes]) -> None:
    import copy

    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        MEGATRON_TRACKER,
        latest_megatron_iteration,
        pending_scheduler_path,
    )
    from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

    real_prepare_storage = slime_runner.prepare_checkpoint_storage
    source_hf = tmp_path / "source-hf"
    source_hf.mkdir(parents=True, exist_ok=True)
    (source_hf / "model.safetensors").write_bytes(b"0" * 4096)
    save_hf = str(tmp_path / "hf" / "{rollout_id}")
    save_megatron = str(tmp_path / "megatron")
    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)

    def make_args():
        args = worker_args(
            tmp_path,
            megatron_lora_rank=0,
            hf_checkpoint=str(source_hf),
            save_hf=save_hf,
            save=save_megatron,
        )
        args.no_save_optim = False
        return args

    monkeypatch.setattr(slime_component, "prepare_slime_arguments", lambda *_a, **_kw: (make_args(), retention))
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", real_prepare_storage)

    settings = SlimeSettings(
        ("--hf-checkpoint", str(source_hf), "--save", save_megatron, "--save-hf", save_hf),
        SETTINGS.execution,
        SETTINGS.ray_address,
        SETTINGS.namespace,
    )
    storage = CheckpointStorage(
        retention,
        hf_template=save_hf,
        megatron_root=save_megatron,
        source_hf=source_hf,
        saves_optimizer=True,
    )
    owner_dir = tmp_path / "reef-jobs" / "job-0"
    owner_dir.mkdir(parents=True, exist_ok=True)
    if terminal:
        write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})

    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf0, actor0 = storage.pair_paths(0)
        hf0.mkdir(parents=True)
        (hf0 / "partial.safetensors").write_bytes(b"p" * 16)
        staging0 = storage.hf_root / ".reef-staging-0"
        staging0.mkdir(parents=True)
        (staging0 / "staged").write_bytes(b"s" * 8)
        actor0.mkdir(parents=True)
        shard = actor0 / "shard.bin"
        save_scheduler_progress(actor0.parent, 0, 2)
        if terminal:
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    pending_file = pending_scheduler_path(actor0.parent, 0)
    write_json(tmp_path / UNRELEASED_DRIVER_FILE, {"job": "job-0"})

    intent = storage.intent_path.read_bytes()
    scheduler = pending_file.read_bytes()
    tracker = actor0.parent / MEGATRON_TRACKER
    with shard.open("ab") as writer:
        for index, chunk in enumerate(chunks):
            writer.write(chunk)
            writer.flush()
            if index == 1:
                tracker.write_text("0")
            # Construction runs storage preflight before the component can check the driver.
            restarted = Component(settings)
            with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release of its workers"):
                restarted.driver_owner.check_driver_record()
            assert storage.intent_path.read_bytes() == intent
            assert (hf0 / "partial.safetensors").read_bytes() == b"p" * 16
            assert (staging0 / "staged").read_bytes() == b"s" * 8
            assert pending_file.read_bytes() == scheduler
            assert latest_megatron_iteration(actor0.parent) == (0 if terminal or index else None)
            assert shard.read_bytes() == b"".join(chunks[: index + 1])

    # A nonterminal owner had no tracker before the writer advanced it.
    if not terminal:
        tracker.unlink()
    (tmp_path / UNRELEASED_DRIVER_FILE).unlink()
    restarted.driver_owner.release_failure = None

    job1 = sft_job(restarted, "job-1")
    launch_args = copy.copy(make_args())
    monkeypatch.setattr(slime_component, "job_slime_arguments", lambda *_a, **_kw: (launch_args, None, retention))
    files = slime_component.DriverFiles(None, settings, None)
    driver_lock = driver_handoff.locked_file(restarted.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        restarted.driver_owner.driver_lock = driver_lock
        restarted.driver_owner.check_driver_record()
        restarted.check_launch(job1, files)
    finally:
        restarted.driver_owner.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf0.exists()
    assert not staging0.exists()
    assert not actor0.exists()
    assert not pending_file.exists()
    assert latest_megatron_iteration(actor0.parent) is None


@pytest.mark.integration
@pytest.mark.parametrize("order", ["both services run before the job comes", "the second starts after the job came"])
def test_a_second_training_worker_continues_a_job_that_stopped_on_the_first(tmp_path, parsed, order) -> None:
    resuming_driver = """
import os, signal, sys, time, types
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.local_jobs import saved_checkpoints
from reef.train.slime_backend.checkpoints import SlimeRound, SlimeStart, write_rollout_start
from reef.train.slime_backend.dataset import save_root

class Runner:
    def __init__(self, settings, job, directory):
        paths = dict(a[2:].split("=", 1) for a in settings.arguments if a.startswith("--save"))
        self.root = directory.parent.parent
        self.save_hf = paths["save-hf"]
        self.starts = save_root(self.save_hf) / "reef-starts"
        self.megatron = Path(paths["save"])
        self.events = self.root / "driver-events"
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(70))
        self.record("start")

    def record(self, event):
        with open(self.events, "a") as events:
            events.write(f"{os.getpid()} {event}\\n")

    def save_step(self, directory, existing, rollout_id, step):
        hf_dir = Path(self.save_hf.format(rollout_id=rollout_id))
        hf_dir.mkdir(parents=True, exist_ok=True)
        (self.megatron / f"iter_{rollout_id:07d}").mkdir(parents=True, exist_ok=True)
        (self.megatron / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
        start_dir, artifact_dir = write_rollout_start(
            self.starts,
            hf_dir,
            SlimeRound(rollout_id, step, None, None, None, {}),
            None,
            lora=False,
            component_root=self.root,
        )
        entries = [
            {
                "step": saved.step,
                "path": saved.path,
                "artifact_path": saved.artifact_path,
                "metrics": dict(saved.metrics),
                "directory": str(directory),
            }
            for saved in existing
        ]
        entries.append(
            {
                "step": step,
                "path": str(start_dir),
                "artifact_path": str(artifact_dir),
                "metrics": {},
                "directory": str(directory),
            }
        )
        write_json(directory / "checkpoints.json", {"checkpoints": entries})

    def run(self, job, directory):
        self.record(f"train {job.job_id}")
        existing = saved_checkpoints(directory)
        if existing:
            loaded_step = existing[-1].step
            loaded_rollout = SlimeStart.read(Path(existing[-1].path)).rollout_id
            if loaded_step != 1 or loaded_rollout != 0:
                raise RuntimeError(f"unexpected saved checkpoint: step={loaded_step}, rollout={loaded_rollout}")
            self.record(f"resumed step {loaded_step} rollout {loaded_rollout}")
            rollout_id, step = loaded_rollout + 1, loaded_step + 1
            self.save_step(directory, existing, rollout_id, step)
            return {"rollout_id": rollout_id}
        write_json(directory / "rollout.json", {"rollout_id": 0, "step": 1})
        self.save_step(directory, (), 0, 1)
        self.record("saved step 1")
        while Path("hanging").exists():
            time.sleep(0.01)
        return {"rollout_id": 0}

    def close(self):
        self.record("close")

class SlimeWorkers:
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

runner_mod = types.ModuleType("reef.train.slime_backend.runner")
runner_mod.SlimeWorkers = SlimeWorkers
sys.modules[runner_mod.__name__] = runner_mod
from reef.train.slime_backend import driver

driver.main()
"""
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    (tmp_path / "root-snapshot").mkdir()
    backends("s").register(Artifact.local(tmp_path / "root-snapshot"), metadata={})
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    checks = DeploymentChecks(ScenarioComponents())
    services: dict[str, TrainingJobWorker] = {}

    def start_service(name: str) -> ScriptedComponent:
        component = ScriptedComponent(SETTINGS)
        component.script = resuming_driver
        worker = TrainingJobWorker(
            component, queue, data_store, backends, checks=checks, worker_id=name, poll_seconds=0.05
        )
        services[name] = worker
        worker.start()
        return component

    def item():
        return queue.read(JOBS_QUEUE, "job-0")

    component = start_service("a")
    if order.startswith("both"):
        start_service("b")
    hanging = component.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    hanging.touch()
    try:
        queue.append(NewWork(JOBS_QUEUE, "job-0", "s", job_kind("slime"), JobPayload.of(sft_job(component)).to_json()))
        events = component.root / "driver-events"
        wait_until(lambda: events.exists() and "saved step 1" in events.read_text(), timeout_seconds=20)
        first = item().worker_id
        assert first in services
        if "b" not in services:
            start_service("b")
        second = next(name for name in services if name != first)
        services[first].stop()
        hanging.unlink()
        wait_until(lambda: item().worker_id == second or item().final, timeout_seconds=20)
        wait_until(lambda: item().state == "finished", timeout_seconds=20)
        status = services[second].component.status("job-0")
        assert status.state == "finished" and status.metrics["rollout_id"] == 1
        assert [(c.step, SlimeStart.read(Path(c.path)).rollout_id) for c in status.checkpoints] == [(1, 0), (2, 1)]
        assert [entry.checkpoint.step for entry in JOB_KIND_CONTRACT.progress_of(item())] == [1, 2]
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "saved step 1",
            "close",
            "start",
            "train job-0",
            "resumed step 1 rollout 0",
        ]
    finally:
        hanging.unlink(missing_ok=True)
        for service in services.values():
            service.stop()
