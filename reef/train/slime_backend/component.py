"""Slime as a training component: jobs run in a driver process, on Slime's own placement.

``SlimeTrainingComponent`` lives in the Reef server's process and keeps the
job contract: it checks and queues jobs, and starts or reuses a driver
(``reef.train.slime_backend.driver``) on the Ray cluster, which reports the
job's checkpoints in the job's directory. It holds no GPU itself. A job that
directly continues the last one trains in that job's driver, on the same
workers (``SlimeTrainingComponent.continues_job``).

The driver runs ``SlimeJobRunner``: it starts Slime's actor (and critic)
workers and, for a dataset job or a task job, attaches them to Slime's own
rollout engines (``reef.train.slime_backend.rollout_group``). The engines are
those of Slime's serving session, which the first such job starts and which
holds the engines and their GPUs until the component closes; while it runs,
every job trains on its GPUs. Without a session, a driver places itself with
Slime's own placement logic and holds its GPUs until it stops. A job of
trajectories trains as Slime rollouts, one by default or one per
``save_interval`` optimizer steps: Reef's job data becomes Slime's rollout data,
the workers train its optimizer steps, and the runner saves the paired Hugging
Face and Megatron checkpoints of each rollout. A dataset job and a task job run
Slime's own loop: the engines take the workers' weights, Slime generates a
rollout, and the workers train it (``run_slime_loop``). With ``--colocate`` the
engines share the training GPUs, and Slime moves the GPU memory between them
and the workers. Reef's serving engines take no part; Reef serves the Hugging
Face export (or, with LoRA, the PEFT adapter) of a checkpoint that passes
evaluation.

Each scenario trains in a save root of its own (``scenario_save_root``), so
that its checkpoints, its retention and its starts are its own: a job's driver
gets the deployment's arguments with ``--save``, ``--save-hf``, ``--critic-save``
and ``--load`` under that save root. The component runs one job at a time, so
the scenarios of a deployment take turns on the training GPUs. A job continues a
checkpoint of its scenario's save root, or the startup weights; a start from
another scenario's checkpoints, or from another snapshot (``train-from``), is
refused, as Slime cannot load a published snapshot back into its workers.

A job's parameters are ``SlimeJobParameters``. Every job trains the loss family
of its objective, with its own training hyperparameters (``options``), the
options of its algorithm that the job's parameters give, and the learning-rate
schedule it selects. A driver starts the workers with the
deployment's arguments, those options and that family (``job_slime_arguments``),
so the workers of one driver train one family with one set of options.
Before the component starts a driver, it refuses a job whose family and options
cannot run with the deployment's arguments. The actor workers switch to the
job's schedule when they receive the job's data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.artifact.base_root import MODEL_INPUT
from reef.artifact.sources import model_directory
from reef.execution.workers import ItemDeferredError
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json, write_text
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.local_jobs import JOB_FILE
from reef.train.slime_backend.arguments import (
    NO_ROLLOUT_ENGINES,
    STARTUP_JOB_ARGUMENTS,
    job_slime_arguments,
    startup_architecture_arguments,
    written_flags,
)
from reef.train.slime_backend.checkpoints import (
    SCENARIO_ROOTS,
    START_STATE,
    STARTS_DIRECTORY,
    SlimeStart,
    scenario_lock_file,
    scenario_save_root,
)
from reef.train.slime_backend.driver_handoff import (
    DRIVER_LOCK_FILE,
    DriverHandoff,
    StandbyDriver,
    launch_standby,
    locked_file,
    open_lock_file,
)
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_RESULT_FILE,
    ROLE_CONFIG_FILE,
    ROLLOUT_FILE,
    UNRELEASED_DRIVER_FILE,
    continued_rollout_id,
    objective_loss_family,
    recorded_refusal,
)
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    loss_family_reference,
)
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import (
    DERIVED_FLAGS,
    LAYOUT_FLAGS,
    LAYOUT_MODEL_TYPES,
    explicit_flag_names,
)
from reef.train.slime_backend.reef_adapters.preflight import prepare_checkpoint_storage
from reef.train.slime_backend.reef_adapters.startup import check_start_checkpoint, prepare_slime_arguments
from reef.train.slime_backend.reef_adapters.train_groups import role_arguments
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage
from reef.train.slime_backend.settings import SlimeSettings, settings_to_json
from reef.train.slime_backend.worker_reuse import can_reuse_workers
from reef.train.task_rollouts import TooManyRolloutsFailedError

logger = logging.getLogger(__name__)

#: Seconds that ``archive_scenario`` waits for a driver of another component. A component with an idle driver looks for
#: an archive of the driver's scenario each second.
ARCHIVE_WAIT_S = 5
#: Under the component's save root, the save roots of deleted scenarios (``archive_scenario``).
ARCHIVED_SCENARIO_ROOTS = "reef-scenarios-archive"
#: In a save root, the scenario whose jobs train there and, when the scenario names one, its model:
#: ``{"scenario": <name>, "model": <model>}``.
SCENARIO_FILE = "reef-scenario.json"
#: In the starts, the prefix of the start of a scenario model's startup weights (``model_base_start``).
MODEL_BASE_PREFIX = "base-model-"
#: In the start of a scenario model's startup weights, the model: ``{"model": <model>}``.
MODEL_FILE = "model.json"


@dataclass(frozen=True)
class DriverFiles:
    """The content of the files that a job's driver starts from.

    Values: ``model`` is the scenario's model (``SlimeTrainingComponent.model_of``), ``settings`` are the driver's
    settings (``DRIVER_FILE``), and ``role_config`` is the text of the job's ``ROLE_CONFIG_FILE``, or None without one.
    Purpose: ``SlimeTrainingComponent.prepare_driver_files`` makes it before the job needs a driver, and
    ``write_driver_files`` writes it.
    """

    model: str | None
    settings: SlimeSettings
    role_config: str | None


class SlimeTrainingComponent(DriverHandoff):
    """The Slime component that Reef calls: it runs its jobs, one at a time, in driver processes.

    ``settings`` are the deployment's Slime arguments. Building the component parses them once, without a loss
    family and without starting anything, so a malformed option fails at deployment, and checks the checkpoint
    storage. In this parse, the flags that Slime requires and each job sets have stand-in values
    (``STARTUP_JOB_ARGUMENTS``). ``check_job`` then refuses a job whose loss family and options cannot run with
    the deployment's arguments (``loss_family_args``). It refuses to start when the options as written state other
    facts than the parsed arguments (``SlimeFacts``): then a service that reads the facts without the component
    would describe other snapshots than the workers save.
    ``run`` writes the settings of the job's save root (``save_root_settings``) to the job's ``driver.json`` and
    runs the job in ``reef.train.slime_backend.driver`` in the job's directory,
    with its output in ``driver.log``; the driver records the job's
    checkpoints there, its metrics in ``driver-result.json``, any failure details in ``driver-error.json``,
    and a refusal in ``driver-refusal.json``. A
    cancel or
    ``close`` stops the driver (SIGTERM, then SIGKILL after
    ``DRIVER_STOP_TIMEOUT_S``); a closed job resumes in a new driver after a
    restart. When the component's process dies, its driver goes on with the job. The next component then waits until
    that driver ends (``wait_for_driver_lock``), and resumes the job from the last checkpoint.

    A compatible continuation (``continues_job``) keeps the live fp32 master weights, the Adam state and a
    self-distillation teacher, even with weights-only checkpoints. The idle driver keeps its GPUs until the next job
    is incompatible, its last job's checkpoint is rejected, no attempt continues its last job after a failure or lost
    lease, its scenario is archived, a job of another component of the save root needs a driver or the component
    closes. A job needs a driver only once its model and settings are ready (``prepare_driver_files``). An idle driver
    stops for a job, also one of another component, only once the files of the job's own driver are written and the
    process of that driver runs and waits for its start (``new_driver``). So a job that is cancelled or fails before
    stops no idle driver, and its failure ends no training of the same job in another component
    (``failure_after_other_driver``).
    A new driver replaces an idle one only after the idle one confirmed the release of its workers, also when it ended
    by itself. If it ended after it accepted a job, that job must also not have started a rollout (``ROLLOUT_FILE``).
    Cancelled jobs, jobs whose scenario was archived during training and jobs whose result cannot be written leave no
    idle driver.
    When a driver ends without this confirmation, also while it trains, the workers can still hold their GPUs and
    write to the save root. The component then starts no driver and archives no scenario, and each job, archive and
    ``close`` raises the failure (``release_failure``). A driver that took workers leaves ``UNRELEASED_DRIVER_FILE``
    then, so a new component fails in the same way: a restart alone says nothing about the workers. An operator checks
    that the old driver, its workers and its placement group are gone, deletes the file and restarts the component. A
    job that was cancelled, or that ``close`` interrupted, keeps its state, and only the log has the error.
    A driver that outlives the component's process keeps the lock of ``DRIVER_LOCK_FILE``, which lets one
    component of the save root at a time have a driver. Until the lock is free, a job of another component waits and
    holds the lock of ``DRIVER_REQUEST_FILE``, and ``close`` leaves the serving session. ``archive_scenario`` holds the
    lock of its scenario (``scenario_lock_file``), and waits only for a driver that can train that scenario. The
    component with the driver looks for both locks when its job ends, and each second while the driver is idle, also
    while it prepares its next job, and then stops the driver. It interrupts no job, and no archive stops the driver
    of another scenario.
    A finished job reports the metric ``driver_uptime_s``, the seconds from its driver's start to the job's end. A job
    that finished in a new driver also reports ``driver_started`` as 1. A new driver can load the checkpoint's
    optimizer state, so only ``optimizer_restarted`` (``SlimeJobRunner``) says that Adam started again.

    The component's save root, ``root``, holds the jobs, the start of the startup weights and the serving session.
    A job trains in the save root of its start (``save_root_of``): its scenario's save root under
    ``SCENARIO_ROOTS`` for the startup weights, else the save root that holds the start's checkpoint, which is
    ``root`` itself for a scenario that trained there before save roots were per scenario. Each save root names its
    scenario (``SCENARIO_FILE``) once a job ran there, and a job of another scenario cannot train there.

    A scenario that names its own model (``SlimeFacts.model_start``) starts from the startup weights of that model
    (``model_base_start``), and its save root records the model. Its jobs' drivers get ``--hf-checkpoint`` of the
    model's local directory (``model_directory``), so the workers load, tokenize and derive the architecture of that
    model (``hf_architecture_arguments``). When the deployment names a model, such a job is refused while
    ``training.options`` writes a flag that Reef derives (``DERIVED_FLAGS``): the deployment's flags describe the
    deployment's model. When the deployment names none, the flags that ``training.options`` writes describe the model
    of each scenario, and Reef derives only the others. Its run fails for a model whose config has a type of which Reef
    does not derive the layout (``LAYOUT_MODEL_TYPES``), unless ``training.options`` writes the layout
    (``LAYOUT_FLAGS``).
    """

    def __init__(self, settings: SlimeSettings) -> None:
        args, retention = prepare_slime_arguments(
            (
                *STARTUP_JOB_ARGUMENTS,
                *startup_architecture_arguments(settings.arguments),
                *settings.arguments,
                NO_ROLLOUT_ENGINES,
            ),
            execution=settings.execution,
        )
        # Without a deployment model, the driver of each job checks the storage with the model of its scenario.
        # Prior worker release is not confirmed at construction, so keep preflight non-destructive.
        prepare_checkpoint_storage(args, retention, check_capacity=args.hf_checkpoint is not None)
        #: The arguments of each loss family, options and algorithm options that a checked job named, by the family's
        #: name or reference (``loss_family_reference``) and the two options as canonical JSON.
        self.family_args: dict[tuple[str, str], SlimeArguments] = {}
        # Imported here: the LoRA module loads Megatron's LoRA stack.
        from reef.train.slime_backend.reef_adapters.megatron.lora import megatron_lora_enabled

        lora = megatron_lora_enabled(args)
        written, parsed = SlimeFacts.from_arguments(settings.arguments), SlimeFacts.from_parsed(args, lora=lora)
        if written != parsed:
            raise RuntimeError(
                f"Slime's options as written state {written}, but Slime parsed {parsed}: write --hf-checkpoint and "
                "the --megatron-lora-* options with their full names"
            )
        super().__init__(args, lora=lora, settings=settings)

    def terminal_intent_clears_tracker(self, args: SlimeArguments) -> bool:
        """Whether a terminal owner's pending save intent explains the tracker in ``args.save`` and clearing it
        removes the tracker completely (read-only; performs no reconciliation)."""
        critic_root = (args.critic_save or f"{args.save}-critic") if args.use_critic else None
        storage = CheckpointStorage(
            RetentionSettings(),
            hf_template=args.save_hf,
            megatron_root=args.save,
            critic_root=critic_root,
            jobs_root=self.jobs_root,
        )
        return storage.terminal_intent_clears_tracker()

    def check_start(
        self,
        job: TrainingJob,
        parameters: SlimeJobParameters,
        *,
        defer_terminal_intent: bool = True,
    ) -> None:
        """A job's driver loads the checkpoint that the job continues: any rollout whose Megatron checkpoint
        retention kept in the job's save root, or the startup weights (``check_start_checkpoint``).

        When ``defer_terminal_intent`` is true (submission and pre-launch checks before ``driver_lock`` is held),
        defer the stale-tracker base-start refusal if a terminal owner's pending save intent explains the tracker and
        discarding it removes the tracker. Reconciliation runs under ``driver_lock`` after prior worker release is
        confirmed (``check_launch`` or ``SlimeWorkers.start``), where the check is strict.
        """
        args = self.save_root_args(self.save_root_of(job))
        rollout_id = continued_rollout_id(job, self.job_directory(job.job_id), Path(args.save))
        if (
            defer_terminal_intent
            and rollout_id is None
            and not parameters.load_optimizer_state
            and self.terminal_intent_clears_tracker(args)
        ):
            return
        check_start_checkpoint(args, rollout_id, parameters.load_optimizer_state)

    def root_start(self, root: ScenarioRoot) -> str:
        """The startup weights of the model that ``root`` names: the base start for the deployment's model, else
        that model's own (``model_base_start``). ``ValueError`` for a root that the facts refuse."""
        self.facts.check_root_start(root)
        model = root.source.inputs[MODEL_INPUT]
        if model == self.facts.default_start_inputs.get(MODEL_INPUT):
            return self.base_start
        return str(self.model_base_start(model))

    def model_base_start(self, model: str) -> Path:
        """The start of the startup weights of ``model``, another model than the deployment's: a directory of the
        starts named ``MODEL_BASE_PREFIX`` and the first 12 hexadecimal digits of the model's SHA-256, with the start
        of no rollout and ``MODEL_FILE``. The call writes it when it does not exist."""
        directory = self.starts_root / f"{MODEL_BASE_PREFIX}{hashlib.sha256(model.encode()).hexdigest()[:12]}"
        if not (directory / START_STATE).exists():
            write_json(directory / MODEL_FILE, {"model": model})
            SlimeStart(None, None, {}, None).write(directory)
        return directory

    def is_base_start(self, start: Path) -> bool:
        """Whether ``start`` is the start of the startup weights of the deployment's model or of a scenario's."""
        return start == self.base_start_dir or (
            start.parent == self.starts_root and start.name.startswith(MODEL_BASE_PREFIX)
        )

    def save_root_of(self, job: TrainingJob) -> Path:
        """The save root that ``job`` trains in: its scenario's (``scenario_save_root``) for a start of the startup
        weights (``is_base_start``), else the save root of the start's checkpoint, ``<save root>/reef-starts/<start>``.
        """
        start = Path(job.start)
        if self.is_base_start(start):
            return scenario_save_root(self.root, job.scenario)
        return start.parent.parent

    def model_of(self, job: TrainingJob) -> str | None:
        """The model that ``job`` trains when it is not the deployment's, else None: the model of its start of a
        scenario model's startup weights, or the model that the save root of its start records."""
        start = Path(job.start)
        if start == self.base_start_dir:
            return None
        if self.is_base_start(start):
            model = read_json(start / MODEL_FILE)
            if model is None:
                raise ValueError(f"the start {start} of a model's startup weights names no model in {MODEL_FILE}")
            return str(model["model"])
        record = read_json(start.parent.parent / SCENARIO_FILE)
        return None if record is None or "model" not in record else str(record["model"])

    def check_start_root(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` unless ``job`` starts from the startup weights or from a start of a save root of this
        component, ``root`` or one under ``SCENARIO_ROOTS``, which no other scenario trains in."""
        start = Path(job.start)
        root = self.save_root_of(job)
        own = root == self.root or root.parent == self.root / SCENARIO_ROOTS
        if not self.is_base_start(start) and (not own or start.parent != root / STARTS_DIRECTORY):
            raise ValueError(
                f"the start {job.start} is in no save root of {self.root}: the workers train only from the "
                "checkpoints of the component's own save roots"
            )
        owner = save_root_scenario(root)
        if owner is not None and owner != job.scenario:
            raise ValueError(
                f"the start {job.start} is a checkpoint of scenario {owner!r}: Slime trains a scenario only from its "
                "own checkpoints or the startup weights"
            )

    def save_root_args(self, root: Path) -> SlimeArguments:
        """The parsed arguments of a job in the save root ``root``: the deployment's, with each of ``--save``,
        ``--save-hf``, ``--critic-save`` and ``--load`` that is a path under the component's ``root`` moved under
        ``root``. A path elsewhere, such as a ``--load`` of converted startup weights, stays."""
        if root == self.root:
            return self.args

        def moved(value: str) -> str:
            path = Path(value).expanduser().resolve()
            return str(root / path.relative_to(self.root)) if path.is_relative_to(self.root) else value

        args = copy.copy(self.args)
        args.save, args.save_hf = moved(args.save), moved(args.save_hf)
        if args.critic_save is not None:
            args.critic_save = moved(args.critic_save)
        if args.load is not None:
            args.load = moved(args.load)
        return args

    def save_root_settings(self, root: Path, model_dir: Path | None = None) -> SlimeSettings:
        """The settings of a job's driver in the save root ``root``: the deployment's, followed by each flag whose
        path ``save_root_args`` moved and, for ``model_dir``, the local directory of a scenario's model, by
        ``--hf-checkpoint``. Slime's parser takes the last value of a flag."""
        args = self.save_root_args(root)
        flags = (
            ("save", args.save, self.args.save),
            ("save-hf", args.save_hf, self.args.save_hf),
            ("critic-save", args.critic_save, self.args.critic_save),
            ("load", args.load, self.args.load),
        )
        moved = [f"--{flag}={value}" for flag, value, deployment in flags if value != deployment]
        if model_dir is not None:
            moved.append(f"--hf-checkpoint={model_dir}")
        return replace(self.settings, arguments=(*self.settings.arguments, *moved))

    def check_job(self, job: TrainingJob) -> None:
        """``SlimeJobs.check_job``; a job of a scenario's own model (``model_of``) is also refused while the
        deployment names a model and its arguments write a flag that Reef derives from each model's config
        (``DERIVED_FLAGS``): those flags describe the deployment's model."""
        super().check_job(job)
        model = self.model_of(job)
        written = sorted(explicit_flag_names(self.settings.arguments) & DERIVED_FLAGS)
        if model is not None and written and self.args.hf_checkpoint is not None:
            raise ValueError(
                f"the scenario trains the model {model!r}, but training.options sets {', '.join(written)} for the "
                "deployment's model; remove them, and Reef derives them from each model's config"
            )

    def archive_scenario(self, scenario: str) -> None:
        """Move the save root of ``scenario`` under ``ARCHIVED_SCENARIO_ROOTS``, so that a new scenario of that
        name trains from the startup weights again. The component's own ``root`` stays where it is. An idle driver
        that trained ``scenario`` stops first, also one of another component, which sees the scenario's lock
        (``hand_over_idle_driver``). A driver of another scenario goes on. If the stop fails, nothing moves and the
        caller can retry. After a ``release_failure``, nothing moves until the operator's check, as the workers can
        still run and write there. A running job can finish, then its driver stops.

        ``ItemDeferredError``: a driver of another component can still write to the save root after
        ``ARCHIVE_WAIT_S``. The archive's queue item then waits for a later call and uses no attempt."""
        root = scenario_save_root(self.root, scenario)
        deadline = time.monotonic() + ARCHIVE_WAIT_S
        scenario_lock: int | None = None
        try:
            while True:
                with self.idle_driver_lock:
                    if self.idle_driver is not None and self.idle_driver.job.scenario == scenario:
                        self.stop_idle_driver()
                    if self.release_failure is not None:
                        raise RuntimeError(self.release_failure)
                    has_save_root = root.is_dir()
                    if has_save_root and scenario_lock is None:
                        scenario_lock = locked_file(scenario_lock_file(self.root, scenario))
                    if not has_save_root or (scenario_lock is not None and self.can_move_save_root(scenario)):
                        # After the last refusal: a job whose scenario stays can still leave an idle driver.
                        if self.reusable_job is not None and self.reusable_job.scenario == scenario:
                            self.reusable_job = None
                        if has_save_root:
                            archive = self.root / ARCHIVED_SCENARIO_ROOTS
                            archive.mkdir(exist_ok=True)
                            root.rename(archive / f"{root.name}-{uuid.uuid4().hex[:8]}")
                        return
                if time.monotonic() >= deadline:
                    raise ItemDeferredError(
                        f"a Slime driver of another training service still runs in {self.root}; the scenario can be "
                        "archived after the driver ended"
                    )
                # Without ``idle_driver_lock``, so this component's own job can go on.
                time.sleep(1)
        finally:
            if scenario_lock is not None:
                os.close(scenario_lock)

    def can_move_save_root(self, scenario: str) -> bool:
        """Whether no driver of another component can write to the save root of ``scenario``. The answer stays true
        while the caller holds the lock of ``scenario_lock_file`` (``wait_for_archive``).

        A driver writes only to the save root of its own scenario. While one runs, ``UNRELEASED_DRIVER_FILE`` names its
        job, except before it takes workers and after their release. ``RuntimeError``: as ``check_driver_record``."""
        with self.idle_driver_lock:
            if self.driver_lock is not None:
                return True
            driver_lock = locked_file(self.root / DRIVER_LOCK_FILE)
            if driver_lock is not None:
                try:
                    self.check_driver_record()
                finally:
                    os.close(driver_lock)
                return True
        try:
            record = read_json(self.root / UNRELEASED_DRIVER_FILE)
            job = None if record is None else read_json(self.job_directory(record["job"]) / JOB_FILE)
        except PermissionError:
            # A driver of another user runs, and only that user can read which scenario it trains.
            return False
        return job is not None and job["scenario"] != scenario

    def loss_family_args(self, family: SlimeAlgorithm, parameters: SlimeJobParameters) -> SlimeArguments:
        """The arguments that a job's driver gives the workers of ``family``, for a job whose parameters are
        ``parameters`` (``job_slime_arguments``), without rollout engines. A deployment that names no model is checked
        with the stand-in architecture of its startup parse (``startup_architecture_arguments``) and, unless the
        deployment names a reference model (``--ref-load``), the save root as a stand-in reference model.

        ``ValueError``: the family or the options cannot run with the deployment's arguments. The result is kept for
        each family and options.
        """
        options = json.dumps([parameters.options, parameters.algorithm_options], sort_keys=True)
        key = (loss_family_reference(family), options)
        family_args = self.family_args.get(key)
        if family_args is None:
            settings = self.settings
            stand_ins = startup_architecture_arguments(settings.arguments)
            if stand_ins and "ref-load" not in written_flags(settings.arguments):
                # Slime refuses a KL term whose reference model is not a directory. Each job's driver names its
                # scenario's model there (``with_reference_model``); the check has no model, so it names the root.
                stand_ins = (*stand_ins, f"--ref-load={self.root}")
            try:
                family_args, _, _ = job_slime_arguments(
                    replace(
                        settings,
                        arguments=(
                            *stand_ins,
                            *settings.arguments,
                            NO_ROLLOUT_ENGINES,
                        ),
                    ),
                    family,
                    parameters,
                )
            except RuntimeError as exc:
                raise ValueError(
                    f"the loss family {family.loss_family!r} of the job's objective cannot run with this "
                    f"deployment's Slime options: {exc}"
                ) from exc
            self.family_args[key] = family_args
        return family_args

    def driver_command(self, directory: Path) -> list[str]:
        """The command that runs the driver of the job in ``directory``."""
        python = os.environ.get("REEF_PYTHON", sys.executable)
        return [python, "-m", "reef.train.slime_backend.driver", str(directory)]

    def can_keep_workers(self, job: TrainingJob) -> bool:
        """Whether the workers that train ``job`` can train the job that continues it.

        They can when such a job trains as the next rollout of ``job`` would. Some workers keep weights that would
        make a difference: Slime's old actor, a reference model that Slime updates from the trained weights, and what
        the algorithm's ``at_worker_start`` and ``before_train`` functions keep. The deployment, the algorithm
        (``configure_backend_args``) or the actor's overrides (``role_arguments``) select the first two, so the check
        reads the arguments that the job's actor workers get. Reef knows what the functions of
        ``CONTINUING_LOSS_FAMILIES`` keep. An algorithm can name these functions or none; with any other function,
        each job needs new workers.

        Some settings apply only when workers start, so each job needs new ones: an override of what a role loads,
        such as ``no_load_optim``, and a ``--custom-megatron-init-path`` of the deployment or a role, which can change
        what its workers load. A custom hook that Slime calls before a training step, before the log-probabilities or
        on the rollout data can keep state in the workers, so each job needs new ones then too. A critic also needs
        new workers when ``reef_load_optimizer_state`` or a custom hook can change whether it loads its optimizer
        state. So does each job when a role overrides ``no_save_optim`` with another value. ``write_driver_files``
        must run first: the check reads the job's copy of the overrides (``ROLE_CONFIG_FILE``), as the driver does.
        """
        # Slime applies a custom config after parsing flags. It can replace even the job's role file.
        if "custom-config-path" in written_flags(self.settings.arguments):
            return False
        family = objective_loss_family(job.parameters["objective"])
        # An earlier Reef can have accepted the job, so it parses as in its driver. ``check_job`` is strict.
        parameters = SlimeJobParameters.from_parameters(job.parameters, is_submitted=True)
        args = copy.copy(self.loss_family_args(family, parameters))
        # The job only copies the deployment's file. An algorithm can choose another in configure_backend_args.
        if args.megatron_config_path != self.args.megatron_config_path:
            return False
        if args.megatron_config_path is not None:
            role_config = self.job_directory(job.job_id) / ROLE_CONFIG_FILE
            # Without a copy (write_driver_files), only the driver knows which overrides its workers get.
            if not role_config.exists():
                return False
            args.megatron_config_path = str(role_config)
        # New workers load the optimizer state as the checkpoint's record says. Both roles share the record, which
        # follows this value (prepare_checkpoint_storage), so it is wrong for a role with another one.
        weights_only = args.no_save_optim
        # Slime and the driver set these for the start of each job. Without their values, only an override sets one.
        args.load, args.ckpt_step = None, None
        args.no_load_optim, args.no_load_rng, args.finetune = False, False, False
        actor = role_arguments(args, "actor")
        critic = role_arguments(args, "critic") if args.use_critic else None
        return can_reuse_workers(
            family,
            deployment=self.args,
            weights_only=weights_only,
            load_optimizer_state=parameters.load_optimizer_state,
            actor=actor,
            critic=critic,
        )

    def continues_job(self, previous: TrainingJob, job: TrainingJob) -> bool:
        """Whether ``job`` can train on the workers that finished ``previous``.

        ``job`` must not have started a rollout and must name ``previous`` as its previous job and the last checkpoint
        of ``previous`` as its start. Both jobs must have the same scenario, component, parameters and driver settings,
        which name the save root and the model. Only the value of ``dataset`` can differ: the data source reads it for
        each job. A job that starts Adam again (``load_optimizer_state`` false) needs new workers. So does a job whose
        copy of the ``--megatron-config-path`` file (``ROLE_CONFIG_FILE``) differs from the one of ``previous``: the
        live workers keep the overrides that they started with.
        """
        previous_directory, directory = self.job_directory(previous.job_id), self.job_directory(job.job_id)
        status = self.status(previous.job_id)
        previous_parameters, parameters = (
            json.dumps({**item.parameters, "dataset": "dataset" in item.parameters}, sort_keys=True)
            for item in (previous, job)
        )
        return (
            self.can_keep_workers(job)
            and job.previous_job_id == previous.job_id
            and status.state == "finished"
            and bool(status.checkpoints)
            and job.start == status.checkpoints[-1].path
            and (job.scenario, job.component) == (previous.scenario, previous.component)
            and parameters == previous_parameters
            and read_json(directory / DRIVER_FILE) == read_json(previous_directory / DRIVER_FILE)
            and (
                self.args.megatron_config_path is None
                or (directory / ROLE_CONFIG_FILE).read_bytes() == (previous_directory / ROLE_CONFIG_FILE).read_bytes()
            )
            and not (directory / ROLLOUT_FILE).exists()
        )

    def continued_driver(
        self, job: TrainingJob, directory: Path, files: DriverFiles
    ) -> subprocess.Popen[bytes] | None:
        """The idle driver, which now trains ``job`` from ``files`` in the job's directory ``directory``, or None.

        None: the idle driver cannot train ``job``, the job was cancelled or the component closes. The driver then
        stays idle, unless it had ended. ``RuntimeError``: it had ended and did not confirm the release of its workers.
        """
        idle = self.idle_driver
        if idle is None or (idle.job.scenario, idle.job.job_id) != (job.scenario, job.previous_job_id):
            return None
        scenario_lock = self.wait_for_archive(job, directory)
        if scenario_lock is None:
            return None
        # Until the driver's record names ``job``, a component that failed to launch it takes it for untrained
        # (``wait_while_trained_elsewhere``). With the lock, that failure is either recorded already or sees the name.
        try:
            self.claim_save_root(job, directory, files)
            self.write_driver_files(job, directory, files)
            if self.stopping(directory):
                return None
            with self.idle_driver_lock:
                # Another thread can have stopped the driver since (``release_job_resources``). A stop that failed
                # closed the input (``stop_driver``), so the driver cannot get another job.
                idle = self.idle_driver
                if idle is None or idle.requests.closed or not self.continues_job(idle.job, job):
                    return None
                return self.send_job_to_driver(idle, job, directory)
        finally:
            os.close(scenario_lock)

    def save_root_and_model(self, job: TrainingJob) -> tuple[Path, str | None]:
        """The save root that ``job`` trains in (``save_root_of``) and its model (``model_of``). ``RuntimeError``: the
        save root trains another scenario."""
        root = self.save_root_of(job)
        owner = save_root_scenario(root)
        if owner is not None and owner != job.scenario:
            raise RuntimeError(f"the save root {root} trains scenario {owner!r}, not {job.scenario!r}")
        return root, self.model_of(job)

    def prepare_driver_files(self, job: TrainingJob) -> DriverFiles:
        """The files for the driver of ``job``, after a download of its model and each check that needs no driver.

        Another component's driver can run meanwhile, also one that trains ``job``. So the call writes nothing to the
        save root or the job's directory. It raises for a model that cannot be read, a model layout that Reef does not
        derive, and options or a role config with which the job's workers cannot start.
        """
        root, model = self.save_root_and_model(job)
        # A Hugging Face model downloads into this host's cache before its driver starts.
        model_dir = None if model is None else model_directory(model)
        if model_dir is not None:
            config = read_json(model_dir / "config.json") or {}
            model_type = config.get("text_config", config).get("model_type")
            written = explicit_flag_names(self.settings.arguments)
            if model_type not in LAYOUT_MODEL_TYPES and not written >= LAYOUT_FLAGS:
                raise ValueError(
                    f"the scenario's model {model!r} is of the type {model_type!r}, whose layout Reef does not derive; "
                    f"a scenario trains another model than the deployment's of the types {sorted(LAYOUT_MODEL_TYPES)}, "
                    f"or training.options writes its layout: {', '.join(sorted(LAYOUT_FLAGS))}"
                )
        family = objective_loss_family(job.parameters["objective"])
        # The arguments that ``can_keep_workers`` reads later, so an error in them ends the job here.
        parameters = SlimeJobParameters.from_parameters(job.parameters, is_submitted=True)
        args = copy.copy(self.loss_family_args(family, parameters))
        role_config: str | None = None
        # A custom config or a provided algorithm can choose another file, also by the path of the deployment's. Its
        # driver gets the deployment's arguments unchanged.
        if not (
            self.args.megatron_config_path is None
            or "custom-config-path" in written_flags(self.settings.arguments)
            or (
                loss_family_reference(family) not in BUILTIN_LOSS_FAMILIES
                and type(family).configure_backend_args is not SlimeAlgorithm.configure_backend_args
            )
        ):
            role_config = Path(self.args.megatron_config_path).read_text(encoding="utf-8")
            for role in ("actor", "critic") if args.use_critic else ("actor",):
                role_arguments(args, role)
        return DriverFiles(model, self.save_root_settings(root, model_dir), role_config)

    def unchanged_save_root(self, job: TrainingJob, files: DriverFiles) -> Path:
        """The save root of ``job``. ``RuntimeError``: it has another scenario or model than when
        ``prepare_driver_files`` read it for ``files``."""
        root, model = self.save_root_and_model(job)
        if model != files.model:
            raise RuntimeError(
                f"the model of the save root {root} changed from {files.model!r} to {model!r} while job {job.job_id} "
                "waited for a driver"
            )
        return root

    def write_driver_files(self, job: TrainingJob, directory: Path, files: DriverFiles) -> None:
        """Write ``files`` for the driver of ``job`` to ``directory``: the job's directory while the caller has
        ``driver_lock``, else one that no driver reads. ``RuntimeError``: as ``unchanged_save_root``."""
        self.unchanged_save_root(job, files)
        write_json(directory / DRIVER_FILE, settings_to_json(files.settings))
        if files.role_config is None:
            # An earlier attempt can have left a copy.
            (directory / ROLE_CONFIG_FILE).unlink(missing_ok=True)
        else:
            write_text(directory / ROLE_CONFIG_FILE, files.role_config)

    def claim_save_root(self, job: TrainingJob, directory: Path, files: DriverFiles) -> None:
        """Write the scenario of ``job`` to its save root, and remove what an earlier driver reported in the job's
        directory ``directory``. The caller has ``driver_lock``, and no archive moves the save root
        (``wait_for_archive``). ``RuntimeError``: as ``unchanged_save_root``."""
        root = self.unchanged_save_root(job, files)
        root.mkdir(parents=True, exist_ok=True)
        record = {"scenario": job.scenario, **({} if files.model is None else {"model": files.model})}
        write_json(root / SCENARIO_FILE, record)
        (directory / DRIVER_RESULT_FILE).unlink(missing_ok=True)
        (directory / DRIVER_ERROR_FILE).unlink(missing_ok=True)
        # An idle driver can end before it opens the log, whose end the error of a failed driver quotes.
        (directory / DRIVER_LOG).touch()

    def check_launch(self, job: TrainingJob, files: DriverFiles) -> None:
        """Make the checks that a new driver makes before it takes GPUs (``SlimeWorkers.start``), while an idle driver
        still has its workers. The caller has ``driver_lock``.

        ``JobFailedWithMetricsError``: the job's workers cannot start with ``files``, the storage cannot hold the next
        checkpoint, or the checkpoint that ``job`` continues is gone. The metrics are those that the driver would
        record (``driver.record_failure``).
        """
        try:
            parameters = SlimeJobParameters.from_parameters(job.parameters, is_submitted=True)
            settings = replace(files.settings, arguments=(*files.settings.arguments, NO_ROLLOUT_ENGINES))
            args, _, retention = job_slime_arguments(settings, objective_loss_family(parameters.objective), parameters)
            prepare_checkpoint_storage(args, retention, jobs_root=self.jobs_root, reconcile=True)
            self.check_start(job, parameters, defer_terminal_intent=False)
        except (OSError, RuntimeError, ValueError) as exc:
            saved = self.saved(self.job_directory(job.job_id))
            raise JobFailedWithMetricsError(str(exc), {"trained_steps": saved[-1].step if saved else 0}) from exc

    def new_driver(self, job: TrainingJob, directory: Path, files: DriverFiles) -> subprocess.Popen[bytes] | None:
        """A new driver that trains ``job`` from ``files`` in the job's directory ``directory``, or None when the job
        was cancelled or the component closes.

        An idle driver, also one of another component, can have optimizer state that no checkpoint has. So the call
        asks for the lock of the drivers only once the files are written and the process of the new driver runs. A
        cancel or an error before that point stops no idle driver.
        """
        if self.stopping(directory):
            return None
        if self.release_failure is not None:
            raise RuntimeError(self.release_failure)
        # A driver of another component can still train ``job`` and use the files in ``directory``. An error in the
        # cleanup must not end the job, whose driver then runs.
        with tempfile.TemporaryDirectory(prefix="driver-files-", dir=directory, ignore_cleanup_errors=True) as staging:
            staged = Path(staging)
            self.write_driver_files(job, staged, files)
            if self.stopping(directory):
                return None
            driver_lock = self.driver_lock
            lock_file = open_lock_file(self.root / DRIVER_LOCK_FILE) if driver_lock is None else os.dup(driver_lock)
            try:
                with launch_standby(self.driver_command(directory), directory, lock_file) as standby:
                    while not standby.is_ready(1):
                        if self.stopping(directory):
                            return None
                    return self.replace_driver(standby, job, directory, files, staged)
            finally:
                os.close(lock_file)

    def replace_driver(
        self, standby: StandbyDriver, job: TrainingJob, directory: Path, files: DriverFiles, staged: Path
    ) -> subprocess.Popen[bytes] | None:
        """Start ``standby``, whose process is ready, for ``job`` and return its process, or None as ``new_driver``.

        The idle driver of this component stops last, after each step that can fail or see a cancel. One of another
        component stops for the lock, which the job needs before it can write. ``staged`` has the driver's files, which
        only move to the job's directory ``directory`` then.
        """
        if not self.wait_for_driver_lock(job, directory, standby):
            return None
        scenario_lock = self.wait_for_archive(job, directory)
        if scenario_lock is None:
            return None
        # An archive could move the save root beside the idle driver of another scenario, so the lock stays until that
        # driver stopped.
        try:
            if self.stopping(directory):
                return None
            # The driver that had the lock can have refused this job.
            refusal = recorded_refusal(directory)
            if refusal is not None:
                raise refusal
            self.claim_save_root(job, directory, files)
            for name in (DRIVER_FILE, ROLE_CONFIG_FILE):
                if (staged / name).exists():
                    (staged / name).replace(directory / name)
                else:
                    (directory / name).unlink(missing_ok=True)
            with open(directory / DRIVER_LOG, "ab") as log:
                log.write(standby.read_output())
            if self.idle_driver is not None:
                self.check_launch(job, files)
            can_take_jobs = self.can_keep_workers(job)
            standby.check_running()
            if self.stopping(directory):
                return None
            self.stop_idle_driver()
        finally:
            os.close(scenario_lock)
        # The idle driver can take long to end, and a job that stopped meanwhile starts no new one.
        if self.stopping(directory):
            return None
        self.flush_adopted_job_file(job.job_id, directory)
        return standby.start(can_take_jobs)

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        with self.idle_driver_lock:
            self.reusable_job = job
        if self.stopping(directory):
            return {}
        # Until the model and the settings are ready, a ready job of another component can take the idle driver.
        # A refusal is the job's result: a restart before the job recorded it runs the job no more and needs no model.
        refusal = recorded_refusal(directory)
        if refusal is not None:
            raise refusal
        with self.failure_after_other_driver(job, directory):
            files = self.prepare_driver_files(job)
        with self.idle_driver_lock:
            self.is_job_active = True
        continued = self.continued_driver(job, directory, files)
        if continued is not None:
            try:
                return self.driver_metrics(continued, job, directory)
            except TooManyRolloutsFailedError:
                raise
            except (RuntimeError, JobFailedWithMetricsError):
                # The pipe accepted the job. A replacement needs both a confirmed release and an untouched job. The
                # error file of an ordinary failure has metrics only.
                failure = read_json(directory / DRIVER_ERROR_FILE)
                if (
                    self.release_failure is not None
                    or self.stopping(directory)
                    or (directory / ROLLOUT_FILE).exists()
                    or (directory / DRIVER_RESULT_FILE).exists()
                    or (failure is not None and "error" in failure)
                ):
                    raise
                (directory / DRIVER_ERROR_FILE).unlink(missing_ok=True)
                logger.warning(
                    "the idle Slime driver ended before job %s trained; a new driver trains it",
                    job.job_id,
                    exc_info=True,
                )
        with self.failure_after_other_driver(job, directory):
            driver = self.new_driver(job, directory, files)
        if driver is None:
            return {}
        return {**self.driver_metrics(driver, job, directory), "driver_started": 1}


def save_root_scenario(root: Path) -> str | None:
    """The scenario that the save root ``root`` names (``SCENARIO_FILE``), or None before its first job."""
    record = read_json(root / SCENARIO_FILE)
    return None if record is None else str(record["scenario"])


__all__ = ["SlimeTrainingComponent"]
