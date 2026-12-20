"""Slime as a training component: each job runs in its own driver process, on Slime's own placement.

``SlimeTrainingComponent`` lives in the Reef server's process and keeps the
job contract: it checks and queues jobs, and for each job starts a driver
(``reef.train.slime_backend.driver``) on the Ray cluster, which reports the
job's checkpoints in the job's directory. It holds no GPU itself.

The driver runs ``SlimeJobRunner``: it starts Slime's actor (and critic)
workers and, for a dataset job or a task job, attaches them to Slime's own
rollout engines (``reef.train.slime_backend.rollout_group``). The engines are
those of Slime's serving session, which the first such job starts and which
holds the engines and their GPUs until the component closes; while it runs,
every job trains on its GPUs. Without a session, a job places itself with
Slime's own placement logic and holds its GPUs only while it runs. A job of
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
schedule it selects. The driver of a job starts the workers with the
deployment's arguments, those options and that family (``job_slime_arguments``),
so the workers of one driver train one family.
Before the component starts a driver, it refuses a job whose family and options
cannot run with the deployment's arguments. The actor workers switch to the
job's schedule when they receive the job's data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from reef.artifact.base_root import MODEL_INPUT
from reef.artifact.sources import model_directory
from reef.core.job_data import TaskSample
from reef.execution.executor.arguments import native_arguments, normalize_native_options
from reef.storage.durable_files import read_json, write_json
from reef.train.component import ScenarioRoot, TrainingJob
from reef.train.local_jobs import LocalJobComponent, saved_checkpoints
from reef.train.slime_backend.checkpoints import START_STATE, SlimeStart, published_start
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.facts import SlimeFacts, option_values
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    UnknownLossFamilyError,
    loss_family_reference,
    resolve_loss_family,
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
from reef.train.slime_backend.reef_adapters.startup import (
    check_start_checkpoint,
    loss_family_arguments,
    prepare_slime_arguments,
)
from reef.train.slime_backend.reef_adapters.train_groups import DEFAULT_TRAIN_TIMEOUT_S
from reef.train.slime_backend.reef_adapters.training_job.storage import RetentionSettings, latest_megatron_iteration
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.rollouts import check_task_job_options
from reef.train.slime_backend.single_job import BASE_START, JOBS_DIRECTORY, STARTS_DIRECTORY
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import task_name

#: The rollout a job trains and the job's optimizer steps through it, written before the workers train it.
#: Slime's own loop writes it before the save and adds the checkpoint's retention reward.
ROLLOUT_FILE = "rollout.json"
#: The settings a job's driver starts with, in the job's directory.
DRIVER_FILE = "driver.json"
#: The metrics of a job whose driver finished, in the job's directory.
DRIVER_RESULT_FILE = "driver-result.json"
#: The output of a job's drivers, in the job's directory.
DRIVER_LOG = "driver.log"
#: Seconds a driver has to stop after SIGTERM before it is killed.
DRIVER_STOP_TIMEOUT_S = 60
#: The output of the disposal of the component's Slime serving session, in the save root.
SERVING_LOG = "reef-serving.log"
#: How long the disposal of another scenario's serving session may take, in seconds.
SERVING_DISPOSE_TIMEOUT_S = 120.0
#: Under the component's save root, the save root of each scenario that trains from the startup weights.
SCENARIO_ROOTS = "reef-scenarios"
#: Under the component's save root, the save roots of deleted scenarios (``archive_scenario``).
ARCHIVED_SCENARIO_ROOTS = "reef-scenarios-archive"
#: In a save root, the scenario whose jobs train there and, when the scenario names one, its model:
#: ``{"scenario": <name>, "model": <model>}``.
SCENARIO_FILE = "reef-scenario.json"
#: In the starts, the prefix of the start of a scenario model's startup weights (``model_base_start``).
MODEL_BASE_PREFIX = "base-model-"
#: In the start of a scenario model's startup weights, the model: ``{"model": <model>}``.
MODEL_FILE = "model.json"
#: The loss family that leaves the training signal to Slime (``reef.train.slime_backend.objectives.native``).
SLIME_NATIVE_FAMILY = "slime"
#: The Slime option that starts no rollout engine, for a job that rolls nothing out.
NO_ROLLOUT_ENGINES = "--rollout-num-gpus=0"
#: The values that the Reef server's one parse of the deployment's Slime arguments gives the flags that Slime
#: requires and each job's options set (``SLIME_JOB_OPTIONS``). No job trains with them: each job's own arguments,
#: which its check and its driver parse, hold the job's values.
STARTUP_JOB_ARGUMENTS = ("--rollout-batch-size=1", "--num-rollout=1")


def startup_architecture_arguments(arguments: Sequence[str]) -> tuple[str, ...]:
    """The stand-in architecture flags of the startup parse of the Slime options ``arguments``: none when they name
    a model (``--hf-checkpoint``), whose config gives them; else a dense or MoE layout that every parallel size of
    the options divides, so that the parse checks every option that does not depend on the model. Each job's driver
    parses the options again with its scenario's model. Flags that ``arguments`` write come later and win.
    """
    if option_values(arguments, "--hf-checkpoint") is not None:
        return ()

    def size(flag: str) -> int:
        values = option_values(arguments, flag)
        return int(values[0]) if values else 0

    tensor = max(size("--tensor-model-parallel-size"), 1)
    pipeline = max(size("--pipeline-model-parallel-size"), 1)
    first, last = size("--decoder-first-pipeline-num-layers"), size("--decoder-last-pipeline-num-layers")
    stages = max(pipeline - (first > 0) - (last > 0), 1)
    layers_per_stage = 4 * max(size("--num-layers-per-virtual-pipeline-stage"), 1)
    heads = 8 * tensor
    stand_ins = [
        f"--num-layers={first + last + stages * layers_per_stage}",
        f"--hidden-size={128 * heads}",
        f"--num-attention-heads={heads}",
        f"--ffn-hidden-size={512 * heads}",
    ]
    experts = size("--expert-model-parallel-size")
    if experts > 1:
        stand_ins.append(f"--num-experts={8 * experts}")
    return tuple(stand_ins)


#: The teacher options that the deployment's teacher engine sets, by name without the family prefix.
TEACHER_OPTIONS = frozenset({"teacher-url", "teacher-model-path", "teacher-timeout"})


class SlimeJobs(LocalJobComponent):
    """The jobs of one Slime save root: their directories, the starts they continue from, and the snapshots.

    ``args`` are Slime's parsed arguments: the deployment's, without a loss family, in the component, and those
    of the job's loss family in a driver's runner. ``lora`` is whether
    the actor trains a LoRA adapter. A job's ``objective`` resolves by a built-in name or as a reference
    (``resolve_objective``). Beside the checkpoint roots, ``reef-jobs/``
    holds the jobs (see ``LocalJobComponent``) and ``reef-starts/rollout_<id>/``
    the start of each saved rollout: its ``start.json`` and, with LoRA, the
    published snapshot in ``release/adapter/``; ``reef-starts/base/`` is the
    start of the startup weights, which holds its ``start.json`` alone. A job trains only from a start in
    ``reef-starts/``, whose checkpoints this save root holds. ``SlimeTrainingComponent`` (the component
    Reef calls) and ``SlimeJobRunner`` (the driver that trains a job) are the
    two subclasses, over the same directories. A subclass says which starts a job may continue,
    ``check_start``, and with which arguments workers train a job's loss family and algorithm options,
    ``loss_family_args``.
    ``facts`` are the ``SlimeFacts`` of ``args``, made with the component: the name, the artifact format (full
    weights, or with LoRA the PEFT adapter of the workers' rank), the default start's inputs and the root start
    check are its answers.
    """

    facts: SlimeFacts

    def __init__(self, args: SlimeArguments, *, lora: bool) -> None:
        self.args = args
        self.lora = lora
        root = self.root_of(args)
        self.root = root
        self.starts_root = root / STARTS_DIRECTORY
        # The start of the startup weights, which the workers make from the model when they start.
        self.base_start_dir = self.starts_root / BASE_START
        if not (self.base_start_dir / START_STATE).exists():
            SlimeStart(None, None, {}, None).write(self.base_start_dir)
        super().__init__(SlimeFacts.from_parsed(args, lora=lora), root / JOBS_DIRECTORY)

    @staticmethod
    def root_of(args: SlimeArguments) -> Path:
        """The save root of ``args``: the directory of the checkpoint roots, the jobs and the starts."""
        return save_root(args.save_hf)

    @abstractmethod
    def check_start(self, job: TrainingJob, parameters: SlimeJobParameters) -> None:
        """Raise ``ValueError`` unless the workers can continue the start of ``job``, whose parameters are
        ``parameters``."""

    @abstractmethod
    def loss_family_args(self, family: SlimeAlgorithm, parameters: SlimeJobParameters) -> SlimeArguments:
        """The arguments of the workers that train a job of the loss family ``family`` whose parameters are
        ``parameters``: the job's ``options`` and ``algorithm_options`` with the deployment's arguments.

        ``ValueError``: the family or the options cannot run with the deployment's arguments.
        """

    def check_start_root(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` unless the start of ``job`` is in this save root's starts."""
        if Path(job.start).parent != self.starts_root:
            raise ValueError(
                f"the start {job.start} is not in {self.starts_root}: the workers train only from the checkpoints "
                "of their own save root"
            )

    @property
    def base_start(self) -> str:
        """The start of the startup weights, which the workers load when they first start."""
        return str(self.base_start_dir)

    def root_start(self, root: ScenarioRoot) -> str:
        """The startup weights, when ``root`` came from the default start of this configuration; else ``ValueError``.

        Slime's workers load ``hf_checkpoint`` when they start and cannot load a snapshot, so they train a scenario
        only when its root came from the same configured inputs, with the same model. The method reads the root's
        source and none of its files: a base root (``SlimeFacts.default_start``) and a root that an older Reef wrote
        with the model's files or an untrained adapter start the same job.
        """
        self.facts.check_root_start(root)
        model, configured = root.source.inputs[MODEL_INPUT], self.facts.default_start_inputs.get(MODEL_INPUT)
        if model != configured:
            raise ValueError(
                f"these workers train the model {configured!r} only, but the scenario's root snapshot came from the "
                f"model {model!r}"
            )
        return self.base_start

    def import_start(self, artifact_dir: Path) -> str:
        """The start that the snapshot in ``artifact_dir`` came from (``published_start``); ``ValueError``, the
        facts' refusal, for a snapshot that notes none.

        The workers load that start's Megatron checkpoint, with its optimizer state when it holds one, not the
        snapshot's weights. ``check_job`` checks that the start is in this save root and that retention kept its
        checkpoint.
        """
        self.facts.check_import_start(artifact_dir)
        return published_start(artifact_dir)

    def job_parameters(self, parameters: Mapping[str, Any]) -> SlimeJobParameters:
        """``parameters`` as a value. ``ValueError``: a parameter is unknown or malformed, the objective does not
        resolve (``resolve_objective``), or the objective refuses the scheduling."""
        job_parameters = SlimeJobParameters.from_parameters(parameters)
        resolve_objective(job_parameters.objective).validate_scheduling(job_parameters.scheduling)
        return job_parameters

    def job_loss_family(self, objective: str) -> SlimeAlgorithm:
        """The loss family of the algorithm that a job's ``objective`` names (``objective_loss_family``)."""
        return objective_loss_family(objective)

    def check_job(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` for a job that the workers cannot train.

        The job's start must be in this save root, its parameters must parse, and its objective must resolve to a
        loss family. That family, with the job's ``options`` and ``algorithm_options``, must run with the deployment's
        arguments (``loss_family_args``): for example, a family that needs the critic is refused when the deployment
        starts no critic, a job whose options miss a flag that Slime requires is refused, and an option that
        ``training.options`` also sets is refused. A dataset job needs the ``slime``
        family, and a task job needs the conditions of ``check_task_jobs``.
        """
        self.check_start_root(job)
        parameters = self.job_parameters(job.parameters)
        family = self.job_loss_family(parameters.objective)
        dataset_family = family.loss_family == SLIME_NATIVE_FAMILY
        if parameters.dataset is not None:
            if not dataset_family:
                raise ValueError(f"a dataset job needs the {SLIME_NATIVE_FAMILY!r} loss family, which Slime trains")
            if job.sample_count:
                raise ValueError("a dataset job has no samples: Slime rolls out the dataset's prompts")
        elif dataset_family and job.kind != "task":
            raise ValueError(f"the {SLIME_NATIVE_FAMILY!r} loss family trains only dataset jobs and task jobs")
        if job.kind == "task":
            tasks = [item for item in job.read_data().samples if isinstance(item, TaskSample)]
            self.check_task_jobs(job.parameters)
            names = [task_name(task) for task in tasks]
            if len(set(names)) != len(names):
                raise ValueError("the tasks of one job need distinct names: each name groups its task's samples")
        elif parameters.harbor is not None:
            raise ValueError("the harbor parameter applies only to a job of tasks")
        self.loss_family_args(family, parameters)
        self.check_start(job, parameters)

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """A task job runs Slime's own loop, with Harbor rollouts as its generate step, as ``harbor`` says.

        Slime computes its advantages and trains its loss, so the job's objective has the ``slime`` loss family, and
        the arguments of that family must leave that loop's generate step and data source to the job
        (``check_task_job_options``). ``ValueError``: the parameters or the options do not allow it.
        """
        job_parameters = self.job_parameters(parameters)
        if job_parameters.harbor is None:
            raise ValueError("a task job needs the harbor parameter as an object")
        family = self.job_loss_family(job_parameters.objective)
        if family.loss_family != SLIME_NATIVE_FAMILY:
            raise ValueError(
                f"a task job's objective needs the {SLIME_NATIVE_FAMILY!r} loss family, not {family.loss_family!r}; "
                "name slime_dataset, or a method on that family"
            )
        if job_parameters.learning_rate_schedule is not None or job_parameters.scheduling != StepScheduling():
            raise ValueError(
                "a task job trains on Slime's own loop: Slime's options set its learning rate and optimizer steps, "
                "so remove learning_rate_schedule and scheduling"
            )
        check_task_job_options(self.loss_family_args(family, job_parameters))


# -- Building the component -----------------------------------------------------------------------


@dataclass(frozen=True)
class SlimeSettings:
    """What the Reef server's runtime factory builds the Slime component from.

    ``arguments`` are the native Slime arguments, with Reef's retention
    options, and without a loss family. ``teacher_options`` are the options
    that the deployment's teacher engine sets, by name without the family
    prefix: ``TEACHER_OPTIONS``, or empty without a teacher engine. A job's
    driver gives each option to the workers as the flag
    ``--<loss_family>-<name>`` of the job's family, with the job's own
    ``algorithm_options`` (``job_slime_arguments``).
    ``execution`` holds the deployment's ``execution`` and ``executors``
    sections, which select the training workers' executor. ``ray_address``
    and ``namespace`` name the Ray cluster the workers run on.
    ``train_timeout_s`` bounds one worker call, in seconds. The strings are
    non-empty and the timeout is positive. ``SlimeComponentFactory`` makes the
    value; ``SlimeTrainingComponent`` reads it and hands it to each job's driver, whose
    ``start_slime_runner`` reads it.
    """

    arguments: tuple[str, ...]
    execution: Mapping[str, Any]
    ray_address: str
    namespace: str
    train_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S
    teacher_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.teacher_options, Mapping) or set(self.teacher_options) - TEACHER_OPTIONS:
            raise ValueError(f"SlimeSettings.teacher_options holds only {', '.join(sorted(TEACHER_OPTIONS))}")
        for name, value in (("ray_address", self.ray_address), ("namespace", self.namespace)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"SlimeSettings.{name} must be a non-empty string")
        if not isinstance(self.execution, Mapping) or set(self.execution) - {"execution", "executors"}:
            raise ValueError("SlimeSettings.execution holds only the execution and executors sections")
        if isinstance(self.train_timeout_s, bool) or not isinstance(self.train_timeout_s, int | float):
            raise ValueError("SlimeSettings.train_timeout_s must be a number")
        if not self.train_timeout_s > 0:
            raise ValueError("SlimeSettings.train_timeout_s must be positive")


class SlimeTrainingComponent(SlimeJobs):
    """The Slime component that Reef calls: it runs each job in a driver process of its own.

    ``settings`` are the deployment's Slime arguments. Building the component parses them once, without a loss
    family and without starting anything, so a malformed option fails at deployment, and checks the checkpoint
    storage. In this parse, the flags that Slime requires and each job sets have stand-in values
    (``STARTUP_JOB_ARGUMENTS``). ``check_job`` then refuses a job whose loss family and options cannot run with
    the deployment's arguments (``loss_family_args``). It refuses to start when the options as written state other
    facts than the parsed arguments (``SlimeFacts``): then a service that reads the facts without the component
    would describe other snapshots than the workers save.
    ``run`` writes the settings of the job's save root (``save_root_settings``) to the job's ``driver.json`` and
    starts ``python -m reef.train.slime_backend.driver`` on the job's directory,
    with its output in ``driver.log``; the driver records the job's
    checkpoints there and its metrics in ``driver-result.json``. A cancel or
    ``close`` stops the driver (SIGTERM, then SIGKILL after
    ``DRIVER_STOP_TIMEOUT_S``); a closed job resumes in a new driver after a
    restart.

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
        self.settings = settings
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
        super().__init__(args, lora=lora)

    def check_start(self, job: TrainingJob, parameters: SlimeJobParameters) -> None:
        """A job's driver loads the checkpoint that the job continues: any rollout whose Megatron checkpoint
        retention kept in the job's save root, or the startup weights (``check_start_checkpoint``)."""
        args = self.save_root_args(self.save_root_of(job))
        rollout_id = continued_rollout_id(job, self.job_directory(job.job_id), Path(args.save))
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
        name trains from the startup weights again. The component's own ``root`` stays where it is."""
        root = scenario_save_root(self.root, scenario)
        if not root.is_dir():
            return
        archive = self.root / ARCHIVED_SCENARIO_ROOTS
        archive.mkdir(exist_ok=True)
        root.rename(archive / f"{root.name}-{uuid.uuid4().hex[:8]}")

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

    def dispose_command(self) -> list[str]:
        """The command that disposes the component's Slime serving session, in a Ray session of its own."""
        python = os.environ.get("REEF_PYTHON", sys.executable)
        settings = self.settings
        return [
            python,
            "-m",
            "reef.train.slime_backend.driver",
            "--dispose",
            str(self.root),
            settings.ray_address,
            settings.namespace,
        ]

    def close_resources(self) -> None:
        """Dispose the serving session that a task job's driver left: its engines, router and GPUs."""
        if not (self.root / SERVING_FILE).exists():
            return
        with open(self.root / SERVING_LOG, "ab") as log:
            subprocess.run(self.dispose_command(), cwd=self.root, stdout=log, stderr=subprocess.STDOUT, check=True)

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        root = self.save_root_of(job)
        owner = save_root_scenario(root)
        if owner is not None and owner != job.scenario:
            raise RuntimeError(f"the save root {root} trains scenario {owner!r}, not {job.scenario!r}")
        model = self.model_of(job)
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / SCENARIO_FILE, {"scenario": job.scenario, **({} if model is None else {"model": model})})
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
        write_json(directory / DRIVER_FILE, settings_to_json(self.save_root_settings(root, model_dir)))
        (directory / DRIVER_RESULT_FILE).unlink(missing_ok=True)
        with open(directory / DRIVER_LOG, "ab") as log:
            # The job's directory as the working directory: ``python -m`` puts it first on the import path, where
            # no other ``reef`` package can shadow the installed one.
            driver = subprocess.Popen(
                self.driver_command(directory),
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            while driver.poll() is None:
                if self.stopping(directory):
                    # A cancelled job already has its result; a closed one resumes after a restart.
                    return {}
                time.sleep(1)
        finally:
            stop_driver(driver)
        if driver.returncode != 0:
            tail = (directory / DRIVER_LOG).read_text(errors="replace")[-2000:]
            raise RuntimeError(f"the Slime driver exited with {driver.returncode}; the end of {DRIVER_LOG}:\n{tail}")
        result = read_json(directory / DRIVER_RESULT_FILE)
        if result is None:
            raise RuntimeError(f"the Slime driver exited without {DRIVER_RESULT_FILE}")
        return result["metrics"]


def stop_driver(driver: subprocess.Popen[bytes]) -> None:
    """Stop a driver that still runs: SIGTERM to its process group, then SIGKILL after ``DRIVER_STOP_TIMEOUT_S``."""
    if driver.poll() is not None:
        return
    os.killpg(driver.pid, signal.SIGTERM)
    try:
        driver.wait(timeout=DRIVER_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(driver.pid, signal.SIGKILL)
        driver.wait()


def scenario_save_root(root: Path, scenario: str) -> Path:
    """The save root of ``scenario`` under the component's save root ``root``: ``SCENARIO_ROOTS/<name>-<digest>``.

    ``<name>`` is the scenario with each character outside ``[A-Za-z0-9_.-]`` replaced by ``-``, at most 48 of them,
    and ``<digest>`` the first 12 hexadecimal digits of the scenario's SHA-256, so no two scenarios share a root.
    """
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", scenario)[:48]
    return root / SCENARIO_ROOTS / f"{name}-{hashlib.sha256(scenario.encode()).hexdigest()[:12]}"


def save_root_scenario(root: Path) -> str | None:
    """The scenario that the save root ``root`` names (``SCENARIO_FILE``), or None before its first job."""
    record = read_json(root / SCENARIO_FILE)
    return None if record is None else str(record["scenario"])


def settings_to_json(settings: SlimeSettings) -> dict[str, Any]:
    """``settings`` as a JSON object, which ``settings_from_json`` reads back."""
    value = asdict(settings)
    return {
        **value,
        "arguments": list(settings.arguments),
        "execution": dict(settings.execution),
        "teacher_options": dict(settings.teacher_options),
    }


def settings_from_json(value: Mapping[str, Any]) -> SlimeSettings:
    return SlimeSettings(**{**value, "arguments": tuple(value["arguments"])})


def continued_rollout_id(job: TrainingJob, directory: Path, megatron_root: Path) -> int | None:
    """The rollout whose checkpoint the next driver of ``job`` loads, or ``None`` for the startup weights.

    ``directory`` is the job's directory, which may not exist yet, and ``megatron_root`` the actor's Megatron root.
    A job continues its start until it saves a rollout, and then its last saved rollout. After a restart that
    stopped it once Megatron saved a rollout (``ROLLOUT_FILE`` names Megatron's latest iteration), it continues
    that rollout, which ``SlimeJobRunner.run`` then records.
    """
    started = read_json(directory / ROLLOUT_FILE)
    if started is not None and started["rollout_id"] == latest_megatron_iteration(megatron_root):
        return started["rollout_id"]
    saved = saved_checkpoints(directory)
    return SlimeStart.read(Path(saved[-1].path if saved else job.start)).rollout_id


def objective_loss_family(objective: str) -> SlimeAlgorithm:
    """The loss family of the algorithm that a job's ``objective`` names.

    The objective resolves with ``resolve_objective``, and its family, by its name or reference
    (``loss_family_reference``), with ``resolve_loss_family``. ``ValueError``: either does not resolve.
    """
    family = loss_family_reference(resolve_objective(objective))
    try:
        return resolve_loss_family(family)
    except UnknownLossFamilyError as exc:
        raise ValueError(f"Slime has no loss family {family!r} for the job's objective: {exc}") from exc


def job_arguments(settings: SlimeSettings, options: Mapping[str, object]) -> tuple[str, ...]:
    """The deployment's Slime arguments, ``settings.arguments``, then the flags of a job's ``options``.

    ``ValueError``: the deployment's arguments also set one of the options.
    """
    job_options = normalize_native_options(options)
    both = sorted(job_options.keys() & written_flags(settings.arguments))
    if both:
        raise ValueError(
            f"the job's options and training.options both set {', '.join(both)}; keep it in the job's options"
        )
    return (*settings.arguments, *native_arguments(job_options))


def written_flags(arguments: Sequence[str]) -> set[str]:
    """The flag names, without ``--``, that ``arguments`` set."""
    return {argument[2:].partition("=")[0] for argument in arguments if argument.startswith("--")}


def job_slime_arguments(
    settings: SlimeSettings, family: SlimeAlgorithm, parameters: SlimeJobParameters
) -> tuple[SlimeArguments, object | None, RetentionSettings]:
    """The parsed arguments of the workers that train a job of the loss family ``family`` whose parameters are
    ``parameters``, the family's driver config, and the checkpoint retention of the deployment's arguments.

    The arguments are ``job_arguments`` of the job's ``options``, parsed by ``prepare_slime_arguments`` without the
    family's own flags, which Slime does not read. Each option of the job's ``algorithm_options`` and of
    ``settings.teacher_options`` becomes the flag ``--<loss_family>-<name>``, an underscore in its name a dash, and
    ``loss_family_arguments`` applies the family to a copy of the parsed arguments with those flags. ``ValueError``:
    an option name is no flag name, the deployment's arguments also set one of these flags or one of the job's
    options, or, with a teacher engine, the options or the deployment's arguments set a teacher option or the
    family's ``teacher-checkpoint``. ``ValueError`` or ``RuntimeError``: the family cannot run with the arguments.
    """
    name = family.loss_family
    arguments = with_reference_model(job_arguments(settings, parameters.options))
    options = normalize_native_options(parameters.algorithm_options)
    flags = {f"{name}-{option}": value for option, value in options.items()}
    teacher_flags = {f"{name}-{option}": value for option, value in settings.teacher_options.items()}
    written = written_flags(arguments)
    if teacher_flags and written & {*teacher_flags, f"{name}-teacher-checkpoint"}:
        raise ValueError(
            "the teacher section sets the teacher URL, model path and timeout and replaces the teacher "
            "checkpoint: remove them from training.options"
        )
    if teacher_flags and options.keys() & {*TEACHER_OPTIONS, "teacher-checkpoint"}:
        raise ValueError(
            "the teacher section sets the teacher URL, model path and timeout and replaces the teacher "
            "checkpoint: remove them from the job's algorithm_options (recipe.algorithm)"
        )
    both = sorted(flags.keys() & written)
    if both:
        raise ValueError(
            f"the job's algorithm_options (recipe.algorithm) and training.options both set {', '.join(both)}; "
            "keep it in recipe.algorithm"
        )
    family_arguments = [*arguments, *native_arguments({**flags, **teacher_flags})]
    # The family's own flags never reach Slime's parser, which does not know them. The family reads its options
    # from all of them, the teacher engine's included.
    _, slime_arguments = family.parse_driver_options(family_arguments)
    args, retention = prepare_slime_arguments(slime_arguments, execution=settings.execution)
    family_args, family_config = loss_family_arguments(args, family, family_arguments)
    return family_args, family_config, retention


def with_reference_model(arguments: Sequence[str]) -> list[str]:
    """``arguments``, followed by ``--ref-load`` of the job's model (``--hf-checkpoint``) when they train with a KL
    term (``--kl-coef`` other than 0, or ``--use-kl-loss``) and name no ``--ref-load``: the reference policy of the KL
    term is the model that the job starts from. Arguments without a KL term, with a ``--ref-load``, or without a
    model stay as they are."""
    result = list(arguments)
    if option_values(result, "--ref-load") is not None:
        return result
    models = option_values(result, "--hf-checkpoint")
    coefficients = option_values(result, "--kl-coef")
    uses_kl = "--use-kl-loss" in explicit_flag_names(result) or (
        coefficients is not None and float(coefficients[-1]) != 0
    )
    if models and uses_kl:
        result.append(f"--ref-load={models[-1]}")
    return result


__all__ = ["SlimeSettings", "SlimeStart", "SlimeTrainingComponent"]
