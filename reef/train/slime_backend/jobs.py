"""Job validation, checkpoint continuation and driver files shared by the Slime service and job runner."""

from __future__ import annotations

import os
import tempfile
from abc import abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from reef.artifact.base_root import MODEL_INPUT
from reef.core.errors import InternalError
from reef.core.training_jobs import SavedCheckpoint
from reef.execution.executor.arguments import normalize_native_options
from reef.protocol.samples import TaskSample
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json
from reef.train.component import ScenarioRoot
from reef.train.local_jobs import LocalJobComponent, saved_checkpoints
from reef.train.slime_backend.checkpoints import (
    BASE_START,
    JOBS_DIRECTORY,
    PUBLISHED_START,
    START_STATE,
    STARTS_DIRECTORY,
    SlimeStart,
    ensure_root_id,
    resolve_published_start,
    write_published_start,
)
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    UnknownLossFamilyError,
    loss_family_reference,
    resolve_loss_family,
)
from reef.train.slime_backend.objectives.native import TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import latest_megatron_iteration
from reef.train.slime_backend.rollouts import check_task_job_options, check_weights_age_limit, overlaps_training
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import TooManyRolloutsFailedError, task_name

#: The rollout a job trains and the job's steps through it, written before the workers train it. Slime's own loop
#: writes it before it generates the rollout, and again before the save with the checkpoint's retention reward. For a
#: task job, the loop also writes it when the rollout is generated, with ``result_count``: the number of rows that
#: ``TASK_ROLLOUTS_FILE`` then has.
ROLLOUT_FILE = "rollout.json"
#: The settings a job's driver starts with, in the job's directory.
DRIVER_FILE = "driver.json"
#: The component's copy of the deployment's ``--megatron-config-path`` file, in the job's directory. The job's driver
#: reads the copy, so a later change of the deployment's file does not change the job. A job has no copy when a custom
#: config or a provided algorithm can choose another file (``SlimeTrainingComponent.write_driver_files``).
ROLE_CONFIG_FILE = "role-config.yaml"
#: The metrics of a job that its driver finished, in the job's directory.
DRIVER_RESULT_FILE = "driver-result.json"
#: The metrics of a job whose driver failed, in the job's directory, always with ``trained_steps``. It has the error too
#: when that is a ``JobFailedWithMetricsError``.
DRIVER_ERROR_FILE = "driver-error.json"
#: The error and metrics of a job that a driver refused (``TooManyRolloutsFailedError``), in the job's directory. A
#: refusal is final, so it has its own file: no other failure writes it, and no restart removes it.
DRIVER_REFUSAL_FILE = "driver-refusal.json"
#: The output of a job's drivers, in the job's directory.
DRIVER_LOG = "driver.log"
#: The exit status of a driver that could not release its workers, which can then still run. After a failed job or
#: start, a driver that released its workers exits with 1 instead.
RELEASE_FAILED_EXIT_STATUS = 4
#: In the component's save root, the last job of a driver that took workers and has not confirmed their release:
#: ``{"job": <job ID>}``. Only a process that holds the lock of the drivers (``DRIVER_LOCK_FILE``) uses the file. While
#: it exists and no driver runs, no component starts a driver or archives a scenario. Only the driver removes it, or an
#: operator who checked that the driver and its workers ended.
UNRELEASED_DRIVER_FILE = "reef-unreleased-driver.json"
#: The loss family that leaves the training signal to Slime (``reef.train.slime_backend.objectives.native``).
SLIME_NATIVE_FAMILY = "slime"


def recorded_refusal(directory: Path) -> TooManyRolloutsFailedError | None:
    """The refusal in ``DRIVER_REFUSAL_FILE`` of the job in ``directory``, or None when no driver refused the job."""
    refusal = read_json(directory / DRIVER_REFUSAL_FILE)
    return None if refusal is None else TooManyRolloutsFailedError(refusal["error"], refusal["metrics"])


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
    two implementations over the same directories. A subclass says which starts a job may continue,
    ``check_start``, and with which arguments workers train a job's loss family and algorithm options,
    ``loss_family_args``.
    ``facts`` are the ``SlimeFacts`` of ``args``, made with the component: the name, the artifact format (full
    weights, or with LoRA the PEFT adapter of the workers' rank), the default start's inputs and the root start
    check are its answers.
    """

    facts: SlimeFacts
    #: An image patches Slime and Megatron after it installs them.
    source_packages = ("reef", "slime", "slime_plugins", "megatron")

    def __init__(self, args: SlimeArguments, *, lora: bool) -> None:
        self.args = args
        self.lora = lora
        root = self.root_of(args)
        self.root = root
        self.root_id = ensure_root_id(root)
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

    @contextmanager
    def upload_checkpoint_dir(self, checkpoint: SavedCheckpoint) -> Iterator[Path]:
        """Yield the directory to validate and upload for ``checkpoint``.

        For legacy snapshots whose ``PUBLISHED_START`` lacks ``root_id`` and ``relative_start`` while the relocated
        ``checkpoint.path`` lies under ``self.root``, stage an upload-local directory that symlinks all other entries
        and writes a ``PUBLISHED_START`` carrying ``self.root_id`` and ``relative_start``, leaving the shared artifact
        untouched on disk.
        """
        if checkpoint.artifact_path is None:
            raise InternalError(f"the {self.facts.name} training component reported a checkpoint with no directory")
        artifact_dir = Path(checkpoint.artifact_path)
        start_dir = Path(checkpoint.path)
        note: dict[str, Any] | None = None
        if (artifact_dir / PUBLISHED_START).exists():
            try:
                note = read_json(artifact_dir / PUBLISHED_START)
            except ValueError:
                note = None
        has_root_ref = (
            note is not None
            and isinstance(note.get("root_id"), str)
            and bool(note["root_id"])
            and isinstance(note.get("relative_start"), str)
            and bool(note["relative_start"])
        )
        if note is None or not start_dir.is_relative_to(self.root) or has_root_ref:
            yield artifact_dir
            return
        relative_start = start_dir.relative_to(self.root).as_posix()
        with tempfile.TemporaryDirectory(prefix="reef-slime-upload-") as temporary:
            staged = Path(temporary) / "artifact"
            staged.mkdir()
            for entry in artifact_dir.iterdir():
                if entry.name == PUBLISHED_START:
                    continue
                os.symlink(entry.absolute(), staged / entry.name)
            write_published_start(staged, start_dir, root_id=self.root_id, relative_start=relative_start)
            yield staged

    def import_start(self, artifact_dir: Path) -> str:
        """The start that the snapshot in ``artifact_dir`` came from (``published_start``); ``ValueError``, the
        facts' refusal, for a snapshot that notes none.

        The workers load that start's Megatron checkpoint, with its optimizer state when it holds one, not the
        snapshot's weights. ``check_job`` checks that the start is in this save root and that retention kept its
        checkpoint.
        """
        self.facts.check_import_start(artifact_dir)
        return resolve_published_start(artifact_dir, root=self.root, root_id=self.root_id)

    def job_parameters(self, parameters: Mapping[str, Any], *, is_submitted: bool = False) -> SlimeJobParameters:
        """``parameters`` as a value. ``ValueError``: a parameter is unknown or malformed, the objective does not
        resolve (``resolve_objective``), or the objective refuses the scheduling. ``is_submitted`` is that of
        ``SlimeJobParameters.from_parameters``."""
        job_parameters = SlimeJobParameters.from_parameters(parameters, is_submitted=is_submitted)
        resolve_objective(job_parameters.objective).validate_scheduling(job_parameters.scheduling)
        return job_parameters

    def check_job(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` for a job that the workers cannot train.

        The job's start must be in this save root, its parameters must parse, and its objective must resolve to a
        loss family. That family, with the job's ``options`` and ``algorithm_options``, must run with the deployment's
        arguments (``loss_family_args``): for example, a family that needs the critic is refused when the deployment
        starts no critic, a job whose options miss a flag that Slime requires is refused, and an option that
        ``training.options`` also sets is refused, and so is an option of a loss term that the family does not train
        (``SlimeAlgorithm.check_job_options``). A dataset job needs the ``slime``
        family, and a task job needs the conditions of ``check_task_jobs``.
        """
        self.check_start_root(job)
        parameters = self.job_parameters(job.parameters)
        family = objective_loss_family(parameters.objective)
        dataset_family = family.loss_family == SLIME_NATIVE_FAMILY
        if parameters.dataset is not None:
            if not dataset_family:
                raise ValueError(f"a dataset job needs the {SLIME_NATIVE_FAMILY!r} loss family, which Slime trains")
            if job.data.sample_count:
                raise ValueError("a dataset job has no samples: Slime rolls out the dataset's prompts")
        elif dataset_family and job.data.kind != "task":
            raise ValueError(f"the {SLIME_NATIVE_FAMILY!r} loss family trains only dataset jobs and task jobs")
        if job.data.kind == "task":
            tasks = [item for item in job.data.read().samples if isinstance(item, TaskSample)]
            self.check_task_jobs(job.parameters)
            names = [task_name(task) for task in tasks]
            if len(set(names)) != len(names):
                raise ValueError("the tasks of one job need distinct names: each name groups its task's samples")
        elif parameters.harbor is not None:
            raise ValueError("the harbor parameter applies only to a job of tasks")
        args = self.loss_family_args(family, parameters)
        family.check_job_options(normalize_native_options(parameters.options), args)
        if parameters.dataset is not None and overlaps_training(args):
            raise ValueError(f"a dataset job cannot run with --rollout-function-path {TASK_ASYNC_ROLLOUT_PATH}")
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
        family = objective_loss_family(job_parameters.objective)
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
        args = self.loss_family_args(family, job_parameters)
        check_task_job_options(args)
        check_weights_age_limit(args, job_parameters.harbor.max_weights_age)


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
