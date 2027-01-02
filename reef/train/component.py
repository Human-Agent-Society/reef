"""Bounded training jobs and the training components that run them.

Reef submits a ``TrainingJob`` to a ``TrainingComponent``. The component runs
its framework's own training loop over the job's data, starting from the job's
start, and saves checkpoints. Reef reads the job's ``JobStatus``, evaluates each
saved checkpoint as a candidate, and serves the ones that pass. The job's
``parameters`` belong to the backend: Reef reads none of them, and they
override the backend's own defaults. A component keeps its own training state,
such as an objective's counters or an optimizer's search state, inside the
checkpoints it saves, so a job that starts from a checkpoint continues it.

A ``TrainingComponentFactory`` builds a component from the component config
of a training deployment (``build_training_component``). The same factory states the backend's
``TrainingBackendFacts`` from that config, without a component (``training_backend_facts``): a service that does not
run the component reads them, and a new scenario's root snapshot holds the default start that they write.

Only the training service builds the component. Control holds the facts and the jobs queue
(``reef.train.service.worker``): it names the snapshot that a job starts from (``SnapshotStart``), and the training
service makes the component's start of it when it takes the job.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from reef.artifact.artifact import Artifact
from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import base_root_of
from reef.artifact.components import ArtifactLayout, ComponentSpec
from reef.artifact.files import ArtifactFiles
from reef.core.config import ConfiguredFactory
from reef.core.errors import InternalError, RuntimeConfigError
from reef.core.snapshot import RootSource
from reef.core.training_jobs import JobStatus, SavedCheckpoint, TrainingAttempt
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.core.work.jobs import JobPayload
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.samples import SampleKind
from reef.protocol.training.modalities import TEXT_ONLY, check_modalities
from reef.storage.data.training_job import TrainingJob

#: The first characters of a start that names a snapshot (``SnapshotStart.to_text``). No component's own start
#: begins with them.
SNAPSHOT_START_PREFIX = "snapshot:"


class JobCheckPendingError(ReefError):
    """``TrainingComponent.submit`` recorded nothing, because the training service has not answered the check of
    the job yet. A later ``submit`` of a job with the same ID reads the answer."""


@dataclass(frozen=True)
class JobDraft:
    """A job whose data is not written yet, as far as Reef knows it before it reads a sample's content.

    Values: ``job_id`` is the ID that the job will have, and ``scenario`` its scenario, both non-empty.
    ``parameters`` is the job's parameters, with the component's defaults. ``sample_kind`` is the kind of its samples:
    a job without samples has no data to wait for, and no draft.
    Purpose: ``JobLoop`` makes it from a training request, and ``TrainingComponent.check_draft`` reads it.
    """

    job_id: str
    scenario: str
    parameters: Mapping[str, Any]
    sample_kind: SampleKind

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("JobDraft.job_id must be a non-empty string")
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("JobDraft.scenario must be a non-empty string")


@dataclass(frozen=True)
class SnapshotStart:
    """A job's start that names a snapshot of the job's scenario, for the training service to resolve.

    Values: ``revision`` is the non-empty revision of the snapshot. ``root`` is the ``RootSource`` of the job's
    component when the snapshot is the scenario's root and the job is the first of a new trainer; else None, for a
    snapshot that a ``train-from`` or a request's ``train_from`` names.

    ``to_text()`` is ``SNAPSHOT_START_PREFIX`` and the value as JSON; ``from_text`` of it is an equal value.
    ``from_text(text)`` is None for a text without the prefix, which is a component's own start, and raises
    ``ValueError`` for a text with the prefix that ``to_text`` did not write.

    Purpose: control's ``reef.train.service.worker.JobQueueComponent`` makes the text as the start of a job. The
    training service reads it when it takes the job (``reef.train.service.worker.resolved_job``): it gives the job's
    component of the snapshot to ``TrainingComponent.root_start`` (with ``root``) or ``import_start``.
    """

    revision: str
    root: RootSource | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.revision, str) or not self.revision:
            raise ValueError("SnapshotStart.revision must be a non-empty string")
        if self.root is not None and not isinstance(self.root, RootSource):
            raise TypeError("SnapshotStart.root must be a RootSource or None")

    def to_text(self) -> str:
        value = {"revision": self.revision, "root": None if self.root is None else self.root.to_dict()}
        return SNAPSHOT_START_PREFIX + json.dumps(value, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_text(cls, text: str) -> SnapshotStart | None:
        if not text.startswith(SNAPSHOT_START_PREFIX):
            return None
        value = json.loads(text.removeprefix(SNAPSHOT_START_PREFIX))
        if not isinstance(value, dict) or set(value) != {"revision", "root"}:
            raise ValueError(f"a snapshot start holds revision and root, not {text!r}")
        return cls(value["revision"], None if value["root"] is None else RootSource.from_dict(value["root"]))


class JobFailedWithMetricsError(InternalError):
    """A job fails, and reports metrics with its error.

    Values: the message is the reason the job fails; ``metrics`` is the job's metrics (``JobStatus.metrics``), a
    mapping that encodes as JSON with sorted keys and no NaN or infinity, as ``LocalJobComponent`` writes the job's
    result. The constructor refuses other metrics, such as a mapping whose keys mix integers and strings.
    Purpose: a component's job raises it when the job ran far enough to measure something, such as the rewards of
    its rollouts; ``LocalJobComponent`` reports the metrics in the failed job's status.
    """

    def __init__(self, message: str, metrics: Mapping[str, Any]) -> None:
        if not isinstance(metrics, Mapping):
            raise TypeError("JobFailedWithMetricsError.metrics must be a mapping")
        json.dumps(dict(metrics), allow_nan=False, sort_keys=True)
        super().__init__(message)
        self.metrics = dict(metrics)


@dataclass(frozen=True)
class ScenarioRoot:
    """A scenario's root snapshot, as one trainer's component sees it, and where the root came from.

    Values: ``artifact`` is the scenario's root snapshot, local or not. ``source`` is the root's ``RootSource``.
    ``component`` is the trainer's component of the snapshot, or None when the trainer reads the whole snapshot (a
    flat one). ``files`` is None, or the paths, relative to that component, of the only files that a reader of the
    root reads (``TrainingBackendFacts.start_files``).

    ``local_directory()`` is the directory of the component, made local (``Artifact.component_files``): with every
    file when ``files`` is None, else with at least each file of ``files`` that it has.

    Purpose: ``ScenarioFactory`` makes it when it builds a scenario's trainers, and ``Trainer.build`` gives it to
    ``TrainingComponent.root_start`` for the first job of a trainer that has no committed state.
    """

    artifact: Artifact
    source: RootSource
    component: str | None = None
    files: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, Artifact) or not isinstance(self.source, RootSource):
            raise TypeError("a scenario root is an Artifact and a RootSource")
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("a scenario root's component is a non-empty name or None")
        if self.files is not None and (
            not isinstance(self.files, tuple) or not all(isinstance(path, str) and path for path in self.files)
        ):
            raise ValueError("a scenario root's files are a tuple of relative paths or None")

    def local_directory(self) -> Path:
        """The directory of the root's component, made local as the class says; ``ValueError`` when the artifact
        has no local files."""
        local_path = self.artifact.component_files(self.component, self.files).local_path
        if local_path is None:
            raise ValueError(f"the root snapshot {self.artifact.ref.revision} has no local files to train from")
        return local_path


def component_root(root: ScenarioRoot, component: str) -> ScenarioRoot:
    """``component``'s view of the composite's root ``root``: the component's directory of the root snapshot, and,
    for a default start, the inputs of that component's own default start (the composite's default start names
    them ``<component>.<input>``)."""
    source = root.source
    if source.kind == "default":
        prefix = f"{component}."
        source = RootSource(
            "default",
            inputs={
                name.removeprefix(prefix): value for name, value in source.inputs.items() if name.startswith(prefix)
            },
        )
    return ScenarioRoot(root.artifact, source, component, root.files)


class TrainingBackendFacts(ABC):
    """What a training backend states about itself from its configuration alone, without a training component.

    Values: a backend defines one concrete type in its own package and makes a value from its own settings
    (``TrainingComponentFactory.facts``). Making a value starts no process, opens no connection and imports no
    training framework or service SDK. Each concrete type checks its fields when a value is made.

    Data: a concrete type sets each of the members below to a value of its annotated type and of the domain that
    the list states. It sets a member as a class attribute when all its values have the same one. When its
    settings decide a member, it sets the member when a value is made. ``check_data`` checks these members where a
    value enters Reef.

    - ``name``: the non-empty backend name that jobs for the component carry.
    - ``artifact_format``: the weight files that each saved checkpoint's snapshot holds, or None when an engine
      loads none: only the backend's own serving runtime reads the snapshots (for example a Tinker manifest that
      Tinker's sampler serves).
    - ``shares_scenarios``: whether jobs of several scenarios can run on the component. True exactly when a job's
      weights depend only on the job: its ``start``, data and parameters, and never on state that an earlier job
      left in the component, such as weights held in memory. Then the scenario registry lets several training
      scenarios share the component.
    - ``concurrent_jobs``: whether several jobs of one scenario can run at the same time. True exactly when a job
      depends only on its own ``start``, data and parameters, and never on a job that runs beside it or on
      ``previous_job_id``. With False the trainer submits a job only when no other job of its scenario runs.
    - ``builtin_algorithms``: the names of the backend's built-in algorithms, or None. Each name is non-empty and
      has no ``:``. A job's ``objective`` can give each name. A job names any other algorithm by the
      ``package.module:Name`` reference of its class, which the backend imports when it checks the job. A backend
      that runs no weight algorithm states an empty set. None is for a backend whose names depend on each job and
      that checks a job's ``objective`` only when it admits the job, such as a backend whose jobs each name their
      own training image. There is no default: a default would refuse every name, such as ``sft``, of a backend
      that forgot to state them.
    - ``start_files``: the non-empty paths, relative to the trainer's component of a snapshot, of the only files
      that ``check_root_start`` and ``check_import_start`` read; None when they read the whole component. An empty
      tuple means that the checks read no file. A named file that the component does not have is missing from the
      directory, as it would be from a whole copy.
    - ``algorithm_backend``: the non-empty ``WeightAlgorithm.backend`` key of the algorithm classes that the
      backend runs, or None, the default, for a backend that runs only its built-in algorithms.
    - ``trains_scenario_models``: whether the backend trains each scenario from the model that the scenario names
      (``model_start``). False, the default: every scenario starts from the model of the backend's configuration.
    - ``modalities``: what the backend's jobs can train on (``reef.protocol.training.modalities``), ``text`` alone by
      default. Control refuses a trajectory with another modality at its upload, and Reef refuses a job with one
      before the component gets it (``TrainingComponent.check_modalities``). A backend whose jobs name a training
      image states every modality that an image can train on, and refuses in ``check_job`` a job with one that its
      own image does not state.

    Relation to the component: let ``component`` be the backend's ``TrainingComponent`` of the same settings. It
    holds a value equal to these facts as ``component.facts``, and states the backend's name, its snapshots'
    format, ``shares_scenarios``, ``concurrent_jobs``, ``start_files``, the parameters schema and the job defaults
    through it alone. ``root_start`` and ``snapshot_start`` read no file of a start but those of ``start_files``.
    ``check_root_start(root)`` raises exactly when ``component.root_start(root)`` raises, and
    ``check_import_start(artifact_dir)`` exactly when ``component.import_start(artifact_dir)`` raises, each with the
    same message. ``builtin_algorithms``, when it is not None, holds exactly the names that the component resolves
    as a job's ``objective`` (``reef.train.objectives.resolve_algorithm``): the facts read the built-in names from
    the table that the component resolves them with, so the two cannot differ. Only the facts state the default
    start: the component has no ``default_start`` and no ``default_start_inputs``. ``default_start().inputs``
    equals ``default_start_inputs``, and ``component.root_start`` accepts a root that holds ``default_start()``:
    the component starts training from the files that the facts write.

    A member reads at most the settings, the files that a caller hands it (``check_root_start`` reads the root
    snapshot's files), and local paths that the settings name. ``check_root_start`` and ``check_import_start``
    read no file of a start but those that ``start_files`` names, so control fetches only those. No member writes
    a file, calls the backend's service or needs a running component. What needs one stays on
    ``TrainingComponent`` and runs in the training service: the start of a job (``root_start``, ``import_start``),
    ``check_remote_artifact``, ``check_task_jobs``, ``check_job``, ``changed_parts`` and the jobs themselves.

    Purpose: control builds no training component. The scenario factory writes the root snapshot of a new scenario
    from ``default_start`` and checks an item root with ``check_root_start`` (``reef.control.scenario.live_objects``).
    Control's view of the jobs queue (``reef.train.service.worker.JobQueueComponent``) answers a trainer from the facts
    and asks the training service for the rest. The inference service reads ``artifact_format``. Control
    makes local only the ``start_files`` of a start before it calls the two checks (``ScenarioRoot.files``,
    ``reef.train.service.worker.JobQueueComponent``), so a check of weights fetches no weight file.
    """

    name: str
    artifact_format: ArtifactFormat | None
    shares_scenarios: bool
    concurrent_jobs: bool
    builtin_algorithms: frozenset[str] | None
    start_files: tuple[str, ...] | None
    algorithm_backend: str | None = None
    trains_scenario_models: bool = False
    modalities: frozenset[str] = TEXT_ONLY

    def check_data(self) -> None:
        """Raise ``TypeError`` naming the type and the member when a data member is missing or outside its domain.

        Every place where a value enters Reef calls it: ``training_backend_facts``, ``LiveObjects``,
        ``TrainingArtifactLayout`` and ``JobQueueComponent``. A missing member then fails there, not when a
        caller first reads it.
        """
        owner = type(self).__name__
        try:
            name, artifact_format, builtin_algorithms, start_files, algorithm_backend, modalities = (
                self.name,
                self.artifact_format,
                self.builtin_algorithms,
                self.start_files,
                self.algorithm_backend,
                self.modalities,
            )
            flags = {
                "shares_scenarios": self.shares_scenarios,
                "concurrent_jobs": self.concurrent_jobs,
                "trains_scenario_models": self.trains_scenario_models,
            }
        except AttributeError as exc:
            raise TypeError(f"{owner} sets no data member {exc.name}") from exc
        if not isinstance(name, str) or not name:
            raise TypeError(f"{owner}.name must be a non-empty string, got {name!r}")
        if artifact_format is not None and not isinstance(artifact_format, ArtifactFormat):
            raise TypeError(f"{owner}.artifact_format must be an ArtifactFormat or None, got {artifact_format!r}")
        for flag, value in flags.items():
            if not isinstance(value, bool):
                raise TypeError(f"{owner}.{flag} must be a bool, got {value!r}")
        if builtin_algorithms is not None and (
            not isinstance(builtin_algorithms, frozenset)
            or not all(isinstance(each, str) and each and ":" not in each for each in builtin_algorithms)
        ):
            raise TypeError(
                f"{owner}.builtin_algorithms must be None or a frozenset of non-empty names without ':', "
                f"got {builtin_algorithms!r}"
            )
        if start_files is not None and (
            not isinstance(start_files, tuple) or not all(isinstance(path, str) and path for path in start_files)
        ):
            raise TypeError(f"{owner}.start_files must be None or a tuple of non-empty paths, got {start_files!r}")
        if algorithm_backend is not None and (not isinstance(algorithm_backend, str) or not algorithm_backend):
            raise TypeError(f"{owner}.algorithm_backend must be None or a non-empty string, got {algorithm_backend!r}")
        try:
            check_modalities(modalities, f"{owner}.modalities")
        except ValueError as exc:
            raise TypeError(str(exc)) from exc

    @property
    @abstractmethod
    def default_start_inputs(self) -> Mapping[str, str]:
        """The ``inputs`` of the component's default start: the model and the settings that decide its content.

        A new scenario without an artifact item records them in its ``RootSource``.
        """

    @abstractmethod
    def default_start(self) -> DefaultStart:
        """The content of the component's part of a new scenario's root snapshot, when no artifact item starts it.

        The value holds a few small text files that the settings decide, and ``default_start_inputs`` as its
        ``inputs``. A backend whose artifacts are weights of a base model writes a base root
        (``reef.artifact.base_root``) or a reference to the base model's commit
        (``reef.artifact.sources.REFERENCE_FILE``), and no weight file. The backend's component starts a
        scenario's first job from a root that holds these files (``TrainingComponent.root_start``).
        """

    def model_start(self, model: str) -> DefaultStart:
        """The default start of a scenario that names ``model``: as ``default_start``, with ``model`` in place of
        the configured model in its files and its ``inputs``. ``check_root_start`` accepts a root of it.

        Raise ``ValueError`` when the backend trains only its configured model, as the default does.
        """
        raise ValueError("this training backend trains only the model of its configuration")

    def component_spec(self) -> ComponentSpec:
        """The scenario component that the backend's jobs train, as the facts alone declare it: its files, its
        kind and its import layout. The default declares none of these; the deployment's live objects add what
        only they know, such as the kind of the weights that the runtime serves
        (``reef.control.scenario.live_objects.scenario_components``)."""
        return ComponentSpec()

    @abstractmethod
    def parameters_schema(self, kind: SampleKind) -> dict[str, Any] | None:
        """The JSON Schema of the complete parameters of a job of ``kind`` samples, or None when the backend
        declares none.

        A job's parameters are the backend's defaults of that kind with the request's merged in. The scenario
        contract serves the schema, so a client can validate parameters against it. ``TrainingComponent.check_job``
        still checks each job.
        """

    def job_defaults(self, kind: SampleKind) -> Mapping[str, Any]:
        """The backend's own default parameters of a job of ``kind`` samples; an empty mapping for none.

        Each key is a parameter of this backend. Its value is the one that a job of ``kind`` trains with when
        the training request does not name the parameter. The result validates against
        ``parameters_schema(kind)``, and it is the same at every call, because a job's parameters are part of its
        identity. The default declares none: a backend that reads its own defaults when it runs a job needs no
        value here.

        The value is a function of the backend's settings, as ``parameters_schema`` is, so the facts state it.

        Purpose: the job loop merges the result under the parameters of each job that it submits
        (``reef.control.trainers.job_loop.JobLoop.submit``), so a job's parameters name every value that trains it. They stay out
        of the job's ID (``JobLoop.job_id``).
        """
        return {}

    @abstractmethod
    def check_root_start(self, root: ScenarioRoot) -> None:
        """Raise ``ValueError`` unless a trainer of the backend can start from the scenario root ``root``.

        It refuses exactly the roots that ``TrainingComponent.root_start`` refuses. It writes nothing: the
        component makes the start itself when the first job needs it.
        """

    @abstractmethod
    def check_import_start(self, artifact_dir: Path) -> None:
        """Raise ``ValueError`` unless a job of the backend can start from the published snapshot in ``artifact_dir``.

        It refuses exactly the directories that ``TrainingComponent.import_start`` refuses, and writes nothing.
        Control calls it when a trainer starts training from an artifact (``train-from``, a request's
        ``train_from``), so the refusal reaches the caller at once.
        """

    def check_artifact(self, files: ArtifactFiles) -> Mapping[str, JsonValue] | None:
        """Check ``files`` as a snapshot in the layout of the backend's snapshots, as far as the files and the
        settings decide; return what remains to check on the backend's service.

        Raise ``ValueError`` naming what does not hold. Return None when the check is complete. Otherwise return a
        JSON object that names what must resolve on the backend's service; the training service gives it to
        ``TrainingComponent.check_remote_artifact``, and the artifact is admitted only after that returns.

        An artifact import calls it (RFC #980) on the directory it copied or on the revision it keeps by reference
        (RFC #995). The default is complete without a service. It first accepts a base root of the backend's default
        start (``is_own_base_root``). Otherwise it reads ``artifact_format``: ``"full"`` needs ``config.json`` and
        weight files at the root; ``"adapter"`` needs a PEFT adapter in ``adapter/`` whose rank is at most
        ``adapter_rank`` and whose target modules are within ``adapter_target_modules``. It reads only file names
        and ``adapter/adapter_config.json``, so a revision is checked without downloading its weights. ``None``
        refuses every snapshot.
        """
        artifact_format = self.artifact_format
        if artifact_format is None:
            raise ValueError(f"the {self.name} training component takes no imported snapshots")
        if self.is_own_base_root(files):
            return None
        paths = set(files.paths())
        if artifact_format.layout == "full":
            if "config.json" not in paths or not any(
                "/" not in path and path.endswith((".safetensors", ".bin")) for path in paths
            ):
                raise ValueError("a full-weight artifact holds config.json and weight files at its root")
            return None
        if not paths & {f"{ADAPTER_DIR}/adapter_model.safetensors", f"{ADAPTER_DIR}/adapter_model.bin"}:
            raise ValueError(f"an adapter artifact holds a PEFT adapter in {ADAPTER_DIR}/")
        try:
            config = json.loads(files.read_bytes(f"{ADAPTER_DIR}/adapter_config.json"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{ADAPTER_DIR}/adapter_config.json is no readable JSON object: {exc}") from exc
        rank = config.get("r") if isinstance(config, dict) else None
        # ArtifactFormat's invariant: an adapter format has a rank.
        max_rank = cast(int, artifact_format.adapter_rank)
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 < rank <= max_rank:
            raise ValueError(f"the adapter's rank must be a positive int at most {max_rank}")
        targets = artifact_format.adapter_target_modules
        modules = config.get("target_modules")
        if targets != ("all",) and (not isinstance(modules, list) or not set(modules) <= set(targets)):
            raise ValueError(f"the adapter's target modules must be a list within {list(targets)}, got {modules!r}")
        return None

    def is_own_base_root(self, files: ArtifactFiles) -> bool:
        """Whether ``files`` are a base root (``reef.artifact.base_root``) of the backend's default start.

        False for files that are no base root. Raise ``ValueError`` for a base root that is not readable, that
        holds other files, or whose inputs differ from ``default_start_inputs``: it stands for another base model
        or another adapter configuration than this deployment's.
        """
        base = base_root_of(files)
        if base is None:
            return False
        base.check_inputs(self.default_start_inputs)
        return True


class TrainingComponent(ABC):
    """A training backend that runs whole jobs with its framework's own training loop.

    Values: ``facts`` are the ``TrainingBackendFacts`` of the component's settings, set when the component is made.
    The constructor refuses a value that is no ``TrainingBackendFacts`` or that fails ``check_data``. The backend's
    name, the format of its snapshots, whether it shares scenarios or runs jobs of one scenario at the same time, the
    files of a start that ``root_start`` and ``snapshot_start`` read (``start_files``), a job's parameters schema
    and its default parameters are members of the facts alone: a caller reads ``component.facts``.

    A component never learns which scenario a job is for: a job carries
    everything it trains (its start, data directory and parameters). ``submit`` records
    a job durably and returns; the job then runs in the background.
    ``status`` reports a submitted job, also after the component restarts: a
    restarted component resumes each unfinished job or reports it failed.
    """

    facts: TrainingBackendFacts

    def __init__(self, facts: TrainingBackendFacts) -> None:
        if not isinstance(facts, TrainingBackendFacts):
            raise TypeError(f"facts must be TrainingBackendFacts, got {type(facts).__name__}")
        facts.check_data()
        self.facts = facts

    @property
    def run_scope(self) -> str | None:
        """Identify the runs reached by cancel. Different scopes must have disjoint runs for each job ID.

        The default is None when the component cannot prove that two workers reach independent runs.
        """
        return None

    def root_start(self, root: ScenarioRoot) -> str:
        """The start of the first job of a trainer whose scenario has the root snapshot ``root``.

        The default is ``import_start`` of the root's files. A component that imports no snapshot
        overrides it, and raises ``ValueError`` for a root that it cannot start
        from. A root of a new scenario holds the default start of the backend's facts
        (``TrainingBackendFacts.default_start``): for a backend of weights, a base root or a reference to the base
        model, from which the component starts the job at the base model.
        """
        return self.import_start(root.local_directory())

    def snapshot_start(self, artifact: Artifact) -> str:
        """The start of a job that trains from ``artifact``, the trainer's component of a published snapshot,
        materialized: with every file, or with at least those of ``facts.start_files``. The default is
        ``import_start`` of its directory. Raise ``ValueError`` when the component cannot start from it, or when the
        artifact has no local files."""
        if artifact.local_path is None:
            raise ValueError(f"artifact {artifact.ref.revision!r} has no local files to train from")
        return self.import_start(artifact.local_path)

    def check_job(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` for a job this component cannot train. The default accepts every job.

        The training service calls it for control before control adds the job to the jobs queue
        (``reef.train.service.worker.TrainingCheckWorker``), so a refused job never waits in the queue and consumes no
        sample. ``submit`` checks the job again. A component that cannot roll out tasks refuses a job of
        ``TaskSample`` values here.
        """
        return

    def check_draft(self, draft: JobDraft) -> frozenset[str]:
        """What the job of ``draft`` can train on, a subset of ``facts.modalities`` with ``text``. Raise
        ``ValueError`` for a draft whose job ``check_job`` would refuse whatever its samples hold.

        Reef calls it before it writes the data of a training request, which can take half an hour, and stops the write
        at the first sample with another modality. ``check_job`` still checks the whole job, so a draft needs no
        complete check. The default accepts every draft with ``facts.modalities``. A component whose jobs name a
        training image checks the image and its parameters here, and returns the modalities of the image. In control,
        ``JobQueueComponent`` raises ``JobCheckPendingError`` until the training service answered.
        """
        return self.facts.modalities

    def check_modalities(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` for a job whose data has a modality that the backend does not train on. Reef calls it
        before ``check_job``."""
        refused = sorted(job.data.modalities - self.facts.modalities)
        if refused:
            raise ValueError(
                f"the job's trajectories hold {refused}, and the {self.facts.name} backend trains on "
                f"{sorted(self.facts.modalities)}"
            )

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` unless the component can train jobs whose data are ``TaskSample`` values, with ``parameters``.

        No service calls it: a component that trains task jobs calls it in its own ``check_job``, so the backends
        state the conditions of a task job in one place. ``parameters`` are the parameters of the job. The default
        refuses: the component trains trajectories only.
        """
        raise ValueError(f"the {self.facts.name} training component trains no task jobs")

    def check_remote_artifact(self, names: Mapping[str, JsonValue]) -> None:
        """Raise ``ValueError`` unless everything that ``names`` names resolves on the component's service.

        ``names`` is what the backend's ``TrainingBackendFacts.check_artifact`` returned for the files of an
        import. The training service calls it; the import is refused with the error's message. A backend whose
        facts return None for every artifact is never asked, so the default raises ``InternalError``.
        """
        raise InternalError(f"the {self.facts.name} training component checks no artifact on a service")

    def changed_parts(self, start: str, checkpoint: SavedCheckpoint) -> frozenset[str]:
        """The parts of the scenario component that ``checkpoint`` changed from ``start``, which the
        training service records with the checkpoint for the job listing. The default is none."""
        return frozenset()

    @contextmanager
    def upload_checkpoint_dir(self, checkpoint: SavedCheckpoint) -> Iterator[Path]:
        """Yield the directory to validate and upload for ``checkpoint``.

        Raises ``InternalError`` when ``checkpoint.artifact_path`` is ``None``. Subclasses may override this to stage
        upload-local metadata without mutating the shared checkpoint directory on disk.
        """
        if checkpoint.artifact_path is None:
            raise InternalError(f"the {self.facts.name} training component reported a checkpoint with no directory")
        yield Path(checkpoint.artifact_path)

    @abstractmethod
    def import_start(self, artifact_dir: Path) -> str:
        """Take the published snapshot in ``artifact_dir`` as the start of later jobs; return that start.

        Reef calls this when a trainer starts training from an artifact
        (``train-from``). The component copies what it trains
        from into its own durable directory, since ``artifact_dir`` can be
        discarded later. Raise ``ValueError``, and change nothing, when the
        component cannot start from these weights.
        """

    @abstractmethod
    def submit(self, job: TrainingJob) -> None:
        """Record ``job`` durably and run it in the background; a second submit of its ID does nothing.

        Raise ``ValueError`` for a job the component refuses (for example a
        start it cannot continue from, or parameters it does not accept), and
        ``RuntimeError`` after ``close``; nothing is recorded then. A component that asks another process to check
        the job raises ``JobCheckPendingError`` while the answer is not there; nothing is recorded then either, and
        the trainer submits the same job again later. The trainer also does so after any error but ``ValueError``,
        since it cannot know whether the component recorded the job: it first asks ``accepted_job``.
        """

    def accepted_job(self, job_id: str) -> JobPayload | None:
        """The job that this component accepted under ``job_id``, in any state, or None when it accepted none.

        The trainer calls it before ``submit`` and records an accepted job with the start that this value names, which
        can differ from the start that the trainer has now. In a Reef service the trainer calls control's queue
        (``JobQueueComponent``), which implements this. A component that the training service runs gets each job from
        that queue and need not implement it: the default is None.
        """
        return None

    @abstractmethod
    def status(self, job_id: str) -> JobStatus:
        """Report the job; raise ``KeyError`` for a job this component never saw."""

    @abstractmethod
    def cancel(self, job_id: str) -> None:
        """Stop the job, which then reports ``failed``; nothing for an unknown or ended job."""

    def job_resources(self, job_id: str) -> object | None:
        """The resources now retained for a continuation of ``job_id``, or None when there are none, the default.

        The value identifies one allocation for one attempt. Resources that the component retains later for the same
        job ID are another value, and so are the same resources after a repeated ``submit`` of the job. The worker
        calls this after ``cancel`` when a checkpoint is rejected or no attempt continues a failed or lost one, even if
        the job already finished. The worker holds the job's queue row, so the call must not wait for a release.
        """
        return None

    def release_job_resources(self, resources: object) -> None:
        """Release ``resources``, a value that ``job_resources`` returned. The default does nothing.

        The worker calls this after it left the queue row. Do nothing if the component no longer retains exactly these
        resources, for example because another job took them over. Preserve the job's status and files. Repeated calls
        must be safe.
        """
        return

    def checkpoint_software(self, job_id: str, step: int) -> Mapping[str, JsonValue] | None:
        """The ``training_software`` of the process that saved the checkpoint ``step`` of the job, or None when it is not
        known, as here."""
        return None

    def job_progress(self, job_id: str) -> Mapping[str, JsonValue] | None:
        """Where the running job ``job_id`` stands now: a JSON object whose keys the component defines, or None
        for a job that does not run or a component that reports none, the default.

        The training worker copies the value into the job's queue item whenever it changes, and control reads it
        there (``JobQueueComponent.job_progress``). No other process reads a file of the component for it.
        """
        return None

    def job_records(self, job_id: str) -> Path | None:
        """A local directory of the files that record how the ended job ``job_id`` ran, or None for a job that
        kept none, the default.

        The training worker stores the directory in the artifact store of the job's scenario when the job ends
        (``reef.core.work.training.job_records_content``), where control reads it for its pages.
        """
        return None

    def archive_scenario(self, scenario: str) -> None:
        """Move aside what the component keeps for ``scenario`` alone, after the scenario was deleted, so that a
        new scenario of that name starts with none of it. The default keeps nothing for one scenario.

        Only the process that runs the component's jobs moves its directories: control asks through the
        ``training_checks`` queue (``JobQueueComponent.archive_scenario``).
        """
        return

    def start_jobs(self) -> None:
        """Start running jobs in this process: take the component's job state and resume the jobs that have not ended.

        Only the process that runs the jobs calls it: the training service's ``TrainingJobWorker``, which a
        one-process deployment runs too. No other process builds the component. A component whose jobs run
        elsewhere does nothing, the default.
        """
        return

    def close(self) -> None:
        """Release the component's resources; safe to call repeatedly."""
        return


class RecoverableTrainingComponent(TrainingComponent):
    """A component that can stop external work even after a worker restart.

    Values: a stable, nonempty, non-secret ``run_scope`` identifies a shared backend namespace.
    All workers of this backend and scope must implement this protocol. A replacement can reach
    any of its attempts without the original worker's memory or files.

    Purpose: the jobs worker records the attempt before dispatch and delivers stops independently
    of the job's final state and retention. The backend must handle concurrent and repeated calls.
    """

    @abstractmethod
    def submit_attempt(self, job: TrainingJob, attempt: TrainingAttempt) -> None:
        """Start or adopt the job for this attempt. Continue to report status by job ID.

        Atomically reject a stopped or superseded attempt, including a delayed submission after stop.
        When adopting a run, transfer ownership so an earlier attempt's stop cannot stop its successor.
        """

    @abstractmethod
    def stop_attempt(self, attempt: TrainingAttempt) -> bool:
        """Fence this attempt against future submission, stop its work and release its resources.

        Return True only when it cannot start or continue. Unknown state, refusal or an exception
        leaves the stop pending. A lost acknowledgement can repeat the call after success.
        """


class JobParameterResolver(ABC):
    """An optional interface of a ``TrainingComponent`` whose parameters can name something that changes later, such as
    a preset. A component without it trains each job with the parameters that control submitted.

    Purpose: ``TrainingCheckWorker`` resolves the parameters of a job in the same check that accepts the job
    (``reef.train.service.job_queue.job_to_check``), and control queues the job with them. Every attempt, on any
    worker, then reads the same values.
    """

    @abstractmethod
    def resolved_parameters(self, job: TrainingJob) -> Mapping[str, JsonValue]:
        """All parameters of ``job``, with each name replaced by the exact value that it has now.

        ``job.start`` can still name a snapshot (``SnapshotStart``). The result is a JSON object that
        ``facts.parameters_schema`` admits, and a value that is exact already stays as it is. Users read it in the job
        listing, so it holds no credential. Raise ``ValueError`` to refuse the job, for example for an unknown name.

        ``TrainingComponent.check_job`` then checks the job with the result. A worker that gets the job later and
        cannot run these values refuses it in ``submit``, and puts no other value in their place.
        """


@dataclass(frozen=True)
class TrainingArtifactLayout(ArtifactLayout):
    """The layout of the snapshots of a training backend: an import of the component it trains must meet it.

    Values: ``backend`` is the deployment's training backend: the component that answers what its facts leave to
    the backend's service, or the backend's ``TrainingBackendFacts`` alone in a process that has no such component.
    ``facts`` are the component's ``facts``, or the facts that ``backend`` is.

    ``check(files)`` runs ``facts.check_artifact(files)``. When that returns names, it gives them to the
    component's ``check_remote_artifact``; without a component it raises ``InternalError``, which is no
    ``ValueError``, so no caller reads it as a refusal of the files. ``resolves_references`` is true exactly when
    ``facts.artifact_format`` is not None: the snapshots then hold weight files, which the serving runtimes read
    through ``ArtifactWeightFiles``.

    Purpose: ``reef.control.scenario.live_objects.scenario_components`` binds it on the weight component of a
    deployment that trains weights. In control the component is the jobs queue's view, which asks the training service. The inference
    service binds the facts alone: it loads artifacts that control admitted and stores no import.
    """

    backend: TrainingComponent | TrainingBackendFacts

    def __post_init__(self) -> None:
        if isinstance(self.backend, TrainingBackendFacts):
            self.backend.check_data()
        elif not isinstance(self.backend, TrainingComponent):
            raise TypeError(
                f"backend must be a TrainingComponent or TrainingBackendFacts, got {type(self.backend).__name__}"
            )

    @property
    def facts(self) -> TrainingBackendFacts:
        """The facts of the training backend."""
        return self.backend.facts if isinstance(self.backend, TrainingComponent) else self.backend

    def check(self, files: ArtifactFiles) -> None:
        names = self.facts.check_artifact(files)
        if names is None:
            return
        if not isinstance(self.backend, TrainingComponent):
            raise InternalError(
                f"this process has no way to the {self.facts.name} training service, so it checks no imported "
                "artifact; the control service checks an import"
            )
        self.backend.check_remote_artifact(names)

    @property
    def resolves_references(self) -> bool:
        return self.facts.artifact_format is not None


class TrainingComponentFactory(ConfiguredFactory):
    """Build the training component that a training deployment's component config describes.

    ``kind`` is the dotted reference ``package.module:factory`` that the
    config's ``type`` holds (``TrainingDeployment.component_type``). ``named`` selects the factory: the reference
    names a subclass, made with no arguments, or an instance.
    ``__call__`` receives ``(config, model_path, environ)`` and returns a
    :class:`TrainingComponent`; ``build_training_component`` calls it. ``facts`` receives the same arguments and
    returns the backend's :class:`TrainingBackendFacts` without building a component; ``training_backend_facts``
    calls it.

    Every factory defines both. The facts are the one source of a new scenario's default start
    (``TrainingBackendFacts.default_start``) and of the check of an item root (``check_root_start``): Reef asks no
    component for a start's files, and a ``TrainingComponent`` has no ``default_start``. The component only starts
    jobs from a root that holds those files (``TrainingComponent.root_start``).
    """

    @abstractmethod
    def __call__(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingComponent:
        """Build the training component that ``config`` describes."""

    @abstractmethod
    def facts(self, config: Mapping[str, Any], model_path: str, environ: Mapping[str, str]) -> TrainingBackendFacts:
        """The facts of the component that ``__call__`` builds from the same arguments, without building it.

        It starts nothing and imports no training framework. Every process but the training service reads them
        in place of a component, and control writes a new scenario's root from them.
        """

    SETTING = "training component type"


def training_backend_facts(
    config: Mapping[str, Any], *, model_path: str, environ: Mapping[str, str] | None = None
) -> TrainingBackendFacts:
    """The facts of the training component of ``config``, without the component.

    ``config`` is a component config as ``build_training_component`` takes it: its ``type`` names the factory, whose
    ``facts`` gets the parsed config. ``TypeError`` when the factory returns anything but a ``TrainingBackendFacts``.
    """
    reference = config.get("type")
    if not isinstance(reference, str) or not reference:
        raise RuntimeConfigError("a training component config needs its factory's dotted reference as type")
    factory = TrainingComponentFactory.named(reference)
    values = os.environ if environ is None else environ
    facts = factory.facts(factory.parse_config(config, values), model_path, values)
    if not isinstance(facts, TrainingBackendFacts):
        raise TypeError(f"training component type {reference!r} must state TrainingBackendFacts")
    facts.check_data()
    return facts


def build_training_component(
    config: Mapping[str, Any], *, model_path: str, environ: Mapping[str, str] | None = None
) -> TrainingComponent:
    """The training component of ``config``, whose ``type`` names its factory (``TrainingComponentFactory.named``).

    ``TypeError`` when the factory builds anything but a ``TrainingComponent``.
    """
    reference = config.get("type")
    if not isinstance(reference, str) or not reference:
        raise RuntimeConfigError("a training component config needs its factory's dotted reference as type")
    factory = TrainingComponentFactory.named(reference)
    values = os.environ if environ is None else environ
    component = factory(factory.parse_config(config, values), model_path, values)
    if not isinstance(component, TrainingComponent):
        raise TypeError(f"training component type {reference!r} must build a TrainingComponent")
    return component
