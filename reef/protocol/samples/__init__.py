"""Trajectory and task samples. Generator requests and rollout results live in ``generator``."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Literal, get_args

SampleKind = Literal["trajectory", "task"]

#: The lowercase hex SHA-256 that the task file store uses to identify a directory.
FILES_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TrajectorySample:
    """An ATIF document and its grouping within one job's data and record references.

    Values: ``trajectory`` is a mapping with an ``ATIF-v`` ``schema_version``,
    an ``agent`` object and a non-empty ``steps`` list. ``group_id`` is None or
    a string. ``source_agent_record_ids`` is a tuple of the non-empty IDs of
    the agent records the trajectory came from. Purpose: the samples
    stage makes the value, and the training component reads it.

    The document is the single source of trajectory data. Reef-specific feedback, captured provider records and
    the training fields live in ``extra.reef``. A sample that a samples class makes carries no tokens: the
    training component renders it (``reef.core.trajectory.rendering``) and writes the tokens into ``training``. A task
    rollout of a training component carries the exact tokens that its engine sampled. Full ATIF validation and
    algorithm-required fields belong to the consumer. A ``group_id`` names the comparison group of the trajectory
    within the job's data (``trajectory_groups``); None means an independent trajectory.
    """

    trajectory: Mapping[str, Any]
    group_id: str | None = None
    source_agent_record_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Mapping):
            raise TypeError("trajectory must be an ATIF document")
        version = self.trajectory.get("schema_version")
        if not isinstance(version, str) or not version.startswith("ATIF-v"):
            raise ValueError("trajectory must have an ATIF schema_version")
        if not isinstance(self.trajectory.get("agent"), Mapping):
            raise ValueError("ATIF trajectories must contain an agent object")
        steps = self.trajectory.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("ATIF trajectories must contain a non-empty steps list")
        if self.group_id is not None and not isinstance(self.group_id, str):
            raise TypeError("trajectory group_id must be a string or None")
        check_record_ids(self.source_agent_record_ids)

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Reef's JSON metadata within the ATIF extension object.

        Among its fields: ``reward`` and ``feedback``, the supplied or computed training signal;
        ``source_agent_record_id``, the primary source record; ``records``, the summary of each captured call
        (``reef.core.trajectory.atif.call_summary``); ``teacher`` and ``teacher_candidates``, the teacher requests of a
        distillation stage (``reef.core.trajectory.rendering``); ``max_tokens``, the longest sample, in tokens, that a
        stage lets train; and ``training``.
        """
        extra = self.trajectory.get("extra") or {}
        if not isinstance(extra, Mapping):
            raise ValueError("ATIF extra must be an object")
        metadata = extra.get("reef", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("ATIF extra.reef must be an object")
        return metadata

    @property
    def policy_sampled(self) -> bool:
        """Whether a model sampled the turns that train: False when ``extra.reef.policy_sampled`` is false, as for a
        fixed target such as a demonstration, else True. A sample that a model did not sample never goes stale
        (``reef.samples.staleness.sampling_artifacts``)."""
        return self.metadata.get("policy_sampled", True) is not False

    @property
    def training(self) -> Mapping[str, Any]:
        """The training fields: the tokens and the loss mask once the sample is rendered or rolled out, and the
        fields that a recipe adds. A task rollout of a training component also carries ``rollout_log_probs`` and
        ``artifact_id``, and the sampler's ``topk_indices`` and ``topk_log_probs`` when the component records them.
        Arrays are JSON lists."""
        training = self.metadata.get("training", {})
        if not isinstance(training, Mapping):
            raise ValueError("ATIF extra.reef.training must be an object")
        return training

    @property
    def artifact_id(self) -> str | None:
        """The artifact that produced the trajectory: ``training.artifact_id``, which a rollout of a training component
        names, else the ``artifact_id`` of the last call that the trajectory recorded (``extra.reef.records``), or
        None when it names none, as an upload does. The staleness check of control's trainers reads it
        (``reef.samples.staleness.sampling_artifacts``)."""
        named = self.training.get("artifact_id")
        if isinstance(named, str) and named:
            return named
        records = self.metadata.get("records")
        last = records[-1] if isinstance(records, list) and records else None
        if not isinstance(last, Mapping):
            return None
        payload = last.get("payload")
        # A trajectory stored before records carried ``artifact_id`` names the artifact in the payload only.
        recorded = last.get("artifact_id") or (payload.get("artifact_id") if isinstance(payload, Mapping) else None)
        return recorded if isinstance(recorded, str) and recorded else None

    def with_metadata(self, **fields: Any) -> TrajectorySample:
        """Return a new document with updated Reef metadata, preserving other extensions."""
        metadata = {**self.metadata, **fields}
        extra = {**(self.trajectory.get("extra") or {}), "reef": metadata}
        return replace(self, trajectory={**self.trajectory, "extra": extra})

    def with_training(self, **fields: Any) -> TrajectorySample:
        """Return a new document with updated captured training fields."""
        return self.with_metadata(training={**self.training, **fields})


@dataclass(frozen=True)
class TaskFiles:
    """The name of one task directory in the task file store.

    Values: ``partition`` is the non-empty name of the store's partition that keeps the directory, and ``digest`` the
    non-empty digest of its files. Purpose: the code that takes a task's directory from the store makes the value
    (``reef.storage.scenario.samples``, ``reef.samples.generated_tasks``). A job data directory names a task by it, and a
    reader gives it back to the store for the directory (``reef.storage.data.job_data``).
    """

    partition: str
    digest: str

    def __post_init__(self) -> None:
        for name, value in (("partition", self.partition), ("digest", self.digest)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"TaskFiles.{name} must be a non-empty string")


@dataclass(frozen=True)
class TaskSample:
    """A Harbor task directory containing its instruction, environment and verifier.

    Values: ``task_path`` is a ``Path``, ``source_agent_record_ids`` a tuple of
    the non-empty IDs of the agent records the task came from, and
    ``metadata`` a mapping. ``files`` names the directory in the task file store, or is None for a directory that
    the store does not keep; ``task_path`` is then the only place of the files, and the sample cannot go into a job
    data directory. Purpose: the samples class makes the value,
    and a training component that runs task jobs reads it.

    The path is resolved in the consuming algorithm's execution environment;
    constructing a value neither reads files nor launches a rollout. Algorithms
    that support tasks own task validation, rollout, and conversion to trajectories.
    """

    task_path: Path
    source_agent_record_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    files: TaskFiles | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_path, Path):
            raise TypeError("task_path must be a pathlib.Path to a Harbor task directory")
        check_record_ids(self.source_agent_record_ids)
        if not isinstance(self.metadata, Mapping):
            raise TypeError("task metadata must be a mapping")
        if self.files is not None and not isinstance(self.files, TaskFiles):
            raise TypeError("task files must be a TaskFiles or None")


#: One sample of job data: a trajectory that trains as it is, or a Harbor task that the training component rolls
#: out. The samples class makes samples, ``job_samples`` and ``buffer_size`` count them, and
#: ``JobData.samples`` holds them.
Sample = TrajectorySample | TaskSample
SAMPLE_KINDS: tuple[SampleKind, ...] = get_args(SampleKind)


class SampleStatus(Enum):
    """What the stage made of a record set. The status settles all records of the set together."""

    #: The set has one or more samples. Its records wait in one record set unit until the pipeline stores them.
    READY = "ready"
    #: The set has no sample and cannot train. The stage ends its records.
    SKIPPED = "skipped"


@dataclass(frozen=True)
class SampleResult:
    """The samples made from one record set, and what the stage does with the set.

    Values: a ``READY`` result holds one or more samples. A ``SKIPPED`` result holds no sample. The constructor
    checks both.
    Purpose: ``Samples.make_samples`` returns it, and ``SampleStage.form`` reads it.
    """

    status: SampleStatus
    samples: tuple[Sample, ...] = ()

    def __post_init__(self) -> None:
        if (self.status is SampleStatus.READY) != bool(self.samples):
            raise ValueError("a READY result holds one or more samples, and a SKIPPED result holds no sample")

    @classmethod
    def ready(cls, samples: tuple[Sample, ...]) -> SampleResult:
        """The set trains as ``samples``."""
        return cls(SampleStatus.READY, samples)

    @classmethod
    def skipped(cls) -> SampleResult:
        """The set cannot train. The stage ends its records."""
        return cls(SampleStatus.SKIPPED)


def check_record_ids(record_ids: tuple[str, ...]) -> None:
    """Raise ``TypeError`` unless ``record_ids`` is a tuple of non-empty strings."""
    if not isinstance(record_ids, tuple) or not all(isinstance(value, str) and value for value in record_ids):
        raise TypeError("source_agent_record_ids must be a tuple of non-empty strings")


def sample_to_dict(sample: Sample) -> dict[str, Any]:
    """One sample as the JSON values that ``JobData.to_dict`` holds for it under ``samples``.

    The result holds the sample's own values, and the trajectory of a ``TrajectorySample`` by reference, so it
    copies no step. A caller that writes one sample at a time reads it with this and holds no other sample
    (``reef.storage.data.job_data``).
    """
    if isinstance(sample, TrajectorySample):
        return {
            "kind": "trajectory",
            "trajectory": dict(sample.trajectory),
            "group_id": sample.group_id,
            "source_agent_record_ids": list(sample.source_agent_record_ids),
        }
    return {
        "kind": "task",
        "task_path": str(sample.task_path),
        "source_agent_record_ids": list(sample.source_agent_record_ids),
        "metadata": dict(sample.metadata),
        "files": None if sample.files is None else dataclasses.asdict(sample.files),
    }


def sample_from_dict(value: Mapping[str, Any]) -> Sample:
    """The sample that ``sample_to_dict`` wrote as ``value``.

    Raise ``ValueError`` for an unknown sample kind, and ``KeyError`` or ``TypeError`` for a missing or malformed key.
    """
    if value["kind"] == "trajectory":
        return TrajectorySample(value["trajectory"], value["group_id"], tuple(value["source_agent_record_ids"]))
    if value["kind"] == "task":
        return TaskSample(
            Path(value["task_path"]),
            tuple(value["source_agent_record_ids"]),
            value["metadata"],
            None if value["files"] is None else TaskFiles(**value["files"]),
        )
    raise ValueError(f"unknown job data sample kind {value['kind']!r}")


__all__ = ["Sample", "SampleKind", "SampleResult", "SampleStatus", "TaskFiles", "TaskSample", "TrajectorySample"]
