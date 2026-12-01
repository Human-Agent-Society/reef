"""The data of one training job, the trajectories and tasks that Reef gives a training component, and its outcome.

Reef submits one training job for each ``JobData`` value. The training
framework cuts the value's items into its own optimizer batches. When the job
ends, its ``JobOutcome`` is what the training pipeline learns about it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from reef.core.training_capture import SamplingDistribution
from reef.core.training_request import TrainingRequest

#: The lowercase hex SHA-256 that the task file store uses to identify a directory.
FILES_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TrajectorySample:
    """An ATIF document and its grouping within one job's data and record references.

    Values: ``trajectory`` is a mapping with an ``ATIF-v`` ``schema_version``,
    an ``agent`` object and a non-empty ``steps`` list. ``group_id`` is None or
    a string. ``source_agent_record_ids`` is a tuple of the non-empty IDs of
    the agent records the trajectory came from. Purpose: the record-to-sample
    stage makes the value, and the training component reads it.

    The document is the single source of trajectory data. Reef-specific feedback, captured provider records and
    the training fields live in ``extra.reef``. A sample that a record-to-sample stage makes carries no tokens: the
    training component renders it (``reef.core.chat_rendering``) and writes the tokens into ``training``. The one
    exception is a served call that kept its exact sample (``x-reef-record-training``): its record holds the
    sampled tokens, and a recipe that trains it later makes a ``DelayedSample`` with them. A task rollout of a
    training component carries the exact tokens that its engine sampled. Full ATIF validation and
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
        (``reef.core.trajectories.call_summary``); ``teacher`` and ``teacher_candidates``, the teacher requests of a
        distillation stage (``reef.core.chat_rendering``); ``max_tokens``, the longest sample, in tokens, that a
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
        None when it names none, as an upload does. The staleness check of the samples service reads it
        (``reef.samples.staleness.lags_behind``)."""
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
    (``reef.storage.scenario.samples``, ``reef.recipe.generated_tasks``). A job data directory names a task by it, and a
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
    data directory. Purpose: the record-to-sample stage makes the value,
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


@dataclass(frozen=True)
class DelayedSample:
    """A trajectory made by an earlier job's policy that trains in a later task job, with its advantage.

    Values: ``trajectory`` is a ``TrajectorySample`` whose ``training`` holds the exact sample: ``tokens``, a
    non-empty list of ints; ``loss_mask``, a list of 0 and 1 over the last ``len(loss_mask)`` tokens, shorter than
    ``tokens``, with at least one 1; ``rollout_log_probs``, one finite float per ``loss_mask`` entry, the log-probs
    under which the engine sampled the response; ``distribution``, the ``SamplingDistribution`` that the engine
    sampled from, as ``to_dict`` writes it; and an ``artifact_id`` (the trajectory's). ``advantage`` is a finite
    float, the advantage that the job trains the sample with, set by the recipe that made it.
    Purpose: a recipe makes the value for ``JobData.delayed``, such as SPADE's Designer replies of the previous
    generation, and a training component that carries samples trains it beside the job's task rollouts.
    """

    trajectory: TrajectorySample
    advantage: float

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, TrajectorySample):
            raise TypeError("DelayedSample.trajectory must be a TrajectorySample")
        if isinstance(self.advantage, bool) or not isinstance(self.advantage, (int, float)):
            raise TypeError("DelayedSample.advantage must be a number")
        if not math.isfinite(self.advantage):
            raise ValueError("DelayedSample.advantage must be finite")
        object.__setattr__(self, "advantage", float(self.advantage))
        training = self.trajectory.training
        tokens = training.get("tokens")
        mask = training.get("loss_mask")
        log_probs = training.get("rollout_log_probs")
        if not isinstance(tokens, list) or not tokens or not all(isinstance(token, int) for token in tokens):
            raise ValueError("a delayed sample needs its sampled tokens")
        if not isinstance(mask, list) or not 0 < len(mask) < len(tokens) or any(value not in (0, 1) for value in mask):
            raise ValueError("a delayed sample needs a loss mask of 0 and 1 over its response")
        if 1 not in mask:
            raise ValueError("a delayed sample needs at least one trained token")
        if (
            not isinstance(log_probs, list)
            or len(log_probs) != len(mask)
            or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in log_probs
            )
        ):
            raise ValueError("a delayed sample needs one finite sampled log-prob per response token")
        if self.trajectory.artifact_id is None:
            raise ValueError("a delayed sample must name the artifact that sampled it")
        try:
            SamplingDistribution.from_dict(training.get("distribution"))
        except ValueError as exc:
            raise ValueError(f"a delayed sample needs its sampling distribution: {exc}") from exc

    @property
    def distribution(self) -> SamplingDistribution:
        """The distribution that the engine sampled the trajectory from, ``training.distribution``."""
        return SamplingDistribution.from_dict(self.trajectory.training.get("distribution"))

    def to_dict(self) -> dict[str, Any]:
        """The value as JSON values, an entry of ``JobData.to_dict``; ``from_dict`` reads it back to an equal value."""
        return {"trajectory": sample_to_dict(self.trajectory), "advantage": self.advantage}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DelayedSample:
        """Read the value that ``to_dict`` wrote; ``KeyError``, ``TypeError`` or ``ValueError`` for another value."""
        return cls(trajectory_of(value["trajectory"]), value["advantage"])


@dataclass(frozen=True)
class DelayedSampleLimit:
    """The delayed samples that one task job of a training component trains: how many, and from which distribution.

    Values: ``count`` is a positive int, the most delayed samples that one job's data may hold. ``distribution`` is
    the ``SamplingDistribution`` that every delayed sample must come from: the one that the component trains under,
    so that the sample's recorded log-probs are those of its own sampler. The constructor refuses other values.
    Purpose: ``TrainingComponent.delayed_sample_limit`` gives it for the parameters of a task job, and the facts of
    the training backend state the same limit to control (``TrainingBackendFacts.delayed_sample_limit``).
    ``check_recipe_objects`` (``reef.control.scenario.live_objects``) refuses a deployment whose task jobs carry
    delayed samples without it; the scenario factory gives it to the stages through
    ``TrainerSpec.delayed_sample_limit`` and ``PipelineContext.delayed_sample_limit``, and they build only the samples
    that it keeps (``trainable``). The component's ``check_job`` refuses a job outside it (``check``).
    """

    count: int
    distribution: SamplingDistribution

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise ValueError(f"a delayed sample limit needs a positive count, got {self.count!r}")
        if not isinstance(self.distribution, SamplingDistribution):
            raise TypeError("DelayedSampleLimit.distribution must be a SamplingDistribution")

    def trainable(self, samples: Sequence[DelayedSample]) -> tuple[DelayedSample, ...]:
        """The first ``count`` of ``samples`` that come from ``distribution``, in order."""
        return tuple(sample for sample in samples if sample.distribution == self.distribution)[: self.count]

    def check(self, samples: Sequence[DelayedSample]) -> None:
        """Raise ``ValueError`` unless ``samples`` are at most ``count`` samples, each from ``distribution``."""
        if len(samples) > self.count:
            raise ValueError(f"a task job trains at most {self.count} delayed samples, not {len(samples)}")
        for sample in samples:
            if sample.distribution != self.distribution:
                raise ValueError(
                    f"a delayed sample of {sample.distribution} cannot train under {self.distribution}: its "
                    "recorded log-probs are not those of the job's sampler"
                )


#: One sample of job data: a trajectory that trains as it is, or a Harbor task that the training component rolls
#: out. The record-to-sample stage makes samples, ``job_samples`` and ``buffer_size`` count them, and
#: ``JobData.samples`` holds them.
Sample = TrajectorySample | TaskSample
SampleKind = Literal["trajectory", "task"]
SAMPLE_KINDS: tuple[SampleKind, ...] = ("trajectory", "task")


def check_record_ids(record_ids: tuple[str, ...]) -> None:
    """Raise ``TypeError`` unless ``record_ids`` is a tuple of non-empty strings."""
    if not isinstance(record_ids, tuple) or not all(isinstance(value, str) and value for value in record_ids):
        raise TypeError("source_agent_record_ids must be a tuple of non-empty strings")


@dataclass(frozen=True)
class WrittenSamples:
    """The samples of one job that its ``JobData`` does not hold, because they are already in its data directory.

    Values: ``kind`` is the one kind of every sample, or None when the job has no sample. ``count`` is their
    number, a non-negative int, and it is 0 exactly when ``kind`` is None.

    Purpose: the training pipeline sets ``JobData.written_samples`` when it writes a job's samples in batches, so
    that it holds one batch and not the job (``reef.train.pipeline``). ``Jobs.job_parameters`` reads the kind
    from it, since it cannot read the samples.
    """

    kind: SampleKind | None
    count: int

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in SAMPLE_KINDS:
            raise ValueError(f"WrittenSamples.kind must be one of {SAMPLE_KINDS} or None")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("WrittenSamples.count must be a non-negative int")
        if (self.count == 0) != (self.kind is None):
            raise ValueError("WrittenSamples.count is 0 exactly when its kind is None")

    def to_dict(self) -> dict[str, Any]:
        """``{kind, count}``: the value as JSON values, which ``JobData.to_dict`` holds under ``written_samples``."""
        return {"kind": self.kind, "count": self.count}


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


@dataclass(frozen=True)
class JobData:
    """The data of one training job: an ID, the samples in order, and the training request, if any.

    Values: ``data_id`` is the ID that the training pipeline assigns,
    ``<scenario>:data:<number>`` for automatic data and
    ``<scenario>:request:<request id>`` for a request's data.
    ``samples`` is a tuple of ``TrajectorySample`` and ``TaskSample`` values in
    the order of the sample-to-job stage; it can be empty, for a harness step
    that runs a request with no held samples. ``request`` is the training request that
    the data carries, or None. ``delayed`` is a tuple of ``DelayedSample`` values
    that train beside the job's task rollouts; it is empty unless ``samples`` is
    a non-empty tuple of tasks only, so data that names written samples has none.
    The constructor refuses other sample types.
    ``written_samples`` is None for data that holds its samples. Otherwise the samples are in the job's data
    directory already, ``samples`` is empty, and it describes them (``WrittenSamples``): only the training
    pipeline writes a job's samples in batches, and only for a stage that builds job data in batches.
    Purpose: ``Jobs.make_job_data`` makes it, and the training component
    (``TrainingJob.data``) or the harness backend reads it. The consuming
    algorithm decides which sample kinds it supports, and whether it trains
    delayed samples, and refuses the others explicitly.

    One job's data holds samples of one kind: ``Jobs.job_parameters`` and the job data directory refuse data
    with both trajectories and tasks. The component reads the samples from that directory
    (``reef.storage.data.job_data``), so they must hold only JSON values (``to_dict``). The directory keeps
    ``delayed`` in its ``delayed.jsonl`` file.
    """

    data_id: str
    samples: tuple[Sample, ...] = ()
    request: TrainingRequest | None = field(default=None, kw_only=True)
    delayed: tuple[DelayedSample, ...] = field(default=(), kw_only=True)
    written_samples: WrittenSamples | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.data_id, str) or not self.data_id:
            raise ValueError("JobData.data_id must be a non-empty string")
        if self.request is not None and not isinstance(self.request, TrainingRequest):
            raise TypeError("JobData.request must be a TrainingRequest or None")
        if not isinstance(self.samples, tuple):
            raise TypeError("JobData.samples must be a tuple")
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, (TrajectorySample, TaskSample)):
                raise TypeError(f"JobData.samples[{index}] must be a TrajectorySample or TaskSample")
        if self.written_samples is not None:
            if not isinstance(self.written_samples, WrittenSamples):
                raise TypeError("JobData.written_samples must be a WrittenSamples or None")
            if self.samples:
                raise ValueError("JobData holds its samples or names the written ones, not both")
        if not isinstance(self.delayed, tuple) or not all(isinstance(item, DelayedSample) for item in self.delayed):
            raise TypeError("JobData.delayed must be a tuple of DelayedSample values")
        if self.delayed and (not self.samples or not all(isinstance(sample, TaskSample) for sample in self.samples)):
            raise ValueError("JobData.delayed rides only with task samples")

    @property
    def sample_count(self) -> int:
        """The number of samples of the job, whether the data holds them or names the written ones."""
        return self.written_samples.count if self.written_samples is not None else len(self.samples)

    @property
    def sample_kind(self) -> SampleKind | None:
        """The one kind of the job's samples, or None when it has none; ``ValueError`` for data that holds both."""
        if self.written_samples is not None:
            return self.written_samples.kind
        kinds: set[SampleKind] = {
            "task" if isinstance(sample, TaskSample) else "trajectory" for sample in self.samples
        }
        if len(kinds) > 1:
            raise ValueError(f"job data {self.data_id!r} holds both trajectories and tasks")
        return next(iter(kinds), None)

    def to_dict(self) -> dict[str, Any]:
        """The value as JSON values; ``from_dict`` reads them back to an equal value.

        Precondition: every trajectory, every task's ``metadata`` and the
        request hold only JSON values (strings, finite numbers, booleans,
        None, lists, and objects with string keys). The result holds the same
        values, so it is JSON exactly when the precondition holds.
        """
        samples = [sample_to_dict(sample) for sample in self.samples]
        value: dict[str, Any] = {"data_id": self.data_id, "samples": samples, "request": self.request_to_dict()}
        if self.written_samples is not None:
            value["written_samples"] = self.written_samples.to_dict()
        if self.delayed:
            value["delayed"] = [item.to_dict() for item in self.delayed]
        return value

    def request_to_dict(self) -> dict[str, Any] | None:
        """The training request as JSON values, as ``to_dict`` holds it under ``request``; None without a request.

        A caller that names the data without its samples, such as the identity of a training job
        (``reef.train.jobs.JobLoop.job_id``), reads the request with it and holds no sample.
        """
        if self.request is None:
            return None
        return {"id": self.request.id, **self.request.to_json()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JobData:
        """Read the value that ``to_dict`` wrote.

        Raise ``ValueError`` for a malformed value: a missing key, a value of
        the wrong type, an unknown sample kind, or a sample or request that fails
        its own checks. A value without ``delayed`` has no delayed samples.
        """
        try:
            samples: list[Sample] = []
            for entry in value["samples"]:
                if entry["kind"] == "trajectory":
                    samples.append(trajectory_of(entry))
                elif entry["kind"] == "task":
                    samples.append(
                        TaskSample(
                            Path(entry["task_path"]),
                            tuple(entry["source_agent_record_ids"]),
                            entry["metadata"],
                            None if entry["files"] is None else TaskFiles(**entry["files"]),
                        )
                    )
                else:
                    raise ValueError(f"unknown job data sample kind {entry['kind']!r}")
            request_value = value["request"]
            request = (
                None
                if request_value is None
                else TrainingRequest.from_json(request_value, request_id=request_value["id"])
            )
            delayed = tuple(DelayedSample.from_dict(entry) for entry in value.get("delayed", ()))
            written = value.get("written_samples")
            return cls(
                value["data_id"],
                tuple(samples),
                request=request,
                delayed=delayed,
                written_samples=None if written is None else WrittenSamples(written["kind"], written["count"]),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed job data: {exc!r}") from exc


def trajectory_of(entry: Mapping[str, Any]) -> TrajectorySample:
    """The trajectory sample of an entry that ``sample_to_dict`` wrote."""
    return TrajectorySample(entry["trajectory"], entry["group_id"], tuple(entry["source_agent_record_ids"]))


def trajectories(data: JobData) -> tuple[TrajectorySample, ...]:
    """Read the ATIF trajectory samples in the data's order; task samples require a rollout-capable algorithm.

    ``TypeError`` for a sample of another kind: the function does not filter mixed data.
    """
    found: list[TrajectorySample] = []
    for index, sample in enumerate(data.samples):
        if not isinstance(sample, TrajectorySample):
            raise TypeError(
                f"this algorithm requires trajectories; unsupported sample {index}: {type(sample).__name__}"
            )
        found.append(sample)
    return tuple(found)


def trajectory_groups(data: JobData) -> tuple[tuple[TrajectorySample, ...], ...]:
    """Read explicit, contiguous comparison groups without reordering trajectory rows.

    ``ValueError`` for a trajectory without a ``group_id``, and for a group whose trajectories are not contiguous.
    ``TypeError`` for a sample that is not a trajectory (``trajectories``).
    """
    groups: dict[str, list[TrajectorySample]] = {}
    previous: str | None = None
    for item in trajectories(data):
        if item.group_id is None:
            raise ValueError("group-relative training requires a group_id on every trajectory")
        if item.group_id in groups and item.group_id != previous:
            raise ValueError("comparison group trajectories must be contiguous")
        groups.setdefault(item.group_id, []).append(item)
        previous = item.group_id
    return tuple(tuple(group) for group in groups.values())


@dataclass(frozen=True)
class JobOutcome:
    """How one training job ended.

    Values: ``job_id`` and ``backend`` (the training component's name) are non-empty strings; ``event`` is
    ``finished`` or ``failed``; ``metrics`` is the component's telemetry for the whole job, a mapping that
    encodes as JSON and that Reef records without reading, such as a task job's ``rollout_rewards``;
    ``error`` is a non-empty string exactly when ``event`` is ``failed``. Purpose: the weight trainer's job
    loop makes it when it commits a job's end and keeps the last one in its state; the samples service gives it to the
    record-to-sample stage (``Samples.job_ended``).
    """

    job_id: str
    backend: str
    event: Literal["finished", "failed"]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        for name, value in (("job_id", self.job_id), ("backend", self.backend)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"JobOutcome.{name} must be a non-empty string")
        if self.event not in ("finished", "failed"):
            raise ValueError(f"JobOutcome.event must be finished or failed, got {self.event!r}")
        if (self.error is not None) != (self.event == "failed"):
            raise ValueError("JobOutcome.error must be set exactly when the job failed")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise ValueError("JobOutcome.error must be a non-empty string")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("JobOutcome.metrics must be a mapping")
        metrics = dict(self.metrics)
        json.dumps(metrics, allow_nan=False)
        object.__setattr__(self, "metrics", metrics)

    def to_dict(self) -> dict[str, Any]:
        """The value as a JSON object; ``from_dict`` of the result is an equal value."""
        value: dict[str, Any] = {
            "job_id": self.job_id,
            "backend": self.backend,
            "event": self.event,
            "metrics": dict(self.metrics),
        }
        if self.error is not None:
            value["error"] = self.error
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JobOutcome:
        """Read ``to_dict``'s object; ``ValueError`` for another key set or a malformed value."""
        if not isinstance(value, Mapping):
            raise ValueError("a job outcome must be an object")
        keys = {"job_id", "backend", "event", "metrics"} | ({"error"} if "error" in value else set())
        if set(value) != keys:
            raise ValueError(f"a job outcome has the keys {sorted(keys)}, not {sorted(value)}")
        return cls(value["job_id"], value["backend"], value["event"], value["metrics"], value.get("error"))
