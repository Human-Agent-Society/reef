"""The job plan: which stored samples a job trains, in which groups, and with which patches.

A recipe never returns a job's data. Its data can hold tens of thousands of trajectories, so the recipe returns a
``JobPlan``, and control writes the job's data from the stored samples that the plan names (``JobPlan.job_data``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.core.training_request import TrainingRequest
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData


@dataclass(frozen=True)
class SamplePatch:
    """The changes that a job makes to one stored trajectory sample, without changing the stored sample.

    Values: ``reef`` is a JSON object; each of its keys replaces the same key of the trajectory's Reef metadata
    (``extra.reef``, ``TrajectorySample.metadata``), as ``TrajectorySample.with_metadata`` does, and holds that key's
    whole new value. ``source_agent_record_ids``, when not None, replaces the sample's source records.
    ``trajectory``, when not None, is a whole ATIF trajectory that replaces the sample's, such as an upload that the
    recipe rendered; ``reef`` is then empty. Purpose: a ``JobPlanEntry`` holds it; control applies it (``apply``)
    when it writes the job's data.
    """

    reef: Mapping[str, Any] = field(default_factory=dict)
    source_agent_record_ids: tuple[str, ...] | None = None
    trajectory: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(key, str) for key in self.reef):
            raise ValueError("a sample patch's reef keys are strings")
        if self.trajectory is not None and self.reef:
            raise ValueError("a sample patch that replaces the trajectory sets nothing else in it")
        if self.source_agent_record_ids is not None and not all(
            isinstance(record_id, str) and record_id for record_id in self.source_agent_record_ids
        ):
            raise ValueError("source_agent_record_ids holds non-empty record IDs")

    def apply(self, sample: TrajectorySample) -> TrajectorySample:
        """``sample`` with this patch: its trajectory replaced, or its Reef metadata keys replaced; then its source
        records replaced."""
        patched = (
            replace(sample, trajectory=dict(self.trajectory))
            if self.trajectory is not None
            else sample.with_metadata(**self.reef)
        )
        if self.source_agent_record_ids is not None:
            patched = replace(patched, source_agent_record_ids=self.source_agent_record_ids)
        return patched

    def to_json(self) -> dict[str, Any]:
        """This patch as a JSON object, which ``from_json`` reads back."""
        return {
            "reef": dict(self.reef),
            "source_agent_record_ids": (
                None if self.source_agent_record_ids is None else list(self.source_agent_record_ids)
            ),
            "trajectory": None if self.trajectory is None else dict(self.trajectory),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SamplePatch:
        """The patch that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        sources = value["source_agent_record_ids"]
        trajectory = value["trajectory"]
        return cls(
            dict(value["reef"]),
            None if sources is None else tuple(sources),
            None if trajectory is None else dict(trajectory),
        )


@dataclass(frozen=True)
class JobPlanEntry:
    """One sample of a job: a stored sample, its group in the job, and its patch.

    Values: ``sample_id`` is the non-empty ID of a stored sample. ``group`` is the non-empty name of the sample's
    group in this job, or None to keep the group that control stores for it. ``patch`` is a ``SamplePatch``, or None
    for the stored sample as it is; only a trajectory takes a patch. Purpose: a ``JobPlan`` holds it.
    """

    sample_id: str
    group: str | None = None
    patch: SamplePatch | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("a job plan entry names a non-empty sample_id")
        if self.group is not None and (not isinstance(self.group, str) or not self.group):
            raise ValueError("a job plan entry's group is a non-empty string or None")

    def to_json(self) -> dict[str, Any]:
        """This entry as a JSON object, which ``from_json`` reads back."""
        return {
            "sample_id": self.sample_id,
            "group": self.group,
            "patch": None if self.patch is None else self.patch.to_json(),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> JobPlanEntry:
        """The entry that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        patch = value["patch"]
        return cls(value["sample_id"], value["group"], None if patch is None else SamplePatch.from_json(patch))


@dataclass(frozen=True)
class JobPlan:
    """The samples of one job, in training order, and the samples that it takes without training them.

    Values: ``entries`` is a tuple of ``JobPlanEntry``, and no two entries name the same sample. It is empty only for
    a job whose request gives its whole input, such as a dataset job, or one whose samples are all left out.
    ``left_out`` is a tuple of distinct non-empty IDs of stored samples that the job takes but leaves out of its data,
    such as samples that the recipe finds too long; no entry names one. The job's commit counts both trained.
    Purpose: a ``StartJob`` decision holds it; control checks it against the stored samples and writes the job's data
    from it (``job_data``).
    """

    entries: tuple[JobPlanEntry, ...]
    left_out: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        sample_ids = [entry.sample_id for entry in self.entries]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("a job plan names each sample once")
        if not all(isinstance(sample_id, str) and sample_id for sample_id in self.left_out):
            raise ValueError("left_out holds non-empty sample IDs")
        if len(set(self.left_out)) != len(self.left_out) or set(self.left_out) & set(sample_ids):
            raise ValueError("left_out names each sample once, and no sample of an entry")

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """The IDs of the plan's samples, in training order."""
        return tuple(entry.sample_id for entry in self.entries)

    @property
    def taken_sample_ids(self) -> tuple[str, ...]:
        """The IDs of every sample that the job takes: its entries' samples, then the left-out samples."""
        return self.sample_ids + self.left_out

    def job_data(
        self,
        samples: Mapping[str, Sample],
        groups: Mapping[str, str | None],
        data_id: str,
        request: TrainingRequest | None = None,
    ) -> JobData:
        """The job's data: the stored sample of each entry (``samples``, by ID), in the plan's order, with the stored
        group (``groups``) of a trajectory that names none, then the entry's group and patch.

        Raise ``KeyError`` for an entry whose sample ``samples`` does not hold, and ``ValueError`` for a patch of a
        task.
        """
        data: list[Sample] = []
        for entry in self.entries:
            sample = samples[entry.sample_id]
            if not isinstance(sample, TrajectorySample):
                if entry.patch is not None or entry.group is not None:
                    raise ValueError(f"a job plan patches only trajectories, not task {entry.sample_id!r}")
                data.append(sample)
                continue
            group = entry.group or sample.group_id or groups.get(entry.sample_id)
            sample = replace(sample, group_id=group)
            data.append(sample if entry.patch is None else entry.patch.apply(sample))
        return JobData(data_id, tuple(data), request=request)

    def to_json(self) -> dict[str, Any]:
        """This plan as a JSON object, which ``from_json`` reads back."""
        return {"entries": [entry.to_json() for entry in self.entries], "left_out": list(self.left_out)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> JobPlan:
        """The plan that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(tuple(JobPlanEntry.from_json(entry) for entry in value["entries"]), tuple(value["left_out"]))
