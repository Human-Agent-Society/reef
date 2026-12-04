"""The job plan: which stored samples a job trains, in which groups, and with which patches.

A recipe never returns a job's data. Its data can hold tens of thousands of trajectories, so the recipe returns a
``JobPlan``, and control writes the job's data from the stored samples that the plan names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TeacherFromSample:
    """A teacher request made from the request of a stored sample.

    Values: ``sample_id`` is the non-empty ID of a stored trajectory sample of the same job plan, or None for the
    entry's own sample. ``appended_messages`` is a tuple of chat messages, each a mapping, that follow that sample's
    request. Purpose: an entry's ``SamplePatch.teacher`` names it, so that a recipe such as SDPO does not return the
    whole conversation of each sample; control builds the teacher request when it writes the job's data.
    """

    sample_id: str | None = None
    appended_messages: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.sample_id is not None and (not isinstance(self.sample_id, str) or not self.sample_id):
            raise ValueError("a teacher's sample_id is a non-empty string or None")
        if not all(isinstance(message, Mapping) for message in self.appended_messages):
            raise ValueError("appended_messages is a tuple of message mappings")

    def to_json(self) -> dict[str, Any]:
        """This value as a JSON object, which ``from_json`` reads back."""
        return {
            "sample_id": self.sample_id,
            "appended_messages": [dict(message) for message in self.appended_messages],
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> TeacherFromSample:
        """The value that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(value["sample_id"], tuple(dict(message) for message in value["appended_messages"]))


@dataclass(frozen=True)
class SamplePatch:
    """The changes that a job makes to one stored trajectory sample, without changing the stored sample.

    Values: ``reef`` is a JSON object that control deep-merges into the trajectory's Reef metadata (``extra.reef``,
    ``TrajectorySample.metadata``), as ``TrajectorySample.with_metadata`` and ``with_training`` do; a patch never
    holds the trajectory's steps. ``source_agent_record_ids``, when not None, replaces the sample's source records.
    ``teacher``, when not None, gives the sample a teacher request (``TeacherFromSample``) in place of
    ``reef["teacher"]``; the two are exclusive. Purpose: a ``JobPlanEntry`` holds it; control applies it when it
    writes the job's data.
    """

    reef: Mapping[str, Any] = field(default_factory=dict)
    source_agent_record_ids: tuple[str, ...] | None = None
    teacher: TeacherFromSample | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(key, str) for key in self.reef):
            raise ValueError("a sample patch's reef keys are strings")
        if self.teacher is not None and "teacher" in self.reef:
            raise ValueError("a sample patch sets the teacher once: in reef or in teacher")
        if self.source_agent_record_ids is not None and not all(
            isinstance(record_id, str) and record_id for record_id in self.source_agent_record_ids
        ):
            raise ValueError("source_agent_record_ids holds non-empty record IDs")

    def to_json(self) -> dict[str, Any]:
        """This patch as a JSON object, which ``from_json`` reads back."""
        return {
            "reef": dict(self.reef),
            "source_agent_record_ids": (
                None if self.source_agent_record_ids is None else list(self.source_agent_record_ids)
            ),
            "teacher": None if self.teacher is None else self.teacher.to_json(),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> SamplePatch:
        """The patch that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        sources = value["source_agent_record_ids"]
        teacher = value["teacher"]
        return cls(
            dict(value["reef"]),
            None if sources is None else tuple(sources),
            None if teacher is None else TeacherFromSample.from_json(teacher),
        )


@dataclass(frozen=True)
class JobPlanEntry:
    """One sample of a job: a stored sample, its group in the job, and its patch.

    Values: ``sample_id`` is the non-empty ID of a stored sample. ``group`` is the non-empty name of the sample's
    group in this job, or None to keep the sample's own group. ``patch`` is a ``SamplePatch``, or None for the
    stored sample as it is. Purpose: a ``JobPlan`` holds it.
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
    """The samples of one job, in training order.

    Values: ``entries`` is a non-empty tuple of ``JobPlanEntry``, and no two entries name the same sample. A
    ``TeacherFromSample`` of an entry names a sample of the plan. Purpose: a ``StartJob`` decision holds it; control
    checks it against the stored samples and writes the job's data from it.
    """

    entries: tuple[JobPlanEntry, ...]

    def __post_init__(self) -> None:
        if not self.entries:
            raise ValueError("a job plan holds at least one sample")
        sample_ids = [entry.sample_id for entry in self.entries]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("a job plan names each sample once")
        for entry in self.entries:
            teacher = None if entry.patch is None else entry.patch.teacher
            if teacher is not None and teacher.sample_id is not None and teacher.sample_id not in sample_ids:
                raise ValueError(f"a teacher names sample {teacher.sample_id!r}, which the job plan does not hold")

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """The IDs of the plan's samples, in training order."""
        return tuple(entry.sample_id for entry in self.entries)

    def to_json(self) -> dict[str, Any]:
        """This plan as a JSON object, which ``from_json`` reads back."""
        return {"entries": [entry.to_json() for entry in self.entries]}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> JobPlan:
        """The plan that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(tuple(JobPlanEntry.from_json(entry) for entry in value["entries"]))
