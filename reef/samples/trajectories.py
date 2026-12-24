"""Runs as samples: the calls of each run that ended, without a report (RFC #1054).

``TrajectorySamples`` links the inference records that it reads into conversations (``reef.core.trajectory.index``)
and cuts each conversation into runs. A run is the calls of a conversation after the last cut on its path, up to the
call where the run ends. When a run ends is the class's end condition, ``run_ends_after``: by default, when its last
call has had no continuing call and no retry for ``trajectory_idle_seconds``, counted from the call's
``created_at``. The stage then forms one ``TrajectorySet`` of the run's calls, cuts the conversation there, and the
class makes its sample (``trajectory_sample``): by default the calls as one ATIF ``TrajectorySample``
(``make_trajectory``). A later call of the same conversation starts the next run.

A class whose sample reads the call after the run, as a judge reads the run's next state, names that call
(``next_state``); the set carries it. A class whose sample calls a model sets ``model_call_concurrency``: then the
samples service makes the samples, and the trainer's step never waits for the model (``reef.samples.base.Samples``).

It is the base of a method that needs no report, such as SFT on traffic, on-policy distillation, or harness evolution
on recorded traffic; such a method overrides ``run_ends_after`` and ``trajectory_sample``. Every record that is not an
inference, such as a report, ends at once. A method with reports extends ``ReportSamples``, whose default sample is
the same trajectory with the report's score.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Self

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.index import RecordLink, TrajectoryIndex, declared_parent
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import SampleResult, TrajectorySample
from reef.samples.base import Samples, SampleStage, is_unfinished_call
from reef.samples.context import PipelineContext
from reef.samples.sets import RecordSet, RecordSetUnit

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class TrajectorySet(RecordSet):
    """The calls of one trajectory, oldest first; the last call ends it.

    Values: a record set whose records are ``calls``, at least one, each an inference record of the stage's
    scenario. ``set_id`` is the ID of the last call, so the sample of a run is named after the call that ended it.
    The constructor checks both. ``next_call`` is the call after the run that the class reads when it makes the
    sample (``TrajectorySamples.next_state``), or None. It is not a record of the set: it belongs to a later run, and
    the set neither holds nor releases it.
    Purpose: ``TrajectorySamples`` forms it and makes its sample (``trajectory_sample``).
    """

    calls: tuple[AgentRecord, ...]
    next_call: AgentRecord | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.calls:
            raise ValueError("a trajectory has at least one call")
        if self.set_id != self.calls[-1].agent_record_id:
            raise ValueError("a trajectory set is named after its last call")
        if self.next_call is not None and self.next_call.agent_record_id in self.record_ids():
            raise ValueError("the next call of a trajectory set is not one of its calls")

    def records(self) -> tuple[AgentRecord, ...]:
        return self.calls


@dataclass(frozen=True)
class TrajectorySettings(PluginSettings):
    """The config of ``TrajectorySamples``: when a trajectory ends.

    Values: ``trajectory_idle_seconds`` is a positive number. The constructor refuses other values.
    Purpose: ``TrajectorySamples.from_config`` parses it from ``recipe.samples``.
    """

    trajectory_idle_seconds: float = config_option(
        300.0, help="The seconds without a continuing call after which a trajectory ends and trains."
    )

    def __post_init__(self) -> None:
        idle = self.trajectory_idle_seconds
        if isinstance(idle, bool) or not isinstance(idle, (int, float)) or idle <= 0:
            raise ValueError(f"trajectory_idle_seconds must be a positive number, got {idle!r}")


class TrajectorySamples(Samples):
    """Make one sample of each run that ended (``run_ends_after``); by default a run ends when its last call had no
    continuing call for ``trajectory_idle_seconds``.

    Its stage (``TrajectoryStage``) forms the set of each run that ended. The sample of a set is
    ``trajectory_sample``, whose source records are the run's calls.

    Config: ``TrajectorySettings``.
    """

    def __init__(self, context: PipelineContext, *, trajectory_idle_seconds: float = 300.0) -> None:
        self.trajectory_idle_seconds = trajectory_idle_seconds

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        settings = TrajectorySettings.parse(config, plugin_class=cls)
        return cls(context, trajectory_idle_seconds=settings.trajectory_idle_seconds)

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return TrajectoryStage(self, context)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
        """The end condition: the seconds after the call of ``last_call`` at which a run ends at ``last_call``, or
        None when no run ends there. ``next_call`` is the first later call that continued or retried ``last_call``, or
        None while there is none. The default ends a run at a call that nothing continued or retried for
        ``trajectory_idle_seconds``. The stage asks again after each record and each time it advances, so the answer
        can change when ``next_call`` arrives."""
        return None if next_call is not None else self.trajectory_idle_seconds

    def admits(self, record: AgentRecord) -> bool:
        """Whether the stage reads the inference record ``record`` as a call of a conversation. A call that the class
        does not admit, such as a side call of an agent, ends at once, and no run holds it. The default admits every
        call."""
        return True

    def follows(self, record: AgentRecord) -> str | None:
        """The ID of the earlier call that ``record`` follows, when its messages need not continue that call, such
        as after an agent rewrote its transcript; or None. The stage gives ``record`` to ``run_ends_after`` as that
        call's ``next_call``. The default is None: a call follows the call that its messages continue."""
        return None

    def next_state(self, run: TrajectorySet, next_call: AgentRecord | None) -> AgentRecord | None:
        """The call that the sample of ``run`` reads after the run, such as the state that a judge reads, or None.
        ``next_call`` is the call that followed the run's last call, or None. The stage asks once, in control, when
        the run ends, and forms the set with the answer (``TrajectorySet.next_call``). The default reads none."""
        return None

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        """The sample of a run without a report, or None for a run that trains nothing. The default is the run's
        calls as one ATIF trajectory, without a reward."""
        return make_trajectory(record_set.calls)

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        run = trajectory_set(record_set)
        sample = self.trajectory_sample(run)
        if sample is None:
            return SampleResult.skipped()
        return SampleResult.ready((replace(sample, source_agent_record_ids=run.record_ids()),))


class TrajectoryStage(SampleStage):
    """The stage of a ``TrajectorySamples``: it cuts each conversation into runs, and forms the set of each run that
    ended.

    The stage keeps each inference record, with the time of its call, until its release. That time is the record's
    ``created_at`` on the monotonic clock, and never later than the push, so a stage that reads old records again,
    such as after a restart, does not wait again. At each ``advance``, in the order of the calls, a call whose run ended
    by then (``TrajectorySamples.run_ends_after``) forms the set of its run; a run whose end condition waits no time
    ends at the push of the record that makes it end: the calls on its path after the last cut,
    without the calls that a retry replaced and the calls whose reply is unfinished (``is_unfinished_call``), which end.
    The stage then cuts the conversation at that call. A run that
    holds a call of another set, as a branch from the middle of an earlier run does, or a call that the stage
    released, ends without a set, with its other calls.

    Values: ``samples`` is the ``TrajectorySamples`` of the pipeline. ``scenario`` is the pipeline's. ``cuts`` holds the
    calls at which a run ended.
    Purpose: ``TrajectorySamples.make_stage`` makes it, and the pipeline drives it.
    """

    samples: TrajectorySamples

    def __init__(self, samples: TrajectorySamples, context: PipelineContext) -> None:
        super().__init__(samples)
        self.scenario = context.scenario
        #: The inference records, by ID, until their release.
        self.inferences: dict[str, AgentRecord] = {}
        #: The monotonic time of the call of each inference record that no run holds yet.
        self.called_at: dict[str, float] = {}
        self.trajectories = TrajectoryIndex()
        #: The calls at which a run ended. A later call of the conversation starts the next run.
        self.cuts: set[str] = set()
        #: The first call that follows each call by the class's ``follows``, by the ID of the call it follows.
        self.followers: dict[str, str] = {}
        #: The records that joined ``terminal`` since the last ``take_releasable_record_ids``.
        self.newly_terminal: set[str] = set()

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        if record.scenario != self.scenario:
            raise ValueError("records must belong to the pipeline's scenario")
        if record.request_type is not RequestType.INFERENCE or not self.samples.admits(record):
            self.end_records((record.agent_record_id,))
            return
        if record.agent_record_id in self.inferences:
            return
        self.inferences[record.agent_record_id] = record
        age_seconds = max(0.0, time.time() - record.created_at)
        self.called_at[record.agent_record_id] = time.monotonic() - age_seconds
        # The store linked the record when it wrote it; a record that the trainer does not give is linked by content.
        self.trajectories.add(
            record,
            link=link,
            named_parent=declared_parent(record.payload),
        )
        # A run whose end condition waits no time ends as the record arrives: at the call that the record continues
        # or retries, whose next call it is, or at the record itself. A run that waits for time ends at ``advance``,
        # so a replay of old records reads a whole conversation before it ends a run.
        followed = self.samples.follows(record)
        if followed is not None and followed in self.inferences and followed not in self.followers:
            self.followers[followed] = record.agent_record_id
        path = self.trajectories.path(record.agent_record_id)
        for call in dict.fromkeys((*path[-2:-1], *(() if followed is None else (followed,)), path[-1])):
            if call in self.called_at and self.run_end(call) == self.called_at[call]:
                self.end_run(call)

    def next_call(self, record_id: str) -> AgentRecord | None:
        """The call that follows the call ``record_id``: the first that the class says follows it (``follows``), else
        the first that continued or retried it, when the stage still holds it."""
        next_id = self.followers.get(record_id) or self.trajectories.next_call(record_id)
        return None if next_id is None else self.inferences.get(next_id)

    def run_end(self, record_id: str) -> float | None:
        """The monotonic time at which a run ends at the waiting call ``record_id``, or None when none ends there."""
        seconds = self.samples.run_ends_after(self.inferences[record_id], self.next_call(record_id))
        return None if seconds is None else self.called_at[record_id] + seconds

    def advance(self, now: float) -> None:
        """Take in the samples that came, then form the set of each run that ended by ``now``, in the order of the
        calls."""
        super().advance(now)
        for record_id in list(self.called_at):
            # An earlier run of this pass can hold the call.
            if record_id not in self.called_at:
                continue
            end = self.run_end(record_id)
            if end is not None and now >= end:
                self.end_run(record_id)

    def end_run(self, record_id: str) -> None:
        """End the run at the call ``record_id``: cut the conversation there, and form the run's set unless the run
        holds a call of another set or a released call."""
        path = self.trajectories.path(record_id)
        last_cut = max((position for position, call in enumerate(path[:-1]) if call in self.cuts), default=-1)
        span = path[last_cut + 1 :]
        # An unfinished reply trains nothing, and the request of the call that follows it holds all that its call
        # adds. So its call ends without a set, as a call that a retry replaced does.
        calls = [
            call
            for call in self.trajectories.trajectory(record_id)
            if call in span and not (call in self.inferences and is_unfinished_call(self.inferences[call]))
        ]
        self.cuts.add(record_id)
        # A call that a retry replaced ends with the run, unless its own run may still end: the class's end condition
        # gives it an end time, as for a turn whose first answer keeps its slot.
        replaced = [
            call
            for call in span
            if call not in calls
            and not (call in self.called_at and call != record_id and self.run_end(call) is not None)
        ]
        for call in (*calls, *replaced):
            self.called_at.pop(call, None)
        # The calls that a retry replaced end with the run, as do all its free calls when it cannot train.
        unavailable = [call for call in calls if call not in self.inferences]
        taken = [call for call in calls if call in self.set_of_record]
        ending = replaced if not (unavailable or taken) else [*calls, *replaced]
        self.end_records(call for call in ending if call in self.inferences and call not in self.set_of_record)
        if unavailable or taken:
            logger.warning(
                "scenario %r: the run that ends at %s does not train; its calls %r are in another set or already "
                "released",
                self.scenario,
                record_id,
                taken or unavailable,
            )
            return
        if not calls:
            return
        run = TrajectorySet(set_id=calls[-1], calls=tuple(self.inferences[call] for call in calls))
        self.form(replace(run, next_call=self.samples.next_state(run, self.next_call(calls[-1]))))

    def next_due(self) -> float | None:
        """The time at which the earliest waiting run ends, unless a call continues it first."""
        ends = [end for record_id in self.called_at if (end := self.run_end(record_id)) is not None]
        return min(ends) if ends else None

    def reject(self, record_set: RecordSet) -> None:
        super().reject(record_set)
        self.newly_terminal.update(record_set.record_ids())

    def consume(self, unit: RecordSetUnit) -> None:
        super().consume(unit)
        self.newly_terminal |= unit.consumed_ids()

    def end_records(self, record_ids: Iterable[str]) -> None:
        """End ``record_ids``, which no set holds: they are releasable."""
        ended = frozenset(record_ids)
        self.terminal |= ended
        self.newly_terminal |= ended

    def take_releasable_record_ids(self) -> frozenset[str]:
        """The records of ``newly_terminal`` that no call of ``release_records`` released since."""
        ended, self.newly_terminal = self.newly_terminal, set()
        return frozenset(ended & self.terminal)

    def release_records(self, agent_record_ids: frozenset[str]) -> None:
        super().release_records(agent_record_ids)
        for record_id in agent_record_ids:
            self.inferences.pop(record_id, None)
            self.called_at.pop(record_id, None)
            self.followers.pop(record_id, None)
        self.trajectories.forget(agent_record_ids)

    def operational_metrics(self) -> Mapping[str, float | int]:
        """The calls that wait for their run to end."""
        return {"waiting_calls": len(self.called_at)}


def trajectory_set(record_set: RecordSet) -> TrajectorySet:
    """Return ``record_set`` as a trajectory set. A trajectory stage forms only trajectory sets."""
    if not isinstance(record_set, TrajectorySet):
        raise TypeError(f"the trajectory stage forms trajectory sets, not {type(record_set).__name__}")
    return record_set


__all__ = ["TrajectorySamples", "TrajectorySet", "TrajectorySettings", "TrajectoryStage", "trajectory_set"]
