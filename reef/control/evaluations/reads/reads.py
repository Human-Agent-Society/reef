"""The reads of the artifact evaluations of a scenario: their status, their rollouts, and the calls and
trajectories of their rollouts.

``EvaluationReads`` answers the evaluation read routes (``reef.control.api.routes.evaluations``). It reads the evaluations
from the scenario's evaluation store, their rollouts from the ``evaluations`` work queue, and the kept calls of each
rollout from the data store. It changes no evaluation and no rollout: ``ArtifactEvaluations``
(``service``) holds the operations that change them. No aiohttp types appear here.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from reef.control.evaluations.progress import evaluation_stop_reason, rollout_ended
from reef.control.evaluations.reads.calls import EvaluationCallReads
from reef.control.evaluations.reads.pages import RolloutOrders, rollout_page
from reef.control.evaluations.reads.views import attach_call_totals, evaluation_summary, rollout_rows
from reef.core.errors import InternalError, ServiceUnavailableError
from reef.core.work.evaluation import (
    agent_calls_kept,
    item_position,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.protocol.evaluation.scores import mean_benchmark_score
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import RolloutCallTotals, sum_evaluation_calls
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationKey,
    EvaluationPosition,
    EvaluationSource,
    EvaluationState,
    KeyedEvaluationStore,
    StoredEvaluation,
    check_evaluation_start_id,
)
from reef.storage.scenario.record_items import evaluation_call_items

#: The most ended evaluations whose progress one ``EndedProgress`` keeps.
ENDED_PROGRESS_ENTRIES = 10_000


@dataclass(frozen=True)
class ProgressEntry:
    """One cached evaluation end for status and summary queries.

    ``saved`` is true for a store result and false for a queue estimate after all visible rollouts ended.
    ``progress`` is None when there were neither rollouts nor a dedicated start. Otherwise it is a JSON
    object from ``evaluation_progress`` or its historical equivalent. The cache requires a ``benchmarks``
    list of objects. Each benchmark and the outer object have integer counts 0 <= scored <= total.
    Other fields can vary with the writer version. Readers recheck storage for estimates so a later
    settlement takes precedence, including a saved None.
    """

    progress: dict[str, JsonValue] | None
    saved: bool

    def __post_init__(self) -> None:
        if not isinstance(self.saved, bool):
            raise TypeError("saved must be a boolean")
        if self.progress is None:
            return
        benchmarks = self.progress.get("benchmarks")
        if not isinstance(benchmarks, list):
            raise ValueError("evaluation progress requires a benchmarks list")
        for row in (self.progress, *benchmarks):
            if not isinstance(row, dict):
                raise ValueError("benchmark progress must be an object")
            scored, total = row.get("scored"), row.get("total")
            if type(scored) is not int or type(total) is not int or not 0 <= scored <= total:
                raise ValueError("evaluation progress requires integer counts with 0 <= scored <= total")


class EndedProgress:
    """A bounded cache of progress by scenario, evaluation ID and finish time.

    A retry or resume gives the next end a different finish time. A running evaluation has no entry.
    Concurrent status queries share one lock for reads, updates and eviction. A saved value supersedes
    a provisional one for the same end. At capacity a new key evicts the least recently used key.
    """

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[str, str, float], ProgressEntry] = OrderedDict()
        self.lock = threading.Lock()

    def read(self, scenario: str, stored: StoredEvaluation) -> ProgressEntry | None:
        """Return the entry for this end, if present, and mark it as recently used."""
        if stored.finished_at is None:
            return None
        key = (scenario, stored.evaluation_id, stored.finished_at)
        with self.lock:
            if key not in self.entries:
                return None
            self.entries.move_to_end(key)
            return self.entries[key]

    def add(self, scenario: str, evaluation_id: str, finished_at: float, entry: ProgressEntry) -> None:
        """Keep the first queue result until the store supplies progress for this end."""
        key = (scenario, evaluation_id, finished_at)
        with self.lock:
            if not entry.saved and key in self.entries:
                return
            self.entries[key] = entry
            if len(self.entries) > ENDED_PROGRESS_ENTRIES:
                self.entries.popitem(last=False)


#: The most rollouts whose calls a read of every rollout of an evaluation reads one rollout at a time, while the
#: data store does not know the call totals yet. Above it, the read takes all the calls of the evaluation in one pass.
SINGLE_ROLLOUT_READS = 256


def agent_counts(totals: RolloutCallTotals) -> dict[int, int]:
    """The number of agent calls of each attempt in ``totals``, by attempt, as ``agent_calls_kept`` reads them."""
    return {attempt: found.count for (attempt, caller), found in totals.items() if caller == "agent"}


def progress_benchmarks(progress: Mapping[str, JsonValue]) -> list[dict[str, JsonValue]]:
    """The counts of each benchmark in a stored progress."""
    return cast(list[dict[str, JsonValue]], progress["benchmarks"])


def with_ended_scored_share(row: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Add ``ended_scored_share`` to counts that an older Reef kept. It is None when they have no ``ended``."""
    ended = cast(int | None, row.get("ended"))
    return {**row, "ended_scored_share": cast(int, row["scored"]) / ended if ended else None}


def next_position(keys: Sequence[EvaluationKey], limit: int) -> EvaluationPosition | None:
    """The ``before`` of the page after ``keys``, a page of at most ``limit``: None after the last evaluation."""
    return keys[-1].position if len(keys) == limit else None


class EvaluationReads(EvaluationCallReads):
    """Reads the artifact evaluations of a service's scenarios, their rollouts, and the calls of their rollouts.

    Values: ``source`` supplies scoped evaluation reads and owners. ``queue`` holds the rollouts.
    The reader extends ``EvaluationCallReads`` with rollout pages
    and evaluation status. ``ended_progress`` keeps the
    progress of ended evaluations for ``status_json``, and ``ended_summaries`` keeps their summaries for
    ``summaries_json``, at most ``ENDED_PROGRESS_ENTRIES``, in the order of their last use; ``ended_summaries_lock``
    guards ``ended_summaries``.

    Purpose: service assembly shares one reader across evaluation queries and result processing. The read routes
    call ``get``, ``find_start``, ``newest``, ``page_json``, ``status_json``, ``summaries_json``,
    ``rollout_page_json``, ``rollouts_json``, ``calls_json``, ``call_json``, ``trajectories_json``,
    ``exported_rollouts`` and ``rollout_trajectories``. No method changes an evaluation or a rollout. ``status_json`` caches saved progress.
    ``rollout_views`` caches the call totals of an ended rollout.
    """

    def __init__(self, source: EvaluationSource, queue: WorkQueue, store: DataStore | None) -> None:
        super().__init__(source, queue, store)
        self.ended_progress = EndedProgress()
        self.rollout_orders = RolloutOrders()
        self.ended_summaries: OrderedDict[tuple[str, str, float], dict[str, object]] = OrderedDict()
        self.ended_summaries_lock = threading.Lock()

    def find_start(self, scenario: str, start_id: str) -> AcceptedStart | None:
        """Find the evaluation that ``start_id`` started in ``scenario``, or return None for an unused start ID.

        Raise ``ValueError`` for an ID that no start can have, and ``NotImplementedError`` for a store without keyed
        starts.
        """
        check_evaluation_start_id(start_id)
        with self.source.evaluation_store(scenario) as store:
            if not isinstance(store, KeyedEvaluationStore):
                raise NotImplementedError("the scenario store does not support evaluation start IDs")
            return store.find_start(start_id)

    def rollout_page_json(
        self,
        scenario: str,
        evaluation_id: str,
        *,
        offset: int,
        limit: int,
        calls: bool,
        state: str = "all",
        benchmark: str | None = None,
        lowest_first: bool = False,
    ) -> dict[str, object] | None:
        """The requested rollout page. The total counts rollouts in the current filter."""
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        page = rollout_page(
            self.work,
            self.rollout_orders,
            scenario,
            stored,
            offset=offset,
            limit=limit,
            state=state,
            benchmark=benchmark,
            lowest_first=lowest_first,
        )
        views = self.rollout_views(scenario, stored, page.items, positions=page.positions, calls=calls)
        result: dict[str, object] = {"rollouts": views, "total": page.total, "offset": offset}
        if page.means is not None:
            result["task_means"] = page.means
        return result

    def rollouts_json(self, scenario: str, evaluation_id: str, *, calls: bool = True) -> list[dict[str, Any]] | None:
        """The rollouts of one evaluation, in task and repeat order, each as ``{task, task_index, repeat, state,
        attempt_count, started_at, ended_at, score, outcome, rewards, error, cause, trial_exception, truncated_calls,
        calls, verifier_calls, latest_calls}``; None when ``scenario`` has no evaluation ``evaluation_id``.

        ``state`` is the rollout's queue state, or ``waiting`` for a rollout that ``max_concurrent_rollouts`` keeps
        out of the queue yet, also one that a retry or a resume runs again (``rollout_waits``). ``started_at`` and
        ``ended_at`` are its work item's times; a rollout that waits to run again has no ``ended_at``, ``score`` or
        ``error``. ``outcome`` is the state of its ``RolloutOutcome``, and null until the rollout ended
        (``rollout_ended``).
        ``score`` is the rollout's ``RolloutScore`` as JSON once it finished, else null; ``rewards`` is every reward
        of its verifier (``verifier_rewards``, RFC #1297), and null when it has none, as for a rollout that finished
        before Reef kept them; ``error`` is the reason of a failed rollout, else null. ``calls`` is the ``EvaluationCallTotals`` of the rollout's kept agent calls as JSON,
        or null when the data store keeps no agent call of it; ``verifier_calls`` is the same for its verifier calls.
        ``latest_calls`` gives the agent totals for ``attempt_count`` only, or null without a kept call for it.
        It reads the call totals that the data store keeps (``EvaluationCallTotalStore.read``), and the calls of an
        ended rollout whose totals miss agent calls, which it repairs; until the store knows every total, it reads
        the metadata of the calls. With ``calls`` false, it reads the queue only and omits all three totals.
        """
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        if stored.finished_at is None:
            items = self.work.running_rollouts(evaluation_id, scenario)
        else:
            items = self.rollouts(evaluation_id, scenario, payload=False)
        return self.rollout_views(scenario, stored, items, calls=calls)

    def rollout_views(
        self,
        scenario: str,
        stored: StoredEvaluation,
        items: Sequence[WorkItem],
        *,
        calls: bool,
        positions: Sequence[tuple[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Render all rollouts, or the specified positions in their requested order."""
        listed = rollout_rows(stored, items, positions)
        if not calls:
            return listed
        evaluation_id = stored.evaluation_id
        by_position = {item_position(item.id)[1:]: item for item in items}
        place = self.call_store(scenario)
        wanted = None if positions is None else [(view["task_index"], view["repeat"]) for view in listed]
        kept = None if place is None else place[0].call_totals.read(place[1], scenario, evaluation_id, wanted)
        if kept is None:
            kept = self.added_up_calls(scenario, stored, listed, by_position, every_rollout=positions is None)
        elif place is not None:
            for view in listed:
                position = (view["task_index"], view["repeat"])
                queued = by_position.get(position)
                if (
                    queued is None
                    or not rollout_ended(queued)
                    or agent_calls_kept(queued, agent_counts(kept.get(position, {})))
                ):
                    continue
                # An ended rollout whose totals miss agent calls: an older writer kept them without totals.
                summed = sum_evaluation_calls(
                    item.metadata
                    for item in evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=position)
                )
                totals = summed.get((scenario, evaluation_id, *position), {})
                kept[position] = totals
                if agent_calls_kept(queued, agent_counts(totals)):
                    place[0].call_totals.write(place[1], scenario, evaluation_id, position, totals)
        attach_call_totals(listed, kept)
        return listed

    def added_up_calls(
        self,
        scenario: str,
        stored: StoredEvaluation,
        listed: Sequence[Mapping[str, Any]],
        by_position: Mapping[tuple[int, int], WorkItem],
        *,
        every_rollout: bool,
    ) -> dict[tuple[int, int], RolloutCallTotals]:
        """The ``RolloutCallTotals`` of the rollouts ``listed`` of ``stored``, from their kept calls, while the data
        store does not know the call totals yet. A rollout that no worker took has no call, so it is not read. With
        ``every_rollout`` and more than ``SINGLE_ROLLOUT_READS`` rollouts to read, one pass reads all the calls of
        the evaluation."""
        place = self.call_store(scenario)
        unread: list[tuple[int, int]] = []
        for view in listed:
            position = (view["task_index"], view["repeat"])
            queued = by_position.get(position)
            # An ended evaluation can outlive its items, and keeps their calls.
            if not (queued.attempt_count == 0 if queued is not None else stored.finished_at is None):
                unread.append(position)
        if place is None or not unread:
            return {}
        evaluation_id = stored.evaluation_id
        kept: Iterator[StoredItem]
        if every_rollout and len(unread) > SINGLE_ROLLOUT_READS:
            kept = evaluation_call_items(*place, scenario, evaluation_id, content=False)
        else:
            kept = (
                call_item
                for position in unread
                for call_item in evaluation_call_items(
                    *place, scenario, evaluation_id, content=False, rollout=position
                )
            )
        summed = sum_evaluation_calls(item.metadata for item in kept)
        return {
            position: summed[(scenario, evaluation_id, *position)]
            for position in unread
            if (scenario, evaluation_id, *position) in summed
        }

    def status_json(
        self,
        scenario: str,
        evaluations: Sequence[StoredEvaluation],
        *,
        score_levels: bool = False,
        include_task_digests: bool = False,
    ) -> list[dict[str, object]]:
        """Each of ``evaluations`` as the status routes answer it: ``StoredEvaluation.to_json`` and its
        ``progress`` (``evaluation_progress``), null without rollouts or a dedicated server request. It reads the rollouts
        of these evaluations only, not those of the scenario's other evaluations, and not those of an ended
        evaluation whose progress, or lack of rollouts, ``ended_progress`` or the evaluation store keeps
        (``EvaluationStore.keep_ended_progress``). ``include_task_digests`` passes to ``StoredEvaluation.to_json``:
        when it is true, the request of each evaluation that pinned its task files has ``task_digests``."""
        return [
            view
            for view, saved in self.status_views(
                scenario, evaluations, score_levels=score_levels, include_task_digests=include_task_digests
            )
        ]

    def status_views(
        self,
        scenario: str,
        evaluations: Sequence[StoredEvaluation],
        *,
        score_levels: bool = False,
        include_task_digests: bool = False,
    ) -> Iterator[tuple[dict[str, object], bool]]:
        """Yield each status and whether that view used saved progress, so only settled summaries enter the cache."""
        now = time.time()
        cached = [self.ended_progress.read(scenario, stored) for stored in evaluations]
        unread = [
            stored.evaluation_id
            for stored, entry in zip(evaluations, cached, strict=True)
            if stored.finished_at is not None and (entry is None or not entry.saved)
        ]
        stored_progress: dict[str, tuple[float, dict[str, JsonValue] | None]] = {}
        if unread:
            try:
                with self.source.evaluation_store(scenario) as store:
                    stored_progress = store.ended_progress(unread)
            except (InternalError, ServiceUnavailableError, OSError):
                if any(
                    stored.finished_at is not None and entry is None
                    for stored, entry in zip(evaluations, cached, strict=True)
                ):
                    raise
        for stored, entry in zip(evaluations, cached, strict=True):
            # An evaluation that an older Reef stopped has no stored reason (``evaluation_stop_reason``).
            status = {
                **stored.to_json(include_task_digests=include_task_digests),
                "stop_reason": evaluation_stop_reason(stored),
            }
            if stored.evaluation_id in stored_progress:
                finished_at, progress = stored_progress[stored.evaluation_id]
                if stored.finished_at != finished_at:
                    # The queue and the stored progress now describe a later attempt.
                    yield {**status, "progress": None}, False
                    continue
                if progress is not None and not stored.request.task_names and progress.get("total") == 0:
                    # Earlier versions counted an absent task plan as zero planned rollouts.
                    total = sum(cast(int, progress.get(key, 0)) for key in ("ended", "cancelled"))
                    if stored.result is not None:
                        total = len(stored.result.scores.tasks) * stored.result.scores.count
                    scored = cast(int, progress["scored"])
                    total = max(total, scored)
                    progress = {**progress, "total": total, "scored_share": scored / total if total else None}
                    levels = progress.get("score_levels")
                    if isinstance(levels, dict):
                        progress["score_levels"] = {**levels, "pending": 0}
                if progress is not None and "trial_end_known" not in progress:
                    # Progress that an older Reef kept has no trial-end counts: none of its rollouts has a known end.
                    unknown: dict[str, JsonValue] = {"trial_end_known": 0, "timed_out": 0, "truncated": 0}
                    progress = {
                        **unknown,
                        **progress,
                        "benchmarks": [
                            {**unknown, **cast(dict[str, JsonValue], row)}
                            for row in cast(list[JsonValue], progress["benchmarks"])
                        ],
                    }
                if progress is not None and "failed_by_cause" not in progress:
                    # Progress that an older Reef kept did not count causes. Its rollouts can still name theirs, so a
                    # count of each as a harness error could disagree with them: the counts are unknown.
                    rows = [progress, *cast(list[dict[str, JsonValue]], progress["benchmarks"])]
                    with_causes: list[dict[str, JsonValue]] = [
                        {
                            **row,
                            "failed_by_cause": None,
                            "scored_share": (
                                cast(int, row["scored"]) / cast(int, row["total"]) if row["total"] else None
                            ),
                        }
                        for row in rows
                    ]
                    progress = {**with_causes[0], "benchmarks": cast(list[JsonValue], with_causes[1:])}
                if progress is not None and "ended_scored_share" not in progress:
                    shares = [with_ended_scored_share(row) for row in (progress, *progress_benchmarks(progress))]
                    progress = {**shares[0], "benchmarks": cast(list[JsonValue], shares[1:])}
                collection = stored.request.collection
                if progress is not None and collection is not None and collection.average == "benchmark":
                    # Older progress averaged only the benchmarks with scores. Their separate means survived retention.
                    benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                    progress = {
                        **progress,
                        "mean_score": mean_benchmark_score(
                            cast(float | None, row["mean_score"]) for row in benchmarks
                        ),
                    }
                entry = ProgressEntry(progress, saved=True)
                self.ended_progress.add(scenario, stored.evaluation_id, finished_at, entry)
            elif entry is not None:
                progress = entry.progress
            elif stored.finished_at is None:
                progress = self.work.running_progress(scenario, stored, now)
            else:
                self.work.forget_rollouts(stored.evaluation_id, scenario)
                items = self.rollouts(stored.evaluation_id, scenario, payload=False)
                progress = self.work.progress(stored, items, now)
                current = self.get(scenario, stored.evaluation_id)
                if current is None or current.finished_at != stored.finished_at:
                    yield {**status, "progress": None}, False
                    continue
                if all(rollout_ended(item) for item in items):
                    self.ended_progress.add(
                        scenario, stored.evaluation_id, stored.finished_at, ProgressEntry(progress, saved=False)
                    )
            if progress is not None and not score_levels:
                benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                progress = {key: value for key, value in progress.items() if key != "score_levels"}
                progress["benchmarks"] = [
                    {key: value for key, value in benchmark.items() if key != "score_levels"}
                    for benchmark in benchmarks
                ]
            view = {**status, "progress": progress}
            yield view, entry is not None and entry.saved

    def page_json(
        self,
        scenario: str,
        *,
        limit: int,
        state: EvaluationState | None = None,
        before: EvaluationPosition | None = None,
        summary: bool = False,
    ) -> tuple[list[dict[str, object]], EvaluationPosition | None]:
        """At most ``limit`` evaluations of ``scenario`` in ``state`` and after ``before``, newest first, and the
        ``before`` of the next page: None after the last one. Each is its ``summaries_json`` with ``summary``, else its
        ``status_json``. An evaluation that leaves ``state`` during the read is not in the page."""
        with self.source.evaluation_store(scenario) as store:
            keys = store.newest_keys(limit=limit, state=state, before=before)
            read = () if summary else store.read_for_list([key.evaluation_id for key in keys])
        if summary:
            views = self.summaries_json(scenario, keys)
        else:
            by_id = {stored.evaluation_id: stored for stored in read}
            views = self.status_json(
                scenario, [by_id[key.evaluation_id] for key in keys if key.evaluation_id in by_id]
            )
        return [view for view in views if state in (None, view["state"])], next_position(keys, limit)

    def summaries_json(self, scenario: str, keys: Sequence[EvaluationKey] | None = None) -> list[dict[str, object]]:
        """The evaluations ``keys`` of ``scenario``, by default its 50 newest, each as its ``evaluation_summary`` with
        its ``progress`` and its ``start_id``: the ID of the start that made it, null for a start without an ID.

        The summary of an ended evaluation does not change until a retry or a resume gives it a new
        ``finished_at``. ``ended_summaries`` keeps it under ``(scenario, evaluation_id, finished_at)``, once
        ``ended_progress`` holds its saved progress, for at most ``ENDED_PROGRESS_ENTRIES`` evaluations in the order of
        their last use. So a list reads and parses the request and the result of an ended evaluation once.
        """
        if keys is None:
            with self.source.evaluation_store(scenario) as store:
                keys = store.newest_keys()
        kept: dict[str, dict[str, object]] = {}
        with self.ended_summaries_lock:
            for listed in keys:
                if listed.finished_at is None:
                    continue
                key = (scenario, listed.evaluation_id, listed.finished_at)
                if key in self.ended_summaries:
                    kept[listed.evaluation_id] = self.ended_summaries[key]
                    self.ended_summaries.move_to_end(key)
        unread = [listed.evaluation_id for listed in keys if listed.evaluation_id not in kept]
        if unread:
            with self.source.evaluation_store(scenario) as store:
                read = store.read_for_list(unread)
                start_ids = store.start_ids(unread) if isinstance(store, KeyedEvaluationStore) else {}
            for stored, (view, saved) in zip(read, self.status_views(scenario, read), strict=True):
                summary = {**evaluation_summary(view), "start_id": start_ids.get(stored.evaluation_id)}
                kept[stored.evaluation_id] = summary
                if stored.finished_at is not None and saved:
                    with self.ended_summaries_lock:
                        self.ended_summaries[(scenario, stored.evaluation_id, stored.finished_at)] = summary
                        if len(self.ended_summaries) > ENDED_PROGRESS_ENTRIES:
                            self.ended_summaries.popitem(last=False)
        # An evaluation that was deleted between the two reads is not listed.
        return [dict(kept[listed.evaluation_id]) for listed in keys if listed.evaluation_id in kept]

    def newest(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario``, newest first."""
        with self.source.evaluation_store(scenario) as store:
            return store.newest(limit=limit)


__all__ = [
    "EvaluationReads",
    "next_position",
]
