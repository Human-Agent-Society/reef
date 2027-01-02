"""The evaluations of every scenario of one owner, in one list."""

from __future__ import annotations

from collections.abc import Collection
from contextlib import AbstractContextManager, suppress

from reef.control.evaluations.reads.reads import EvaluationReads, next_position
from reef.core.errors import ScenarioNotFoundError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import (
    EvaluationKey,
    EvaluationPosition,
    EvaluationSource,
    EvaluationState,
    EvaluationStore,
)
from reef.storage.scenario.store import ScenarioStorage, owner_reads


class StoredEvaluations(EvaluationSource):
    """The evaluations that ``storage`` keeps, read with its capability ``OwnerReads``. It loads no scenario, and a
    deleted one raises ``ScenarioNotFoundError``. ``NotImplementedError`` for a storage without the capability."""

    def __init__(self, storage: ScenarioStorage) -> None:
        self.storage = storage

    def evaluation_store(self, scenario: str) -> AbstractContextManager[EvaluationStore]:
        return owner_reads(self.storage).evaluation_reads(scenario)

    def scenario_owner(self, scenario: str) -> str | None:
        return owner_reads(self.storage).stored_owners((scenario,)).get(scenario)


class OwnerEvaluations:
    """Lists the evaluations of several scenarios, newest first.

    Values: ``storage`` is the deployment's scenario storage, and ``queue`` the work queue that holds the rollouts.
    ``summaries`` makes the rows and keeps those of ended evaluations.

    Purpose: the route of an owner's evaluations makes one for its app. A list loads no scenario, so that it neither
    brings each idle scenario of the owner into memory nor waits for one that commits.
    """

    def __init__(self, storage: ScenarioStorage, queue: WorkQueue) -> None:
        self.storage = storage
        self.summaries = EvaluationReads(StoredEvaluations(storage), queue, None)

    def page_json(
        self,
        scenarios: Collection[str],
        *,
        limit: int,
        state: EvaluationState | None = None,
        before: EvaluationPosition | None = None,
    ) -> tuple[list[dict[str, object]], EvaluationPosition | None]:
        """The page of the merged lists of ``scenarios``, as ``EvaluationReads.page_json`` gives one with ``summary``.
        Each row also has its ``scenario``. A scenario that is deleted during the read has no row.
        ``NotImplementedError`` for a storage without ``OwnerReads``."""
        listed = owner_reads(self.storage).newest_evaluations(scenarios, limit=limit, state=state, before=before)
        by_scenario: dict[str, list[EvaluationKey]] = {}
        for scenario, key in listed:
            by_scenario.setdefault(scenario, []).append(key)
        rows: dict[tuple[str, object], dict[str, object]] = {}
        for scenario, keys in by_scenario.items():
            with suppress(ScenarioNotFoundError):
                for row in self.summaries.summaries_json(scenario, keys):
                    rows[(scenario, row["evaluation_id"])] = {"scenario": scenario, **row}
        page = [rows[found] for scenario, key in listed if (found := (scenario, key.evaluation_id)) in rows]
        return [row for row in page if state in (None, row["state"])], next_position([key for _, key in listed], limit)


__all__ = ["OwnerEvaluations"]
