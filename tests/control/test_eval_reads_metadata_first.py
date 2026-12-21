"""Verifier trajectory reads select files by metadata before loading their content."""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from tests.support.rollout_worker import rollout

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.queue import WorkItem
from reef.storage.data.items import StoredItem
from reef.storage.data.store import DataStore


def trajectory(sequence: int, name: str, attempt: int, *, task_index: int = 2, repeat: int = 1) -> StoredItem:
    location = {
        "evaluation_id": "e1",
        "task_index": task_index,
        "repeat": repeat,
        "attempt": attempt,
        "index": 0,
        "name": name,
    }
    return StoredItem(sequence, "owner", f"s/{name}", {"kind": "trajectory", "evaluation": location}, "0" * 64)


def verifier_names(data: MagicMock, page: list[StoredItem]) -> list[str]:
    def _query(owner: str, *, kind: str | None, after: int, content: bool, **kwargs: object) -> tuple[StoredItem, ...]:
        if kind != "trajectory":
            return ()
        assert owner == "owner"
        assert content is False
        return tuple(item for item in page if item.sequence > after)

    data.query.side_effect = _query
    dispatcher = MagicMock(spec=Dispatcher)
    dispatcher.data_store = data
    dispatcher.scenario_owner.return_value = "owner"
    value = rollout(repeat=1)
    dispatcher.queue = MagicMock()
    dispatcher.queue.read.return_value = WorkItem(
        EVALUATIONS_QUEUE, value.item_id(), value.scenario, EVALUATION_ROLLOUT_KIND, value.to_json()
    )
    reads = EvaluationReads(dispatcher, EvaluationResults(dispatcher))
    views = reads.trajectories_json(
        value.scenario, value.evaluation_id, value.task_index, value.repeat, caller="verifier"
    )
    assert views is not None
    return [view["extra"]["reef"]["evaluation"]["file"] for view in views]


@pytest.mark.parametrize("matches", [True, False], ids=["matching-files", "no-match"])
def test_verifier_loads_only_matching_files(matches: bool) -> None:
    data = MagicMock(spec=DataStore)
    first = trajectory(3, "first", 1)
    second = trajectory(2, "second", 2)
    page = [trajectory(1, "other-task", 1, task_index=0), trajectory(4, "other-repeat", 1, repeat=0)]
    if matches:
        page[1:1] = [second, first]
    data.read_many.return_value = [replace(item, content={"steps": []}) for item in (first, second)]

    names = verifier_names(data, page)
    if matches:
        data.read_many.assert_called_once_with("owner", ["s/first", "s/second"])
        assert names == ["first", "second"]
    else:
        data.read_many.assert_not_called()
        assert names == []


def test_verifier_rechecks_metadata_and_order_after_loading_content() -> None:
    data = MagicMock(spec=DataStore)
    removed = trajectory(2, "removed", 1)
    malformed = trajectory(3, "malformed", 2)
    first = trajectory(4, "first", 3)
    second = trajectory(5, "second", 4)
    corrupt = replace(removed, sequence=1, item_id="s/corrupt", metadata={"kind": "trajectory", "evaluation": {}})
    page = [corrupt, removed, malformed, first, second]
    data.read_many.return_value = [
        replace(removed, metadata={"kind": "trajectory"}, content={}),
        replace(malformed, metadata={"kind": "trajectory", "evaluation": {}}, content={}),
        replace(trajectory(4, "first", 4), content={}),
        replace(trajectory(5, "second", 1), content={}),
    ]

    assert verifier_names(data, page) == ["second", "first"]
    data.read_many.assert_called_once_with("owner", ["s/removed", "s/malformed", "s/first", "s/second"])
