"""The messages of the ``scenario_deletes`` queue keep the JSON that the code stored before them."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.control.workers.scenario_deletes import request_cleanup
from reef.core.messages import EmptyMessage
from reef.core.work.scenario import DELETE_KIND, DELETES_QUEUE, SCENARIO_DELETES_CONTRACT, ScenarioCleanupResult
from reef.protocol.base import MessageError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


@pytest.mark.integration
@pytest.mark.parametrize(
    ("result", "stored"),
    [
        (ScenarioCleanupResult(False), {"deleted": False}),
        (ScenarioCleanupResult(True, ("archive://math",)), {"deleted": True, "archived": ["archive://math"]}),
        (ScenarioCleanupResult(True, ()), {"deleted": True, "archived": []}),
    ],
)
def test_repeated_cleanup_requests_store_one_result_on_the_queue(result: ScenarioCleanupResult, stored: dict) -> None:
    contract = SCENARIO_DELETES_CONTRACT.work_kind(DELETE_KIND)
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        request_cleanup(queue, "math")
        request_cleanup(queue, "math")
        item = queue.take(DELETES_QUEUE, "control", [DELETE_KIND])
        assert item is not None and item.id.startswith("scenario:math:")
        assert (item.scenario, item.serial_key, dict(item.payload)) == ("math", "scenario:math", {})
        assert contract.payload_of(item) == EmptyMessage()

        queue.finish(DELETES_QUEUE, item.id, "control", result.to_json(), claim=item)
        (finished,) = queue.items(DELETES_QUEUE)
        assert finished.id == item.id and finished.result == stored
        assert contract.result_of(finished) == result


@pytest.mark.property
def test_a_malformed_cleanup_result_is_refused() -> None:
    for deleted in (True, False):
        for items in (None, (), ("archive://a",), ("archive://a", "archive://b")):
            if deleted == (items is not None):
                result = ScenarioCleanupResult(deleted, items)
                assert ScenarioCleanupResult.from_json(result.to_json()) == result
            else:
                with pytest.raises(MessageError):
                    ScenarioCleanupResult(deleted, items)
    with pytest.raises(MessageError, match="deleted must be true or false"):
        ScenarioCleanupResult.from_json({})
    with pytest.raises(MessageError, match="archived must be a list of non-empty strings"):
        ScenarioCleanupResult.from_json({"deleted": True})
    with pytest.raises(MessageError, match="exactly when the scenario was deleted"):
        ScenarioCleanupResult(False, ())
    with pytest.raises(MessageError, match="deleted must be true or false"):
        ScenarioCleanupResult(1, ())
    with pytest.raises(MessageError, match="archived must be a list"):
        ScenarioCleanupResult(True, (1,))
