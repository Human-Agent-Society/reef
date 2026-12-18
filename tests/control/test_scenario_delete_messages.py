"""The messages of the ``scenario_deletes`` queue keep the JSON that the code stored before them."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.control.workers.scenario_deletes import (
    DELETE_KIND,
    DELETES_QUEUE,
    SCENARIO_DELETES_CONTRACT,
    ScenarioCleanupResult,
    request_cleanup,
)
from reef.core.messages import EmptyMessage, MessageError
from reef.core.work import scenario
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result", "stored"),
    [
        (ScenarioCleanupResult(False), {"deleted": False}),
        (ScenarioCleanupResult(True, ("archive://math",)), {"deleted": True, "archived": ["archive://math"]}),
        (ScenarioCleanupResult(True, ()), {"deleted": True, "archived": []}),
    ],
)
def test_a_cleanup_result_gives_the_json_that_the_cleanup_stored(result: ScenarioCleanupResult, stored: dict) -> None:
    assert result.to_json() == stored
    item = WorkItem(
        DELETES_QUEUE, "scenario:math:1", "math", DELETE_KIND, {}, state="finished", ended_at=1.0, result=stored
    )
    assert SCENARIO_DELETES_CONTRACT.work_kind(DELETE_KIND).result_of(item) == result


@pytest.mark.unit
def test_a_malformed_cleanup_result_is_refused() -> None:
    with pytest.raises(MessageError, match="deleted must be true or false"):
        ScenarioCleanupResult.from_json({})
    with pytest.raises(MessageError, match="archived must be a list of non-empty strings"):
        ScenarioCleanupResult.from_json({"deleted": True})
    with pytest.raises(MessageError, match="exactly when the scenario was deleted"):
        ScenarioCleanupResult(False, ())


def test_a_cleanup_item_has_the_empty_payload() -> None:
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        request_cleanup(queue, "math")
        (item,) = queue.items(DELETES_QUEUE)
        assert item.id.startswith("scenario:math:") and (item.serial_key, dict(item.payload)) == ("scenario:math", {})
        assert SCENARIO_DELETES_CONTRACT.work_kind(DELETE_KIND).payload_of(item) == EmptyMessage()


@pytest.mark.unit
def test_control_and_data_share_the_cleanup_contract_and_ordering_key() -> None:
    assert SCENARIO_DELETES_CONTRACT is scenario.SCENARIO_DELETES_CONTRACT
    assert ScenarioCleanupResult is scenario.ScenarioCleanupResult
    assert scenario.cleanup_key("math") == "scenario:math"
    with pytest.raises(MessageError, match="deleted must be true or false"):
        ScenarioCleanupResult(1, ())
    with pytest.raises(MessageError, match="archived must be a list"):
        ScenarioCleanupResult(True, (1,))
