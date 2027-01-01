"""One inference replica that serves a scenario with a test's engine handler and records its calls."""

from __future__ import annotations

from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.errors import translate_errors
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.app import add_inference_routes
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import StartupStatus
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination

SCENARIO = "reef-sampling"


def replica_client(tmp_path: Path, handler: InferenceHandler) -> tuple[TestClient, SQLiteScenarioStorage]:
    """A client of a replica whose scenario ``SCENARIO`` serves with ``handler``, and the storage of its records."""
    storage = SQLiteScenarioStorage(tmp_path / "records")
    coordination = memory_coordination()
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel(SCENARIO, ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "engine-model"),
        control_lease_number=number,
    )
    cache, engines = ServedModelsCache(coordination.served_models), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, storage, engines)
    app = web.Application(middlewares=[translate_errors])
    add_inference_routes(app, replica)
    return TestClient(TestServer(app)), storage
