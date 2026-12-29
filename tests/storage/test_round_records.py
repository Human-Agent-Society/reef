"""The records of a recipe run's rounds on every durable storage, through the queue and the round loop (RFC #2370)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from tests.support.recipe_sources import tar_gz

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.recipe_rounds import read_recipe_run, read_round_output
from reef.control.recipe.rounds.loop import MAX_ATTEMPTS, RoundLoop
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.live_objects import LiveObjects
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundOutput, RoundTrialResult
from reef.execution.sandbox.round_output import HiddenValues, read_output_end
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.store import coordination_on
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

RECIPE = {
    "recipe.yml": b'schema: reef.recipe/1\nname: demo\nversion: "1"\nsrc: {entry: src/run.sh, timeout_sec: 600}\n',
    "environment/Dockerfile": b"FROM python:3.12-slim\n",
    "src/run.sh": b"#!/bin/bash\n",
}
#: Each control character, a line separator, a character beyond the BMP, and a byte that is not UTF-8.
PRINTED = b"start " + bytes(range(32)) + b"\x7f\xff" + "\u2028\U0001f41f".encode() + b" end"


@pytest.fixture(params=["sqlite", "postgres"])
def dispatcher(request, tmp_path: Path):
    """A dispatcher whose scenarios and work queues are in one database of each kind. Its own loop runs no round."""
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(tmp_path / "task-files"))
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        storage = PostgresScenarioStorage(url, tmp_path / "records", schema=schema, data=data)
        database = PostgresCoordinationDatabase(url, schema=schema)
    else:
        storage = SQLiteScenarioStorage(tmp_path / "records", data=data)
        database = SQLiteCoordinationDatabase(tmp_path / "coordination")
    opened = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(data_store=data),
        scenario_storage=storage,
        coordination=coordination_on(database, lease_seconds=60.0),
    ).start()
    with closing(opened):
        opened.lifecycle.round_loop.stop()
        yield opened


def test_control_characters_of_an_output_and_an_error_are_stored_and_read_as_they_are(dispatcher, tmp_path) -> None:
    data = tar_gz(RECIPE)
    sources = DirectorySources(tmp_path / "sources")
    sources.put(source_digest(data), data)
    registry, queue = dispatcher.lifecycle.registry, dispatcher.coordination.work_queue
    registry.get_or_create("s")
    with registry.lock_for("s"):
        run = scenario_recipe_runs(registry.require("s")).start(source_digest(data), "weights", {}, name="demo")
    loop = RoundLoop(registry, queue, sources, dispatcher.serving)
    (tmp_path / "printed").write_bytes(PRINTED)
    printed = read_output_end(tmp_path / "printed", HiddenValues())
    assert printed is not None and "\x00\x01" in printed.text
    output, error = RoundOutput(printed, printed), f"src failed: src exited 1: {printed.text}"

    for _ in range(MAX_ATTEMPTS):
        loop.step_scenario("s")
        item = queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        result = RoundTrialResult(error, output=output)
        queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
        assert RoundTrialResult.from_json(queue.read(RECIPE_ROUNDS_QUEUE, item.id).result) == result
    loop.step_scenario("s")

    access = dispatcher.lifecycle.access
    answer = read_recipe_run(access, queue, "s", run.run_id)
    assert answer["state"] == "failed" and answer["reason"].endswith(error)
    (record,) = answer["rounds"]
    assert record["stage"] == "decided" and [entry["error"] for entry in record["attempts"]] == [error] * MAX_ATTEMPTS
    for attempt in range(1, MAX_ATTEMPTS + 1):
        stored = read_round_output(access, "s", run.run_id, 0, attempt)
        assert stored == {"round": 0, "attempt": attempt, **output.document()}
