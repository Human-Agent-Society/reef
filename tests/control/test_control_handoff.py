"""A control instance that was paused beyond its lease, beside the one that took over."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.storage.scenario.store import CommitWriterError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.store import coordination_on
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.polling import wait_until
from tests.support.runtime_stubs import harness_live_objects
from tests.support.step_jobs import StepJobs, train_body


def active(dispatcher: Dispatcher) -> str:
    (status,) = dispatcher.lifecycle.registry.require("math").artifact_status().values()
    assert status["active"] is not None
    return status["active"]


@pytest.mark.integration
def test_a_paused_control_cannot_change_what_the_next_one_serves(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "initial").mkdir()
    (tmp_path / "initial" / "model.txt").write_text("initial", encoding="utf-8")
    artifacts = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def start() -> Dispatcher:
        return assemble_dispatcher(
            artifacts,
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=coordination_on(SQLiteCoordinationDatabase(tmp_path)),
            live=harness_live_objects(StepJobs(tmp_path / "candidates")),
        ).start()

    paused = start()
    following = None
    try:
        paused.lifecycle.create_scenario("math")
        first = active(paused)
        paused.records.accept_request("math", train_body(), request_id="request-1")
        # A job commits its submission, its checkpoint and its end.
        wait_until(lambda: paused.lifecycle.registry.require("math").commit_number == 3)
        newest = active(paused)
        assert newest != first
        # The pause: no renewal runs, and the next instance finds an expired lease.
        publisher = paused.lifecycle.publisher
        assert publisher is not None
        monkeypatch.setattr(publisher, "run_once", lambda now=None: True)
        lease = paused.coordination.control_lease
        assert lease.release(publisher.instance_id)
        following = start()
        assert active(following) == newest

        with pytest.raises(CommitWriterError):
            paused.serving.activate("math", first)
        assert active(following) == newest
        following.serving.activate("math", first)
        assert active(following) == first
        # The paused instance cannot load the scenario again either.
        with pytest.raises(CommitWriterError):
            paused.lifecycle.registry.reload("math")
        following.serving.activate("math", newest)
        assert active(following) == newest
    finally:
        if following is not None:
            following.close()
        paused.close()
