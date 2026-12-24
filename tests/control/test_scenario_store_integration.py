"""Scenario lifecycle uses the injected store contract without local path access."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.trainer import Trainer
from reef.control.trainers.trainer_data import TrainerData
from reef.core.errors import ScenarioDeletedError
from reef.core.work.scenario import DELETES_QUEUE
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.base import NoSamples
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskFileStore, TaskStorage
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationStore
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.records import RecordRetention, RecordStore
from reef.storage.scenario.samples import TrainingState
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.types.results import TrainingCommit


class OpaqueStore(ScenarioStore):
    """Delegate storage while exposing no SQLite paths or commit-history attribute."""

    def __init__(self, scenario: str, inner: ScenarioStore, events: list[tuple[str, str]], *, fail_recovery: bool):
        self.scenario = scenario
        self._inner = inner
        self._events = events
        self._fail_recovery = fail_recovery
        self.close_count = 0

    @property
    def records(self) -> RecordStore:
        return self._inner.records

    @property
    def durable(self) -> bool:
        return self._inner.durable

    @property
    def tasks(self) -> TaskStorage:
        return self._inner.tasks

    @property
    def training_state(self) -> TrainingState:
        return self._inner.training_state

    @property
    def evaluations(self) -> EvaluationStore:
        return self._inner.evaluations

    def history(self) -> tuple[CommitRecord, ...]:
        return self._inner.history()

    def training_run_position(self) -> tuple[int, int]:
        return self._inner.training_run_position()

    def observe(self, observer: CommitObserver) -> None:
        self._inner.observe(observer)

    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        self._events.append(("commit", self.scenario))
        return self._inner.append_commit(expected_commit_number=expected_commit_number, commit=commit)

    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        self._events.append(("recover", self.scenario))
        if self._fail_recovery:
            raise RuntimeError("injected recovery failure")
        return self._inner.recover(checkpoint=checkpoint)

    def close(self) -> None:
        self.close_count += 1
        self._events.append(("close", self.scenario))
        self._inner.close()


class OpaqueStorage(ScenarioStorage):
    """The adapter owns its directory; Dispatcher sees only domain operations."""

    def __init__(self, directory: Path, *, fail_recovery: bool = False, data: DataStore | None = None):
        self._inner: ScenarioStorage = SQLiteScenarioStorage(directory, data=data)
        self._fail_recovery = fail_recovery
        self.sessions: list[OpaqueStore] = []
        self.events: list[tuple[str, str]] = []
        self.close_count = 0

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, directory: Path, task_files: TaskFileStore, data: DataStore | None = None
    ) -> OpaqueStorage:
        return cls(directory, data=data)

    @property
    def durable(self) -> bool:
        return self._inner.durable

    def read_settings(self, scenario: str) -> ScenarioSettings:
        return self._inner.read_settings(scenario)

    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        self.events.append(("write_settings", scenario))
        self._inner.write_settings(scenario, settings)

    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        return self._inner.advance_owner_change(scenario, expected)

    def open(self, scenario: str) -> ScenarioStore:
        store = OpaqueStore(scenario, self._inner.open(scenario), self.events, fail_recovery=self._fail_recovery)
        self.sessions.append(store)
        return store

    def archive(self, scenario: str) -> tuple[str, ...]:
        self.events.append(("archive", scenario))
        self._inner.archive(scenario)
        return (f"archive://{scenario}",)

    def close(self) -> None:
        self.close_count += 1
        self.events.append(("close_storage", ""))
        self._inner.close()


class IncompleteRecords(RecordStore):
    def close(self) -> None:
        pass


class IncompleteStore(ScenarioStore):
    def close(self) -> None:
        pass


class IncompleteStorage(ScenarioStorage):
    def close(self) -> None:
        pass


@pytest.mark.parametrize("implementation", (IncompleteRecords, IncompleteStore, IncompleteStorage))
def test_incomplete_storage_subclasses_cannot_be_instantiated(implementation: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        implementation()


def test_sqlite_implementations_inherit_storage_bases(tmp_path: Path) -> None:
    with closing(SQLiteScenarioStorage(tmp_path)) as factory, closing(factory.open("math")) as store:
        assert isinstance(factory, ScenarioStorage)
        assert isinstance(store, ScenarioStore)
        assert isinstance(store.records, RecordStore)


def backend_factory(tmp_path: Path):
    return InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")


def trace(record_id: str, scenario: str = "math") -> AgentRecord:
    return AgentRecord.create(
        agent_record_id=record_id,
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"text": record_id},
    )


def test_injected_store_commits_reads_history_and_recovers(tmp_path: Path) -> None:
    repository_factory = backend_factory(tmp_path)
    directory = tmp_path / "private-store"
    factory = OpaqueStorage(directory)
    dispatcher = assemble_dispatcher(
        repository_factory, scenario_storage=factory, coordination=memory_coordination()
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        assert scenario is not None
        assert scenario.store is factory.sessions[0]
        assert scenario.store.durable
        scenario.records.append(trace("first"))
        scenario.training_commits.commit(TrainingCommit(state={}))
        assert scenario.commit_number == 1
        assert ("commit", "math") in factory.events
        assert [row["commit_number"] for row in dispatcher.records.read_commits("math")["commits"]] == [1]
        stored = dispatcher.records.read_record("math", "first")
        assert stored is not None
        assert stored["payload"] == {"text": "first"}
        assert dispatcher.records.read_records("math")["records"][0]["agent_record_id"] == "first"
        assert scenario.store.training_run_position() == (0, 1)
    finally:
        dispatcher.close()
        dispatcher.close()
    assert factory.sessions[0].close_count == 1
    assert factory.close_count == 1

    reopened_factory = OpaqueStorage(directory)
    reopened = assemble_dispatcher(
        repository_factory, scenario_storage=reopened_factory, coordination=memory_coordination()
    ).start()
    try:
        recovered = reopened.lifecycle.registry.get_or_create("math")
        assert recovered is not None
        assert recovered.commit_number == 1
        assert recovered.records.read("math", "first") is not None
        assert [row["commit_number"] for row in reopened.records.read_commits("math")["commits"]] == [1]
        assert ("recover", "math") in reopened_factory.events
    finally:
        reopened.close()


def test_a_storage_that_only_opens_sessions_closes_the_session_of_each_read_and_append(tmp_path: Path) -> None:
    with closing(OpaqueStorage(tmp_path)) as storage:
        assert storage.append_record(trace("first")).inserted
        assert not storage.append_record(trace("first")).inserted
        with storage.task_reads("math") as reads:
            assert reads.open("tasks").state_documents() == {}
            assert storage.sessions[-1].close_count == 0
        assert [session.close_count for session in storage.sessions] == [1, 1, 1]
        storage.archive("math")
        with pytest.raises(ScenarioDeletedError):
            storage.append_record(trace("second"))


def test_injected_storage_keeps_records_in_the_data_store_that_retention_prunes(tmp_path: Path) -> None:
    data = SQLiteDataStore(tmp_path / "data", LocalTaskFileStore(None))
    factory = OpaqueStorage(tmp_path / "private-store", data=data)
    dispatcher = assemble_dispatcher(
        backend_factory(tmp_path),
        live=LiveObjects(data_store=data),
        scenario_storage=factory,
        coordination=memory_coordination(),
    ).start()
    try:
        math = dispatcher.lifecycle.registry.get_or_create("math")
        code = dispatcher.lifecycle.registry.get_or_create("code")
        assert math is not None and code is not None
        dispatcher.serving.set_served("math", {})
        assert ("write_settings", "math") in factory.events
        assert factory.read_settings("math") == ScenarioSettings(serves=False)
        math.records.append(trace("first"))
        code.records.append(trace("other", "code"))
        retention = RecordRetention(max_bytes=1)
        assert dispatcher.lifecycle.prune_record_archives(retention) == 2
        assert dispatcher.records.read_record("math", "first") is None
        assert dispatcher.records.read_record("code", "other") is None

        math.records.append(trace("archived"))
        dispatcher.lifecycle.delete_scenario("math")
        dispatcher.lifecycle.sweeper.sweep()
        (cleanup,) = dispatcher.coordination.work_queue.items(DELETES_QUEUE, scenario="math")
        assert cleanup.result == {"deleted": True, "archived": ["archive://math"]}
        assert factory.read_settings("math") == ScenarioSettings()
        assert factory.events.index(("close", "math")) < factory.events.index(("archive", "math"))
        assert dispatcher.lifecycle.prune_record_archives(retention) == 1
        code.records.append(trace("survivor", "code"))
        with pytest.raises(ScenarioDeletedError):
            dispatcher.lifecycle.registry.get_or_create("math")
        assert dispatcher.records.read_record("code", "survivor") is not None
    finally:
        dispatcher.close()
    assert all(session.close_count == 1 for session in factory.sessions)
    assert factory.events[-1] == ("close_storage", "")


@pytest.mark.parametrize("failure_point", ("recovery", "trainers"))
def test_failed_construction_closes_injected_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    def fail_trainers(*args: object, **kwargs: object) -> NoSamples:
        raise RuntimeError("injected trainers failure")

    if failure_point == "trainers":
        monkeypatch.setattr(NoSamples, "from_config", fail_trainers)
    factory = OpaqueStorage(tmp_path / "private-store", fail_recovery=failure_point == "recovery")
    dispatcher = assemble_dispatcher(
        backend_factory(tmp_path),
        scenario_storage=factory,
        coordination=memory_coordination(),
    ).start()
    try:
        with pytest.raises(RuntimeError, match=f"injected {failure_point} failure"):
            dispatcher.lifecycle.registry.get_or_create("math")
        assert dispatcher.lifecycle.registry.get_optional("math") is None
        assert len(factory.sessions) == 1
        assert factory.sessions[0].close_count == 1
    finally:
        dispatcher.close()
    assert factory.close_count == 1


@pytest.mark.parametrize("failure_point", ("binding", "replay"))
def test_failed_reload_closes_new_trainer_and_session(tmp_path: Path, monkeypatch, failure_point: str) -> None:
    storage = OpaqueStorage(tmp_path / "private-store")
    dispatcher = assemble_dispatcher(
        backend_factory(tmp_path), scenario_storage=storage, coordination=memory_coordination()
    ).start()
    closed_trainers: list[Trainer] = []
    original_close = Trainer.close

    def track_close(trainer: Trainer) -> None:
        closed_trainers.append(trainer)
        original_close(trainer)

    def fail_restore(*args, **kwargs):
        raise RuntimeError(f"injected {failure_point} failure")

    try:
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        current.training_commits.commit(TrainingCommit(state={}))
        with monkeypatch.context() as patch:
            patch.setattr(Trainer, "close", track_close)
            if failure_point == "binding":
                patch.setattr(Recipe, "activation_rule", fail_restore)
            else:
                patch.setattr(TrainerData, "restore_consumed_records", fail_restore)
            with pytest.raises(RuntimeError, match=f"injected {failure_point} failure"):
                dispatcher.lifecycle.registry.reload("math")
        assert dispatcher.lifecycle.registry.get_or_create("math") is current
        assert len(closed_trainers) == 1
        assert closed_trainers[0] is not current.trainer
        assert [session.close_count for session in storage.sessions] == [0, 1]
    finally:
        dispatcher.close()
    assert [session.close_count for session in storage.sessions] == [1, 1]
    assert storage.close_count == 1


def test_trainer_teardown_failure_still_closes_store_and_storage(tmp_path: Path, monkeypatch) -> None:
    factory = OpaqueStorage(tmp_path / "private-store")
    dispatcher = assemble_dispatcher(
        backend_factory(tmp_path), scenario_storage=factory, coordination=memory_coordination()
    ).start()
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    assert scenario is not None
    original_close = scenario.trainer.close

    def fail_close() -> None:
        original_close()
        factory.events.append(("close_trainer", "math"))
        raise RuntimeError("injected trainer close failure")

    monkeypatch.setattr(scenario.trainer, "close", fail_close)
    with pytest.raises(RuntimeError, match="injected trainer close failure"):
        dispatcher.close()
    dispatcher.close()
    scenario.close()
    assert factory.sessions[0].close_count == 1
    assert factory.close_count == 1
    assert factory.events[-3:] == [("close_trainer", "math"), ("close", "math"), ("close_storage", "")]
