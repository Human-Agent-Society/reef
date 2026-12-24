"""A scenario stores once which component owns the commits and the stores that name none (``TrainerStores``)."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.core.errors import ScenarioDeletedError
from reef.core.trainer_stores import TrainerStores
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def open_storage(request, tmp_path):
    """Open storages over one location; memory storage keeps its values for its own lifetime only."""
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        return lambda: PostgresScenarioStorage(url, tmp_path, schema=schema)
    if request.param == "sqlite":
        return lambda: SQLiteScenarioStorage(tmp_path)
    memory = SQLiteScenarioStorage(None)
    return lambda: memory


def test_the_first_value_stays_through_a_reopen_and_each_change_of_the_settings(open_storage) -> None:
    storage = open_storage()
    storage.open("math").close()
    assert storage.read_trainer_stores("math") is None
    first = TrainerStores("harness")
    assert storage.keep_trainer_stores("math", first) == first
    assert open_storage().keep_trainer_stores("math", TrainerStores("weights", "weights")) == first
    # The settings are replaced as a whole, and rolled back the same way.
    for settings in (ScenarioSettings(owner="acme"), ScenarioSettings()):
        storage.write_settings("math", settings)
        assert open_storage().read_settings("math") == settings
        assert open_storage().read_trainer_stores("math") == first
    assert storage.read_trainer_stores("code") is None


def test_a_read_of_an_unknown_scenario_creates_nothing(open_storage) -> None:
    storage = open_storage()
    assert storage.read_trainer_stores("math") is None
    assert storage.archive("math") == ()


def test_an_archived_scenario_keeps_no_value(open_storage) -> None:
    with closing(open_storage()) as storage:
        storage.open("math").close()
        storage.keep_trainer_stores("math", TrainerStores("harness"))
        storage.archive("math")
        assert storage.read_trainer_stores("math") is None
        with pytest.raises(ScenarioDeletedError):
            storage.keep_trainer_stores("math", TrainerStores("weights"))


def test_the_owner_has_its_own_key_and_every_other_component_its_name() -> None:
    assert [TrainerStores("harness").key_of(name) for name in ("harness", "weights")] == ["", "weights"]
    assert [TrainerStores(None).key_of(name) for name in ("harness", "weights")] == ["harness", "weights"]
    assert TrainerStores("weights", "weights").key_of("weights") == "weights"
    for owner, key in (("", ""), ("weights", "harness"), (None, "weights")):
        with pytest.raises(ValueError):
            TrainerStores(owner, key)
