"""A database that still stores the recipe of a scenario does not open, and stays as it is for the earlier Reef."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.protocol.base import ReefError
from reef.storage.scenario.store import ScenarioSettings, StoredRecipeError
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS

CURRENT_VERSION = SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)
#: The rows that an earlier Reef wrote beside a mounted recipe, by setting name.
OTHER_ROWS = {"samples_config": '{"weights": {"window": 2}}', "activation_from_recipe": "true"}
ALL_ROWS = "SELECT name, value_json FROM {prefix}scenario_setting ORDER BY name, value_json"


def add_row(durable, name: str, value: str, *, like: str) -> None:
    """Give the setting ``name`` with ``value`` to each scenario that has a setting whose value has ``like``."""
    durable.execute(
        f"INSERT INTO {{prefix}}scenario_setting ({{scope}}name, value_json) "
        f"SELECT {{scope}}'{name}', '{value}' FROM {{prefix}}scenario_setting WHERE value_json LIKE '%{like}%'"
    )


def open_as_a_service(durable, scenarios):
    """Open the storage and check the ``scenarios`` of the deployment, as the assembly does; return it open."""
    storage = durable.open()
    try:
        storage.refuse_stored_recipes(scenarios)
        for scenario in scenarios:
            storage.read_settings(scenario)
    except BaseException:
        storage.close()
        raise
    return storage


@pytest.mark.parametrize("version", [SCENARIO_FIRST_VERSION, CURRENT_VERSION - 1, CURRENT_VERSION])
def test_a_database_with_stored_recipes_is_refused_with_every_name_and_does_not_change(durable, version):
    with closing(durable.open()) as storage:
        for name in ("math", "code", "plain"):
            storage.write_settings(name, ScenarioSettings(owner=f"owner-of-{name}"))
    for name in ("math", "code"):
        add_row(durable, "recipe", '{"implementation": "example:Recipe"}', like=f"owner-of-{name}")
    durable.set_version(version)
    before = durable.execute(ALL_ROWS)

    for _ in range(2):
        with pytest.raises(StoredRecipeError, match="Start the earlier Reef, remove the recipe") as refused:
            open_as_a_service(durable, ("code", "math", "plain"))
        assert refused.value.names == ("code", "math") and isinstance(refused.value, ReefError)
    assert durable.execute(ALL_ROWS) == before
    if version != SCENARIO_FIRST_VERSION or durable.postgres is not None:
        assert durable.versions() == {version}, "the earlier Reef still opens it"

    # The earlier Reef removed the recipes.
    durable.execute("DELETE FROM {prefix}scenario_setting WHERE name = 'recipe'")
    with closing(open_as_a_service(durable, ("code", "math", "plain"))) as storage:
        assert storage.read_settings("math") == ScenarioSettings(owner="owner-of-math")
    assert durable.versions() == {CURRENT_VERSION}


def test_an_archived_scenario_with_a_recipe_does_not_stop_the_start(durable):
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(owner="owner-of-math"))
    add_row(durable, "recipe", "{}", like="owner-of-math")
    if durable.postgres is not None:
        durable.execute("UPDATE {prefix}record_store SET active_key = NULL")
        with closing(open_as_a_service(durable, ())) as storage:
            assert storage.read_settings("math") == ScenarioSettings()
    else:
        # The deployment does not register a deleted scenario, so its file is not read.
        with closing(durable.open()) as storage:
            storage.refuse_stored_recipes(())


def test_the_other_rows_of_a_removed_recipe_are_ignored_and_go_with_the_next_write(durable):
    kept = ScenarioSettings(owner="owner-of-math", activation={"module": "never"})
    with closing(durable.open()) as storage:
        storage.write_settings("math", kept)
    for name, value in OTHER_ROWS.items():
        add_row(durable, name, value, like="owner-of-math")
    with closing(open_as_a_service(durable, ("math",))) as storage:
        assert storage.read_settings("math") == kept
        storage.write_settings("math", kept)
    names = {name for rows in durable.execute(ALL_ROWS) for name, _ in rows}
    assert not names & set(OTHER_ROWS)


def test_a_database_of_version_23_with_the_older_samples_config_name_opens(durable):
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(owner="owner-of-math"))
    add_row(durable, "record2sample_config", '{"weights": {"window": 2}}', like="owner-of-math")
    durable.set_version(SCENARIO_FIRST_VERSION)
    with closing(open_as_a_service(durable, ("math",))) as storage:
        assert storage.read_settings("math") == ScenarioSettings(owner="owner-of-math")
    assert durable.versions() == {CURRENT_VERSION}
