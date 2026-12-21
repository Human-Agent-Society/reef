"""Scenario settings live in the storage backend, and an upgrade drops the retired model setting."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
import sqlalchemy

from reef.core.errors import ScenarioDeletedError
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.storage.sql.setup import postgres_url

EVALUATION = {"harness": {"name": "terminus-2"}}


def committed(step: int = 1) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=step,
        snapshot=SnapshotRef(f"snapshot:{step}", "base"),
        checkpoint=True,
        algorithm_state={"step": step},
        consumed_ids=frozenset({f"record-{step}"}),
        high_water_sequence=step,
        high_water_offset=step,
        recorded_at=1000.0 + step,
    )


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def open_storage(request, tmp_path):
    """Open storages over one location; memory storage keeps settings for its own lifetime only."""
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        return lambda: PostgresScenarioStorage(url, tmp_path, schema=schema)
    if request.param == "sqlite":
        return lambda: SQLiteScenarioStorage(tmp_path)
    memory = SQLiteScenarioStorage(None)
    return lambda: memory


def test_owner_progress_only_advances_the_matching_step(open_storage):
    with closing(open_storage()) as storage:
        reload = ScenarioSettings(owner="acme", owner_change_step="reload")
        assert storage.advance_owner_change("math", reload) is None
        storage.write_settings("math", reload)
        storage.advance_owner_change("math", reload)
        pending = ScenarioSettings(owner="acme", owner_change_step="copy")
        assert storage.read_settings("math") == pending
        updated = ScenarioSettings(owner="acme", owner_change_step="copy", artifact_evaluation=EVALUATION)
        storage.write_settings("math", updated)
        assert storage.advance_owner_change("math", reload) is None
        other = ScenarioSettings(owner="other", owner_change_step="copy")
        assert storage.advance_owner_change("math", other) is None
        assert storage.read_settings("math") == updated
        storage.advance_owner_change("math", pending)
        assert storage.read_settings("math") == ScenarioSettings(owner="acme", artifact_evaluation=EVALUATION)


def test_settings_default_replace_and_stay_per_scenario(open_storage):
    storage = open_storage()
    assert storage.read_settings("math") == ScenarioSettings()
    settings = ScenarioSettings(
        owner="acme",
        owner_change_step="reload",
        artifact_evaluation=EVALUATION,
        activation={"module": "evaluated", "config": {"min_mean_score": 0.5}},
        serving_config=ServingConfig({"weights": {"temperature": 0.6, "min_replicas": 1}}),
        samples_config={"records": {"window": 2, "steps": [{"keep_score": {"min": 1.0}}]}},
        recipe={
            "implementation": "reef.plugins.samples:WeightTrainingRecipe",
            "config": {"job_parameters": {"marker": "mounted"}},
            "jobs": {"job_samples": 2},
            "activation": {"module": "never"},
        },
    )
    storage.write_settings("math", settings)
    assert open_storage().read_settings("math") == settings
    assert open_storage().read_settings("code") == ScenarioSettings()
    storage.write_settings("math", ScenarioSettings(owner="acme"))
    assert open_storage().read_settings("math") == ScenarioSettings(owner="acme")


def test_replacing_settings_retires_the_old_scenario_training_mode(tmp_path):
    with closing(SQLiteScenarioStorage(tmp_path)) as storage:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
    (database,) = tmp_path.glob("*.sqlite3")
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("INSERT INTO scenario_setting (name, value_json) VALUES ('training_mode', ?)", ('"auto"',))
    with closing(SQLiteScenarioStorage(tmp_path)) as storage:
        settings = storage.read_settings("math")
        assert settings == ScenarioSettings(owner="acme")
        storage.write_settings("math", settings)
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT name FROM scenario_setting").fetchall() == [("owner",)]


def test_opening_a_sqlite_database_moves_the_older_samples_config_name(tmp_path):
    # A Reef before RFC #1918 stored the setting as record2sample_config; a Reef of its expand step wrote both names.
    config = {"records": {"window": 2}}
    SQLiteScenarioStorage(tmp_path).write_settings("math", ScenarioSettings(samples_config=config))
    (database,) = tmp_path.glob("*.sqlite3")
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("UPDATE scenario_setting SET name = 'record2sample_config' WHERE name = 'samples_config'")

    assert SQLiteScenarioStorage(tmp_path).read_settings("math").samples_config == config
    with closing(sqlite3.connect(database)) as connection:
        assert [name for (name,) in connection.execute("SELECT name FROM scenario_setting")] == ["samples_config"]


def test_opening_a_postgres_schema_of_version_23_moves_the_older_samples_config_name(postgres_config, tmp_path):
    url, schema = postgres_config
    config = {"records": {"window": 2}}
    with closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage:
        storage.write_settings("math", ScenarioSettings(samples_config=config))
        storage.write_settings("code", ScenarioSettings(samples_config={"records": {"window": 3}}))
    engine = sqlalchemy.create_engine(postgres_url(url))
    with engine.begin() as connection:
        # math: stored by a Reef before RFC #1918. code: stored under both names by a Reef of the expand step.
        connection.execute(
            sqlalchemy.text(
                f"UPDATE {schema}.scenario_setting s SET name = 'record2sample_config' FROM {schema}.record_store r "
                "WHERE s.storage_id = r.storage_id AND r.name = 'math' AND s.name = 'samples_config'"
            )
        )
        connection.execute(
            sqlalchemy.text(
                f"INSERT INTO {schema}.scenario_setting (storage_id, name, value_json) "
                f"SELECT storage_id, 'record2sample_config', value_json FROM {schema}.scenario_setting "
                "WHERE name = 'samples_config'"
            )
        )
        connection.execute(sqlalchemy.text(f"UPDATE {schema}.schema_version SET version = 23"))

    with closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage:
        assert storage.read_settings("math").samples_config == config
        assert storage.read_settings("code").samples_config == {"records": {"window": 3}}
    with engine.begin() as connection:
        names = connection.execute(sqlalchemy.text(f"SELECT DISTINCT name FROM {schema}.scenario_setting")).scalars()
        assert set(names) == {"samples_config"}
        assert connection.execute(sqlalchemy.text(f"SELECT version FROM {schema}.schema_version")).scalar() == 24
    engine.dispose()


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_opening_a_store_moves_the_older_recipes(backend, request, tmp_path):
    # A Reef before the recipe package moved into reef.control stored its class references under reef.recipe, and a
    # Reef before the removal of the built-in recipes stored their classes.
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")

        def open_storage():
            return PostgresScenarioStorage(url, tmp_path, schema=schema)

    else:

        def open_storage():
            return SQLiteScenarioStorage(tmp_path)

    older_composite = {
        "implementation": "reef.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.recipe.sft:SFTRecipe",
                    "config": {
                        "job_parameters": {"save_interval": 50},
                        "pipeline": {
                            "samples": {"module": "my_cell:SetSFTSamples"},
                            "jobs": {"config": {"job_samples": 8}},
                        },
                    },
                },
                "harness": {"implementation": "recipes.gepa.recipe:GEPARecipe"},
            },
            "note": "made from reef.recipe.sft",
        },
    }
    composite = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.plugins.samples:WeightTrainingRecipe",
                    "report": "reef.plugins.samples:TeacherContextReport",
                    "config": {
                        "job_parameters": {"save_interval": 50, "objective": "sft"},
                        "job_parameter_kinds": ["trajectory"],
                        # The mount's own samples class stays; the jobs class is the class's.
                        "pipeline": {
                            "samples": {"module": "my_cell:SetSFTSamples"},
                            "jobs": {"module": "reef.train.jobs.sft:SFTJobData", "config": {"job_samples": 8}},
                        },
                    },
                },
                "harness": {"implementation": "recipes.gepa.recipe:GEPARecipe"},
            },
            "note": "made from reef.recipe.sft",
        },
    }
    older_dataset = {
        "implementation": "reef.control.recipe.dataset:DatasetRecipe",
        "config": {"training-mode": "manual"},
        "algorithm": {"eps-clip": "0.2", "max-artifact-lag": 2},
    }
    dataset = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "config": {
            "training-mode": "manual",
            # The class gave its algorithm's options to each job; the staleness bound stays for control.
            "job_parameters": {"objective": "slime_dataset", "algorithm_options": {"eps-clip": "0.2"}},
        },
        "algorithm": {"max-artifact-lag": 2},
        "pipeline": {
            "samples": {"module": "reef.plugins.samples:NoSamples"},
            "jobs": {"module": "reef.train.jobs.dataset:DatasetJobData"},
        },
    }

    custom_settings = {"feedback": "reef.samples:NoSamples", "module": "reef.train.jobs:NoJobData"}
    previous = {
        "implementation": "reef.control.recipe:WeightTrainingRecipe",
        "report": "reef.core.reports:TeacherContextReport",
        "config": {"note": "reef.samples:NoSamples"},
        "pipeline": {
            "samples": {"module": "reef.samples:NoSamples"},
            "jobs": {"module": "custom:Jobs", "config": custom_settings},
        },
    }
    harness = {
        "implementation": "reef.plugins.recipe_host:HarnessEvolutionRecipe",
        "config": {
            "evolution": {
                "method": {
                    "module": "gepa",
                    "config": {"feedback": "reef.train.harness_backend.methods.gepa:ScoreFeedback"},
                },
                "evaluation": {"scorer": "reef.evaluation.harness:VerifierRewardScorer"},
            }
        },
    }
    with closing(open_storage()) as storage:
        storage.write_settings("harness", ScenarioSettings(recipe=harness))
        storage.write_settings("previous", ScenarioSettings(recipe=previous))
        storage.write_settings("math", ScenarioSettings(recipe=older_composite))
        storage.write_settings("data", ScenarioSettings(recipe=older_dataset))
        storage.write_settings("code", ScenarioSettings(recipe=dataset))

    for _ in range(2):
        # A store that opens again finds nothing more to move.
        with closing(open_storage()) as storage:
            assert storage.read_settings("math") == ScenarioSettings(recipe=composite)
            assert storage.read_settings("data").recipe == dataset
            assert storage.read_settings("code").recipe == dataset
            evolution = storage.read_settings("harness").recipe["config"]["evolution"]
            assert (
                evolution["method"]["config"]["feedback"]
                == "reef.train.harness_backend.methods.gepa.feedback:ScoreFeedback"
            )
            assert evolution["evaluation"]["scorer"] == "reef.plugins.evaluation:VerifierRewardScorer"
            assert storage.read_settings("previous").recipe == {
                "implementation": "reef.plugins.samples:WeightTrainingRecipe",
                "report": "reef.plugins.samples:TeacherContextReport",
                "config": {"note": "reef.samples:NoSamples"},
                "pipeline": {
                    "samples": {"module": "reef.plugins.samples:NoSamples"},
                    "jobs": {"module": "custom:Jobs", "config": custom_settings},
                },
            }


@pytest.mark.parametrize(
    "config",
    [[], {"": {}}, {"records": "window=2"}, {"records": {"limit": float("nan")}}],
)
def test_settings_refuse_a_samples_config_that_is_not_json_objects_by_component(config):
    with pytest.raises(ValueError, match="samples_config"):
        ScenarioSettings(samples_config=config)


def test_postgres_session_of_an_archived_scenario_refuses_commit_reads(postgres_config, tmp_path):
    url, schema = postgres_config
    with closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage:
        store = storage.open("math")
        store.append_commit(expected_commit_number=0, commit=committed())
        storage.archive("math")
        with pytest.raises(RuntimeError, match="archived"):
            store.history()
        # The records are record items, and the archive removed the scenario's uses of them.
        assert store.records.count("math") == 0
        store.close()


def test_archive_retires_settings_with_records_and_commits(open_storage):
    storage = open_storage()
    with closing(storage.open("math")) as store:
        store.append_commit(expected_commit_number=0, commit=committed())
    storage.write_settings("math", ScenarioSettings(artifact_evaluation=EVALUATION))
    storage.archive("math")
    assert storage.read_settings("math") == ScenarioSettings()
    # A deleted scenario's ID is never opened again.
    with pytest.raises(ScenarioDeletedError):
        storage.open("math")


def test_reading_settings_of_an_unknown_scenario_creates_nothing(tmp_path):
    storage = SQLiteScenarioStorage(tmp_path)
    assert storage.read_settings("math") == ScenarioSettings()
    # Only the storage's own data store is there.
    assert [path.name for path in tmp_path.iterdir()] == ["data"]


@pytest.mark.parametrize(
    ("recipe", "message"),
    [
        ([], "an object or null"),
        ({"config": {}}, "implementation must be a non-empty string"),
        ({"implementation": " "}, "implementation must be a non-empty string"),
        ({"implementation": "recipe", "runtime": {}}, "takes the keys"),
        ({"implementation": "recipe", "report": {}}, "report must be a string"),
        ({"implementation": "recipe", "jobs": [1]}, "jobs must be an object"),
        ({"implementation": "recipe", "config": {"limit": float("nan")}}, "encode as JSON"),
    ],
)
def test_settings_refuse_a_recipe_of_another_shape(recipe, message):
    with pytest.raises(ValueError, match=message):
        ScenarioSettings(recipe=recipe)


@pytest.mark.parametrize("value", [["not", "an", "object"], 3])
def test_settings_reject_values_of_the_wrong_type(value):
    with pytest.raises(ValueError):
        ScenarioSettings(artifact_evaluation=value)
    with pytest.raises(ValueError):
        ScenarioSettings(owner="acme", owner_change_step=value)


def test_pending_owner_change_requires_an_owner():
    with pytest.raises(ValueError, match="requires an owner"):
        ScenarioSettings(owner_change_step="copy")


def test_postgres_restart_on_an_empty_directory_finds_commits_and_settings(postgres_config, tmp_path):
    url, schema = postgres_config
    settings = ScenarioSettings(artifact_evaluation=EVALUATION, owner="acme", owner_change_step="copy")
    with closing(PostgresScenarioStorage(url, tmp_path / "first", schema=schema)) as storage:
        with closing(storage.open("math")) as store:
            store.append_commit(expected_commit_number=0, commit=committed())
            store.append_commit(expected_commit_number=1, commit=committed(2))
        storage.write_settings("math", settings)
    assert [path for path in (tmp_path / "first").rglob("*") if path.is_file()] == []
    with closing(PostgresScenarioStorage(url, tmp_path / "second", schema=schema)) as storage:
        assert storage.read_settings("math") == settings
        with closing(storage.open("math")) as store:
            assert store.history() == (committed(), committed(2))
            assert store.training_run_position() == (0, 2)
            assert store.recover(checkpoint=None) == committed(2)


def test_postgres_commit_table_keeps_identical_retries_and_rejects_different_content(postgres_config, tmp_path):
    url, schema = postgres_config
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as storage,
        closing(storage.open("math")) as store,
    ):
        store.append_commit(expected_commit_number=0, commit=committed())
        commits = store.commit_history
        commits.append(CommitRecord.from_dict({**committed().to_dict(), "recorded_at": 5.0}))
        with pytest.raises(CommitHistoryError, match="conflicts with its existing record"):
            commits.append(CommitRecord.from_dict({**committed().to_dict(), "checkpoint": False}))
        assert commits.records() == (committed(),)
