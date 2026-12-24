"""Scenario settings live in the storage backend, and an upgrade drops the retired model setting."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest
import sqlalchemy

from reef.core.errors import ScenarioDeletedError
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS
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


class DurableStorage:
    """Durable scenario storages over one location, and the SQL that leaves their tables as an older Reef did.

    ``prefix`` is the prefix of a table name in that SQL: the schema in PostgreSQL, and nothing in SQLite. ``scope``
    is the scope columns of a settings row, with a trailing comma, or nothing in SQLite."""

    def __init__(self, tmp_path, postgres: tuple[str, str] | None) -> None:
        self.tmp_path = tmp_path
        self.postgres = postgres
        self.prefix = "" if postgres is None else f"{postgres[1]}."
        self.scope = "" if postgres is None else "storage_id, "

    def open(self):
        if self.postgres is None:
            return SQLiteScenarioStorage(self.tmp_path)
        url, schema = self.postgres
        return PostgresScenarioStorage(url, self.tmp_path, schema=schema)

    def execute(self, statement: str) -> list[list[tuple]]:
        """Run ``statement`` in each database, and return the rows of each."""
        statement = statement.replace("{prefix}", self.prefix).replace("{scope}", self.scope)
        if self.postgres is None:
            results = []
            for database in sorted(self.tmp_path.glob("*.sqlite3")):
                with closing(sqlite3.connect(database)) as connection, connection:
                    results.append(connection.execute(statement).fetchall())
            return results
        engine = sqlalchemy.create_engine(postgres_url(self.postgres[0]))
        try:
            with engine.begin() as connection:
                result = connection.execute(sqlalchemy.text(statement))
                return [[tuple(row) for row in result] if result.returns_rows else []]
        finally:
            engine.dispose()

    def set_version(self, version: int) -> None:
        """Leave the tables at ``version``. A SQLite database of a Reef before the steps has no version table."""
        if self.postgres is None and version == SCENARIO_FIRST_VERSION:
            self.execute("DROP TABLE schema_version")
        else:
            self.execute(f"UPDATE {{prefix}}schema_version SET version = {version}")

    def versions(self) -> set[int]:
        return {version for rows in self.execute("SELECT version FROM {prefix}schema_version") for (version,) in rows}


@pytest.fixture(params=["sqlite", "postgres"])
def durable(request, tmp_path):
    postgres = request.getfixturevalue("postgres_config") if request.param == "postgres" else None
    return DurableStorage(tmp_path, postgres)


def test_opening_a_database_of_version_23_moves_the_older_samples_config_name(durable):
    config = {"records": {"window": 2}}
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(samples_config=config))
        storage.write_settings("code", ScenarioSettings(samples_config={"records": {"window": 3}}))
    # A Reef before RFC #1918 stored the setting as record2sample_config; a Reef of its expand step wrote both names.
    durable.execute(
        "INSERT INTO {prefix}scenario_setting ({scope}name, value_json) "
        "SELECT {scope}'record2sample_config', '{}' FROM {prefix}scenario_setting WHERE value_json LIKE '%3%'"
    )
    durable.execute("UPDATE {prefix}scenario_setting SET name = 'record2sample_config' WHERE value_json LIKE '%2%'")
    durable.set_version(SCENARIO_FIRST_VERSION)

    with closing(durable.open()) as storage:
        assert storage.read_settings("math").samples_config == config
        assert storage.read_settings("code").samples_config == {"records": {"window": 3}}
    names = {name for rows in durable.execute("SELECT name FROM {prefix}scenario_setting") for (name,) in rows}
    assert names == {"samples_config"}
    assert durable.versions() == {SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)}


def test_opening_a_database_of_version_25_renames_the_sandbox_of_evaluations(durable):
    request = ArtifactEvaluationRequest("r1", "weights", harness={"name": "terminus-2"}, sandbox="e2b")
    settings = {"harness": {"name": "terminus-2"}, "sandbox": "modal"}
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(artifact_evaluation=settings))
        with closing(storage.open("math")) as session:
            session.evaluations.create(evaluation_id="e1", owner="service-a", request=request, created_at=10.0)
    # A Reef before the rename stored the sandbox provider of an evaluation as environment.
    durable.execute(
        "UPDATE {prefix}artifact_evaluation SET request_json = REPLACE(request_json, 'sandbox', 'environment')"
    )
    durable.execute("UPDATE {prefix}scenario_setting SET value_json = REPLACE(value_json, 'sandbox', 'environment')")
    assert all(
        rows == [(1,)]
        for rows in durable.execute(
            "SELECT COUNT(*) FROM {prefix}artifact_evaluation WHERE request_json LIKE '%\"environment\"%'"
        )
    )
    durable.set_version(25)

    with closing(durable.open()) as storage:
        assert storage.read_settings("math").artifact_evaluation == settings
        with closing(storage.open("math")) as session:
            stored = session.evaluations.read("e1")
            assert stored is not None and stored.request == request
    stored_json = [
        value
        for statement in (
            "SELECT request_json FROM {prefix}artifact_evaluation",
            "SELECT value_json FROM {prefix}scenario_setting",
        )
        for rows in durable.execute(statement)
        for (value,) in rows
    ]
    assert len(stored_json) == 2 and not any("environment" in value for value in stored_json)
    assert durable.versions() == {SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)}


def test_a_database_of_a_later_version_is_refused(durable):
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
    durable.set_version(999)
    with pytest.raises(ReefError, match="a later Reef wrote them"), closing(durable.open()) as storage:
        storage.read_settings("math")


def test_opening_a_database_of_version_24_moves_the_older_recipes(durable):
    # A Reef before the recipe package moved into reef.control stored its class references under reef.recipe, and a
    # Reef before the removal of the built-in recipes stored their classes.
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

    custom = {
        "implementation": "custom:Recipe",
        "config": {
            "evolution": {"method": "reef.samples:NoSamples"},
            "components": {"x": {"implementation": "reef.samples:NoSamples"}},
        },
    }
    harness = {
        "implementation": "reef.plugins.recipe_host:HarnessEvolutionRecipe",
        "config": {"evolution": {"method": "reef.train.harness_backend.methods.reefine:ReefineMethod"}},
    }
    with closing(durable.open()) as storage:
        storage.write_settings("harness", ScenarioSettings(recipe=harness))
        storage.write_settings("custom", ScenarioSettings(recipe=custom))
        storage.write_settings("math", ScenarioSettings(recipe=older_composite))
        storage.write_settings("data", ScenarioSettings(recipe=older_dataset))
        storage.write_settings("code", ScenarioSettings(recipe=dataset))
    durable.set_version(24)

    for _ in range(2):
        # A store that opens again runs no step.
        with closing(durable.open()) as storage:
            assert storage.read_settings("math") == ScenarioSettings(recipe=composite)
            assert storage.read_settings("data").recipe == dataset
            assert storage.read_settings("code").recipe == dataset
            assert storage.read_settings("custom").recipe == custom
            assert storage.read_settings("harness").recipe == harness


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


def test_sqlite_read_settings_reuses_cached_db_and_keeps_wal_with_full_sync(tmp_path, monkeypatch):
    from reef.storage.data.local_tasks import LocalTaskFileStore
    from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
    from reef.storage.sql.data.store import SQLiteDataStore
    from reef.storage.sql.scenario import sqlite as sqlite_module

    created = 0
    real_create_engine = sqlite_module.create_engine

    def counting_create_engine(*args, **kwargs):
        nonlocal created
        created += 1
        return real_create_engine(*args, **kwargs)

    monkeypatch.setattr(sqlite_module, "create_engine", counting_create_engine)
    storage = sqlite_module.SQLiteScenarioStorage(tmp_path / "scenarios")
    try:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
        after_write = created
        assert storage.read_settings("math").owner == "acme"
        assert storage.read_settings("math").owner == "acme"
        assert created == after_write + 1
        # External write through a separate handle is immediately visible.
        db_path = tmp_path / "scenarios" / f"{storage._scenario_key('math')}.sqlite3"
        with closing(sqlite_module.SQLiteScenarioDatabase(db_path)) as other:
            other.write_settings(ScenarioSettings(owner="beta"))
            with other._transaction(write=False) as conn:
                assert conn.exec_driver_sql("PRAGMA journal_mode").scalar_one().lower() == "wal"
                assert conn.exec_driver_sql("PRAGMA synchronous").scalar_one() == 2
        assert storage.read_settings("math").owner == "beta"
        storage.archive("math")
    finally:
        storage.close()

    with closing(SQLiteCoordinationDatabase(tmp_path / "coord")) as coord, coord.read() as conn:
        assert conn.exec_driver_sql("PRAGMA synchronous").scalar_one() == 2
    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(SQLiteDataStore(tmp_path / "data", files)) as data,
        data.transaction(read_only=True) as conn,
    ):
        assert conn.exec_driver_sql("PRAGMA synchronous").scalar_one() == 2


@pytest.mark.parametrize(
    "values", [{}, {"activation": {"module": "never"}, "recipe": {"implementation": "example.recipes:Recipe"}}]
)
def test_a_rule_kept_from_a_recipe_needs_an_activation_and_no_mounted_recipe(values) -> None:
    with pytest.raises(ValueError, match="requires an activation and no recipe"):
        ScenarioSettings(activation_from_recipe=True, **values)
