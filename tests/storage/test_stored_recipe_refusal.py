"""A deployment whose scenario stores a recipe does not start, and every database stays as it is for the earlier
Reef."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing

import pytest
import sqlalchemy
from sqlalchemy.schema import DropSchema
from tests.support.runtime_stubs import StubTrainingComponent

from reef.assembly import ScenarioReads, ServiceSettings
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.server import services
from reef.deploy.server.services import build_app
from reef.deploy.server.startup import build_data_store, build_task_files, open_scenario_storage
from reef.protocol.base import ReefError
from reef.storage.scenario.store import ScenarioSettings, StoredRecipeError
from reef.storage.sql.data.schema import DATA_SCHEMA_STEPS
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS
from reef.storage.sql.setup import postgres_url

CURRENT_VERSION = SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)
OLDER_DATA_VERSION = len(DATA_SCHEMA_STEPS)
#: The rows that an earlier Reef wrote beside a mounted recipe, by setting name.
OTHER_ROWS = {"samples_config": '{"weights": {"window": 2}}', "activation_from_recipe": "true"}
ALL_ROWS = "SELECT name, value_json FROM {prefix}scenario_setting ORDER BY name, value_json"
SCENARIOS = ("code", "math", "plain")


class StoredDeployment:
    """The settings of a deployment on the databases of ``durable``, whose data tables have their own schema or file,
    and the state of all its databases."""

    def __init__(self, durable) -> None:
        self.durable = durable
        self.directory = durable.tmp_path
        self.data_schema = "" if durable.postgres is None else f"{durable.postgres[1]}_data"

    def settings(self, *registered: str) -> ServiceSettings:
        """The settings, with an artifact store that holds the registrations of ``registered``."""
        database = {}
        if self.durable.postgres is not None:
            url, schema = self.durable.postgres
            database = {
                "record_backend": "postgres",
                "record_database_url": url,
                "record_database_schema": schema,
                "data_database_schema": self.data_schema,
            }
        return ServiceSettings(
            agent_record_dir=str(self.directory),
            artifact_work_dir=str(self.directory / "work"),
            artifact_cache_dir=str(self.directory / "cache"),
            task_file_dir=str(self.directory / "task-files"),
            artifact_backend={
                "module": "tests.support.artifact_backend_plugin:RegisteredArtifactBackend",
                "config": {"registered": list(registered)},
            },
            **database,
        )

    def leave_older_databases(self) -> None:
        """Set the data tables back by one version, and remove the coordination tables, which an open makes."""
        statement = f"UPDATE {{schema}}data_schema_version SET version = {OLDER_DATA_VERSION}"
        if self.durable.postgres is None:
            with closing(sqlite3.connect(self.data_file())) as connection, connection:
                connection.execute(statement.format(schema=""))
            shutil.rmtree(self.directory / "coordination", ignore_errors=True)
            return
        with self.engine().begin() as connection:
            connection.execute(sqlalchemy.text(statement.format(schema=f"{self.data_schema}.")))
            connection.execute(DropSchema(self.coordination_schema(), cascade=True, if_exists=True))

    def state(self) -> object:
        """What the databases hold: the scenario rows and versions, the version of the data tables, and the databases
        that exist."""
        rows = self.durable.execute(ALL_ROWS)
        if self.durable.postgres is None:
            with closing(sqlite3.connect(self.data_file())) as connection:
                version = connection.execute("SELECT version FROM data_schema_version").fetchall()
            files = {str(path.relative_to(self.directory)) for path in self.directory.rglob("*.sqlite3")}
            return rows, self.durable.execute("SELECT name, sql FROM sqlite_master ORDER BY name"), version, files
        with self.engine().connect() as connection:
            version = connection.execute(
                sqlalchemy.text(f"SELECT version FROM {self.data_schema}.data_schema_version")
            )
            tables = connection.execute(
                sqlalchemy.text("SELECT schemaname, tablename FROM pg_tables WHERE schemaname LIKE :schema"),
                {"schema": f"{self.durable.postgres[1]}%"},
            )
            return rows, self.durable.versions(), version.fetchall(), {tuple(row) for row in tables}

    def data_file(self):
        (path,) = (self.directory / "data").glob("*.sqlite3")
        return path

    def coordination_schema(self) -> str:
        return f"{self.durable.postgres[1]}_coordination"

    def engine(self) -> sqlalchemy.Engine:
        return sqlalchemy.create_engine(postgres_url(self.durable.postgres[0]), poolclass=sqlalchemy.NullPool)


@pytest.fixture
def deployment(durable):
    stored = StoredDeployment(durable)
    yield stored
    if durable.postgres is not None:
        with stored.engine().begin() as connection:
            connection.execute(DropSchema(stored.coordination_schema(), cascade=True, if_exists=True))


def open_storage(settings: ServiceSettings):
    """The scenario storage of a deployment, which owns its data store here."""
    storage, data = open_scenario_storage(settings)
    data.close()
    return storage


def add_row(durable, name: str, value: str, *, like: str) -> None:
    """Give the setting ``name`` with ``value`` to each scenario that has a setting whose value has ``like``."""
    durable.execute(
        f"INSERT INTO {{prefix}}scenario_setting ({{scope}}name, value_json) "
        f"SELECT {{scope}}'{name}', '{value}' FROM {{prefix}}scenario_setting WHERE value_json LIKE '%{like}%'"
    )


def store_scenarios(deployment: StoredDeployment, *recipes: str) -> None:
    """Store the settings of ``SCENARIOS``, and a recipe for each of ``recipes``."""
    with closing(open_storage(deployment.settings())) as storage:
        for name in SCENARIOS:
            storage.write_settings(name, ScenarioSettings(owner=f"owner-of-{name}"))
    for name in recipes:
        add_row(deployment.durable, "recipe", '{"implementation": "example:Recipe"}', like=f"owner-of-{name}")


def start_data_store(settings: ServiceSettings) -> None:
    with closing(build_task_files(settings)) as task_files:
        build_data_store(settings, task_files).close()


@pytest.mark.parametrize("version", [SCENARIO_FIRST_VERSION, CURRENT_VERSION - 1, CURRENT_VERSION])
def test_a_database_with_stored_recipes_is_refused_with_every_name_and_does_not_change(deployment, version):
    durable = deployment.durable
    store_scenarios(deployment, "math", "code")
    durable.set_version(version)
    deployment.leave_older_databases()
    before = deployment.state()

    for _ in range(2):
        with pytest.raises(StoredRecipeError, match="Start the earlier Reef, remove the recipe") as refused:
            open_storage(deployment.settings(*SCENARIOS))
        assert refused.value.names == ("code", "math") and isinstance(refused.value, ReefError)
    assert deployment.state() == before

    # The earlier Reef removed the recipes.
    durable.execute("DELETE FROM {prefix}scenario_setting WHERE name = 'recipe'")
    with closing(open_storage(deployment.settings(*SCENARIOS))) as storage:
        for name in SCENARIOS:
            assert storage.read_settings(name) == ScenarioSettings(owner=f"owner-of-{name}")
    assert durable.versions() == {CURRENT_VERSION}


@pytest.mark.parametrize("service", [None, "control", "data", "evaluation", "harness", "inference", "training"])
def test_no_service_changes_a_database_before_the_refusal(deployment, service, monkeypatch, tmp_path):
    store_scenarios(deployment, "math")
    deployment.leave_older_databases()
    before = deployment.state()
    if service == "training":
        live = LiveObjects(training=StubTrainingComponent(tmp_path / "checkpoints"))
        monkeypatch.setattr(services, "deployment_objects", lambda settings, environ, runs_training: live)

    with pytest.raises(StoredRecipeError) as refused:
        build_app(deployment.settings(*SCENARIOS), service=service, environ={})
    assert refused.value.names == ("math",)
    assert deployment.state() == before


@pytest.mark.parametrize("opened", [ScenarioReads.open, start_data_store])
def test_a_reader_of_the_stores_is_refused_before_it_changes_one(deployment, opened):
    store_scenarios(deployment, "math")
    deployment.leave_older_databases()
    before = deployment.state()
    with pytest.raises(StoredRecipeError):
        opened(deployment.settings(*SCENARIOS))
    assert deployment.state() == before


def test_a_deleted_scenario_with_a_recipe_does_not_stop_the_start_and_is_archived(deployment):
    store_scenarios(deployment, "math")
    # The delete archived the registration of "math", and the earlier Reef stopped before it archived the storage.
    settings = deployment.settings("code", "plain")
    storage, data = open_scenario_storage(settings)
    with closing(storage), closing(data):
        storage.archive("math")
        assert storage.read_settings("math") == ScenarioSettings()
        assert storage.read_settings("code") == ScenarioSettings(owner="owner-of-code")
    # An archived scenario does not count, whatever the artifact store holds.
    open_storage(deployment.settings(*SCENARIOS)).close()


def test_the_other_rows_of_a_removed_recipe_are_ignored_and_go_with_the_next_write(deployment):
    kept = ScenarioSettings(owner="owner-of-math", activation={"module": "never"})
    settings = deployment.settings("math")
    with closing(open_storage(settings)) as storage:
        storage.write_settings("math", kept)
    for name, value in OTHER_ROWS.items():
        add_row(deployment.durable, name, value, like="owner-of-math")
    with closing(open_storage(settings)) as storage:
        assert storage.read_settings("math") == kept
        storage.write_settings("math", kept)
    names = {name for rows in deployment.durable.execute(ALL_ROWS) for name, _ in rows}
    assert not names & set(OTHER_ROWS)


def test_a_database_of_version_23_with_the_older_samples_config_name_opens(deployment):
    durable = deployment.durable
    store_scenarios(deployment)
    add_row(durable, "record2sample_config", '{"weights": {"window": 2}}', like="owner-of-math")
    durable.set_version(SCENARIO_FIRST_VERSION)
    with closing(open_storage(deployment.settings(*SCENARIOS))) as storage:
        for name in SCENARIOS:
            assert storage.read_settings(name) == ScenarioSettings(owner=f"owner-of-{name}")
    assert durable.versions() == {CURRENT_VERSION}


def test_a_file_that_is_no_database_does_not_stop_the_start(tmp_path):
    (tmp_path / "notes.sqlite3").write_text("no database, and longer than the header of one" * 10)
    open_storage(ServiceSettings(agent_record_dir=str(tmp_path), task_file_dir=str(tmp_path / "files"))).close()
