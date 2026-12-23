"""The versions of a scenario database's tables, and the steps that upgrade them (``upgrade_schema``).

Both databases use the same versions. A PostgreSQL record schema records its version in ``schema_version``, and
a Reef before these steps wrote version 23 or 24 there. A SQLite scenario database records its version in a
table of the same name, and a database without that table is at version 23. Each step rewrites the old names
of stored settings and evaluations to the current names (RFC #2667), so the stores read the current names only.
"""

from __future__ import annotations

import json

from sqlalchemy import BigInteger, Column, MetaData, Table, Text, inspect, select, update
from sqlalchemy.engine import Connection

from reef.core.evaluation.requests import LEGACY_SANDBOX_KEY
from reef.protocol.base import JsonValue
from reef.storage.scenario.store import OLDER_BUILTIN_RECIPES, WEIGHT_TRAINING_RECIPE
from reef.storage.sql.schema_upgrades import SchemaStep

#: The table that holds the version of a scenario database's tables.
SCENARIO_VERSION_TABLE = "schema_version"
#: The version of a scenario database before the first step: the version of a SQLite database without
#: ``SCENARIO_VERSION_TABLE``, and the lowest version of a PostgreSQL record schema that a Reef opens.
SCENARIO_FIRST_VERSION = 23

#: The name under which a Reef before RFC #1918 stored the ``samples_config`` setting.
OLDER_SAMPLES_CONFIG_NAME = "record2sample_config"
#: The module prefix of a recipe class reference before the recipe package moved into ``reef.control``, and after.
OLDER_RECIPE_MODULE_PREFIX = "reef.recipe."
RECIPE_MODULE_PREFIX = "reef.control.recipe."
#: The option of a recipe's ``algorithm`` section that control reads itself; the others went to each job.
MAX_ARTIFACT_LAG_OPTION = "max-artifact-lag"


def settings_table(connection: Connection, schema: str | None) -> Table:
    """The ``scenario_setting`` table of the database of ``connection``, as stored. Its primary key is ``name``
    and, in a PostgreSQL record schema, also ``storage_id``."""
    return Table("scenario_setting", MetaData(schema=schema), autoload_with=connection)


def replace_setting(connection: Connection, table: Table, row: dict[str, object], value: JsonValue) -> None:
    """Store ``value`` as the ``value_json`` of the settings ``row`` of ``table``, if the row has not changed.

    A Reef that has not upgraded can still replace the row while a PostgreSQL store opens. Its value then stays."""
    key = [column == row[column.name] for column in table.primary_key.columns]
    connection.execute(
        update(table)
        .where(*key, table.c.value_json == row["value_json"])
        .values(value_json=json.dumps(value, ensure_ascii=False))
    )


class SamplesConfigName(SchemaStep):
    """Version 23 to 24 of the scenario tables: each ``record2sample_config`` setting becomes ``samples_config``.

    A row moves only when its scenario has no ``samples_config`` row: a Reef that wrote both names wrote one value.
    The step then deletes every ``record2sample_config`` row. The scope of a row is each primary key column of the
    settings table except ``name``."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        table = settings_table(connection, schema)
        scope = [column for column in table.primary_key.columns if column.name != "name"]
        older = connection.execute(select(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME)).mappings().all()
        for row in older:
            same_scope = [column == row[column.name] for column in scope]
            if connection.execute(select(table.c.name).where(table.c.name == "samples_config", *same_scope)).first():
                continue
            connection.execute(table.insert().values({**row, "name": "samples_config"}))
        connection.execute(table.delete().where(table.c.name == OLDER_SAMPLES_CONFIG_NAME))


class RecipeReferences(SchemaStep):
    """Version 24 to 25 of the scenario tables: each stored ``recipe`` mount that a Reef before the removal of the
    built-in recipes wrote is rewritten, so that it loads with the same values.

    - A string value, at any depth, that starts with ``reef.recipe.`` starts with ``reef.control.recipe.`` instead.
    - A mount, or a component of a composite mount (``config.components.<name>``), whose ``implementation`` is a key
      of ``OLDER_BUILTIN_RECIPES`` names ``WEIGHT_TRAINING_RECIPE`` instead, with the class's values. A component
      holds its ``pipeline`` and ``algorithm`` sections in its ``config``. A value that the mount sets itself
      stays: its ``report``, the ``module`` of a ``pipeline`` stage, the ``objective`` of its job parameters, and
      its ``job_parameter_kinds``. The options of its ``algorithm`` section, except ``max-artifact-lag``, go to
      ``job_parameters.algorithm_options``, where the class put them, when the job parameters name the class's
      objective and do not hold that key.

    The job parameters of each kind are those that the class gave, so each job keeps its ID. A mount without an
    old name stays as it is."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        def moved(value: JsonValue) -> JsonValue:
            if isinstance(value, str) and value.startswith(OLDER_RECIPE_MODULE_PREFIX):
                return RECIPE_MODULE_PREFIX + value.removeprefix(OLDER_RECIPE_MODULE_PREFIX)
            if isinstance(value, list):
                return [moved(item) for item in value]
            if isinstance(value, dict):
                return {key: moved(item) for key, item in value.items()}
            return value

        def expanded(mount: dict[str, JsonValue], component: bool) -> dict[str, JsonValue]:
            config = mount.get("config")
            config = dict(config) if isinstance(config, dict) else {}
            components = config.get("components")
            if isinstance(components, dict):
                config["components"] = {
                    name: expanded(section, True) if isinstance(section, dict) else section
                    for name, section in components.items()
                }
            builtin = OLDER_BUILTIN_RECIPES.get(str(mount.get("implementation")))
            if builtin is None:
                return {**mount, "config": config} if "config" in mount else mount
            result: dict[str, JsonValue] = {**mount, "implementation": WEIGHT_TRAINING_RECIPE}
            # A mount holds its pipeline and algorithm sections beside its config; a component holds them in its config.
            sections = config if component else result
            if builtin.report is not None and mount.get("report") is None:
                result["report"] = builtin.report
            pipeline = sections.get("pipeline")
            pipeline = dict(pipeline) if isinstance(pipeline, dict) else {}
            for stage, module in (("samples", builtin.samples), ("jobs", builtin.jobs)):
                section = pipeline.get(stage)
                pipeline[stage] = {"module": module, **section} if isinstance(section, dict) else {"module": module}
            sections["pipeline"] = pipeline
            parameters_key = "job-parameters" if "job-parameters" in config else "job_parameters"
            parameters = config.get(parameters_key)
            parameters = dict(parameters) if isinstance(parameters, dict) else {}
            algorithm = sections.get("algorithm")
            algorithm = dict(algorithm) if isinstance(algorithm, dict) else {}
            options = {name: value for name, value in algorithm.items() if name != MAX_ARTIFACT_LAG_OPTION}
            if builtin.objective is not None:
                parameters.setdefault("objective", builtin.objective)
                # The class gave its algorithm's options to the jobs that train its algorithm only.
                if options and parameters["objective"] == builtin.objective:
                    parameters.setdefault("algorithm_options", options)
                    kept = {name: value for name, value in algorithm.items() if name == MAX_ARTIFACT_LAG_OPTION}
                    if kept:
                        sections["algorithm"] = kept
                    else:
                        sections.pop("algorithm")
            if parameters:
                config[parameters_key] = parameters
            kinds_set = "job-parameter-kinds" in config or "job_parameter_kinds" in config
            if builtin.job_parameter_kinds is not None and not kinds_set:
                config["job_parameter_kinds"] = list(builtin.job_parameter_kinds)
            result["config"] = config
            return result

        table = settings_table(connection, schema)
        for row in connection.execute(select(table).where(table.c.name == "recipe")).mappings().all():
            stored = json.loads(row["value_json"])
            mount = moved(stored)
            if isinstance(mount, dict):
                mount = expanded(mount, False)
            if mount != stored:
                replace_setting(connection, table, dict(row), mount)


class EvaluationSandbox(SchemaStep):
    """Version 25 to 26 of the scenario tables: the top-level key ``environment`` (``LEGACY_SANDBOX_KEY``) of each
    stored evaluation request and of each ``artifact_evaluation`` setting becomes ``sandbox``, at the same value.

    A Reef before the rename stored the sandbox provider of an evaluation under ``environment``. A request or a
    setting that holds both keys stays as it is: no Reef wrote one, and no Reef reads one. The step keeps the form
    of each stored value: the request JSON has sorted keys, and the setting keeps the order of its keys."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        def renamed(value: JsonValue) -> dict[str, JsonValue] | None:
            if not isinstance(value, dict) or LEGACY_SANDBOX_KEY not in value or "sandbox" in value:
                return None
            return {("sandbox" if key == LEGACY_SANDBOX_KEY else key): item for key, item in value.items()}

        # The columns that the step reads and writes; each version since 23 has them.
        evaluations = Table(
            "artifact_evaluation",
            MetaData(schema=schema),
            Column("sequence", BigInteger, primary_key=True),
            Column("request_json", Text),
        )
        # The old key is a top-level key of the JSON text, so the filter finds every row that can hold it.
        old_key = json.dumps(LEGACY_SANDBOX_KEY)
        rows = connection.execute(
            select(evaluations.c.sequence, evaluations.c.request_json).where(
                evaluations.c.request_json.contains(old_key)
            )
        ).all()
        for sequence, request_json in rows:
            request = renamed(json.loads(request_json))
            if request is not None:
                connection.execute(
                    update(evaluations)
                    .where(evaluations.c.sequence == sequence)
                    .values(request_json=json.dumps(request, ensure_ascii=False, sort_keys=True))
                )
        settings = settings_table(connection, schema)
        stored = connection.execute(select(settings).where(settings.c.name == "artifact_evaluation")).mappings().all()
        for row in stored:
            setting = renamed(json.loads(row["value_json"]))
            if setting is not None:
                replace_setting(connection, settings, dict(row), setting)


class EvaluationIndexes(SchemaStep):
    """Version 26 to 27 of the scenario tables: add composite indexes on ``artifact_evaluation`` and a partial
    index on ``artifact_evaluation_start`` for pending keyed starts."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        preparer = connection.dialect.identifier_preparer
        prefix = "" if schema is None else f"{preparer.quote_schema(schema)}."
        columns = {column["name"] for column in inspect(connection).get_columns("artifact_evaluation", schema=schema)}
        if "storage_id" in columns:
            statements = (
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_storage_created_seq "
                    f"ON {prefix}artifact_evaluation (storage_id, created_at, sequence)"
                ),
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_storage_state_created_seq "
                    f"ON {prefix}artifact_evaluation (storage_id, state, created_at, sequence)"
                ),
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_start_pending "
                    f"ON {prefix}artifact_evaluation_start (storage_id, start_id) WHERE first_work_json IS NOT NULL"
                ),
            )
        else:
            statements = (
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_created_seq "
                    f"ON {prefix}artifact_evaluation (created_at, sequence)"
                ),
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_state_created_seq "
                    f"ON {prefix}artifact_evaluation (state, created_at, sequence)"
                ),
                (
                    f"CREATE INDEX IF NOT EXISTS artifact_evaluation_start_pending "
                    f"ON {prefix}artifact_evaluation_start (start_id) WHERE first_work_json IS NOT NULL"
                ),
            )
        for statement in statements:
            connection.exec_driver_sql(statement)


#: The steps of the scenario tables, in the order of their versions: ``SCENARIO_SCHEMA_STEPS[0]`` upgrades
#: ``SCENARIO_FIRST_VERSION``.
SCENARIO_SCHEMA_STEPS: tuple[SchemaStep, ...] = (
    SamplesConfigName(),
    RecipeReferences(),
    EvaluationSandbox(),
    EvaluationIndexes(),
)


__all__ = ["SCENARIO_FIRST_VERSION", "SCENARIO_SCHEMA_STEPS", "SCENARIO_VERSION_TABLE"]
