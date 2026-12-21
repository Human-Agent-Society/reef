"""The database of one scenario's state (``SQLScenarioDatabase``): its settings table, and the transactions that
the scenario's commit, sample, task and evaluation stores share. ``sqlite`` and ``postgres`` implement it."""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from copy import deepcopy

from sqlalchemy import Table, delete, insert, select, update
from sqlalchemy.engine import Connection

from reef.core.serving_config import ServingConfig
from reef.protocol.base import JsonValue
from reef.storage.scenario.commit_history import Closeable
from reef.storage.scenario.store import OLDER_BUILTIN_RECIPES, WEIGHT_TRAINING_RECIPE, ScenarioSettings
from reef.storage.sql.tables import ScopedTable

#: The name under which a Reef before RFC #1918 stored the ``samples_config`` setting.
OLDER_SAMPLES_CONFIG_NAME = "record2sample_config"


def move_older_samples_config(connection: Connection, table: Table) -> None:
    """Store each ``record2sample_config`` row of the settings ``table`` as ``samples_config``, and delete it.

    A row moves only when its scenario has no ``samples_config`` row: a Reef that wrote both keys wrote one value.
    The key of a row is every primary key column of ``table`` except ``name``. The call changes nothing when no
    older row is left, so a store can run it each time it opens its database.
    """
    scope = [column for column in table.primary_key.columns if column.name != "name"]
    older = connection.execute(select(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME)).mappings().all()
    for row in older:
        same_scope = [column == row[column.name] for column in scope]
        if connection.execute(select(table.c.name).where(table.c.name == "samples_config", *same_scope)).first():
            continue
        connection.execute(insert(table).values({**row, "name": "samples_config"}))
    connection.execute(delete(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME))


#: The module prefix of a recipe class reference before the recipe package moved into ``reef.control``, and after.
OLDER_RECIPE_MODULE_PREFIX = "reef.recipe."
RECIPE_MODULE_PREFIX = "reef.control.recipe."
#: The option of a recipe's ``algorithm`` section that control reads itself; the others went to each job.
MAX_ARTIFACT_LAG_OPTION = "max-artifact-lag"


# Stored recipe files can name a class through a package that no longer imports it.
OLDER_RECIPE_CLASSES = {
    "reef.control.recipe:CompositeRecipe": "reef.plugins.recipe_host:CompositeRecipe",
    "reef.control.recipe:Recipe": "reef.control.recipe.base:Recipe",
    "reef.control.recipe:WeightTrainingRecipe": "reef.plugins.samples:WeightTrainingRecipe",
    "reef.core.reports:ScoredRolloutReport": "reef.plugins.samples:ScoredRolloutReport",
    "reef.core.reports:TeacherContextReport": "reef.plugins.samples:TeacherContextReport",
    "reef.evaluation.harness:VerifierRewardScorer": "reef.plugins.evaluation:VerifierRewardScorer",
    "reef.samples.generated_tasks:GeneratedTaskSamples": "reef.plugins.samples:GeneratedTaskSamples",
    "reef.samples:NoSamples": "reef.plugins.samples:NoSamples",
    "reef.samples:ReportSamples": "reef.plugins.samples:ReportSamples",
    "reef.samples:TrajectorySamples": "reef.samples.trajectories:TrajectorySamples",
    "reef.train.harness_backend.methods.ace:ACE": "reef.train.harness_backend.methods.ace.algorithm:ACE",
    "reef.train.harness_backend.methods.gepa:GEPA": "reef.train.harness_backend.methods.gepa.algorithm:GEPA",
    "reef.train.harness_backend.methods.gepa:ScoreFeedback": "reef.train.harness_backend.methods.gepa.feedback:ScoreFeedback",
    "reef.train.harness_backend.methods.meta_harness:MetaHarness": "reef.train.harness_backend.methods.meta_harness.algorithm:MetaHarness",
    "reef.train.harness_backend.methods.reasoning_bank:ReasoningBank": "reef.train.harness_backend.methods.reasoning_bank.algorithm:ReasoningBank",
    "reef.train.harness_backend.methods.reefine:ReefineMethod": "reef.train.harness_backend.methods.reefine.algorithm:ReefineMethod",
    "reef.train.harness_backend:AgentMethod": "reef.plugins.training_backend:AgentMethod",
    "reef.train.jobs:DistillJobData": "reef.plugins.samples:DistillJobData",
    "reef.train.jobs:NoJobData": "reef.plugins.samples:NoJobData",
}


def move_older_recipes(connection: Connection, table: Table) -> None:
    """Rewrite each stored mount of the ``recipe`` rows of the settings ``table`` that a Reef before the removal of
    the built-in recipes wrote, so that it loads with the same values.

    - Move class references in the mount, its pipeline stages and its evolution method, scorer and GEPA
      feedback. Keep plugin configuration opaque outside those selections. Older references starting with
      ``reef.recipe.`` use ``reef.control.recipe.`` instead.
    - A mount, or a component of a composite mount (``config.components.<name>``), whose ``implementation`` is a key
      of ``OLDER_BUILTIN_RECIPES`` names ``WEIGHT_TRAINING_RECIPE`` instead, with the class's values. A component
      holds its ``pipeline`` and ``algorithm`` sections in its ``config``. A value that
      the mount sets itself stays: its ``report``, the ``module`` of a ``pipeline`` stage, the ``objective`` of its
      job parameters, and its ``job_parameter_kinds``. The options of its ``algorithm`` section, except
      ``max-artifact-lag``, go to ``job_parameters.algorithm_options``, where the class put them, when the job
      parameters name the class's objective and do not hold that key.

    The job parameters of each kind are those that the class gave, so each job keeps its ID. The call changes
    nothing when no such mount is left, so a store can run it each time it opens its database. Remove it with the
    next record schema version.
    """

    def move_class(section: JsonValue, key: str) -> None:
        """Update one class setting, either a direct reference or the module of a plugin setting."""
        if not isinstance(section, dict):
            return
        value = section.get(key)
        if isinstance(value, dict):
            section, key = value, "module"
            value = section.get(key)
        if isinstance(value, str):
            if value.startswith(OLDER_RECIPE_MODULE_PREFIX):
                value = RECIPE_MODULE_PREFIX + value.removeprefix(OLDER_RECIPE_MODULE_PREFIX)
            section[key] = OLDER_RECIPE_CLASSES.get(value, value)

    def expanded(mount: dict[str, JsonValue], component: bool) -> dict[str, JsonValue]:
        config = mount.get("config")
        config = dict(config) if isinstance(config, dict) else {}
        move_class(mount, "implementation")
        move_class(mount, "report")
        stages = (config if component else mount).get("pipeline")
        move_class(stages, "samples")
        move_class(stages, "jobs")
        evolution = config.get("evolution")
        if isinstance(evolution, dict):
            move_class(evolution, "method")
            move_class(evolution.get("evaluation"), "scorer")
            method = evolution.get("method")
            if isinstance(method, dict) and method.get("module") in (
                "gepa",
                "reef.train.harness_backend.methods.gepa.algorithm:GEPA",
            ):
                move_class(method.get("config"), "feedback")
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

    rows = connection.execute(select(table).where(table.c.name == "recipe")).mappings().all()
    for row in rows:
        stored = json.loads(row["value_json"])
        if not isinstance(stored, dict):
            continue
        mount = expanded(deepcopy(stored), False)
        if mount == stored:
            continue
        key = [column == row[column.name] for column in table.primary_key.columns]
        value_json = json.dumps(mount, ensure_ascii=False)
        connection.execute(update(table).where(*key).values(value_json=value_json))


class SQLScenarioDatabase(Closeable):
    """The database of one scenario's state: its settings, and the tables of the stores that share its transactions.

    Values: ``settings`` is the settings table, and ``scope`` maps its namespace columns to their values (empty in a
    database of one scenario, ``storage_id`` in the PostgreSQL record database). A subclass gives ``_transaction``
    and ``_write_if_absent``.

    Purpose: the task, sample, evaluation and commit stores of a session run their SQL in its transactions.
    """

    def __init__(self, settings: Table, scope: Mapping[str, str] | None = None) -> None:
        self._settings = ScopedTable(settings, dict(scope or {}))

    @abstractmethod
    def _transaction(self, *, write: bool) -> AbstractContextManager[Connection]:
        """Supply one connection with the isolation and local serialization needed. A write scope serializes the
        writers of the scenario across connections. An adapter that joins an outer transaction leaves its end to
        that transaction's owner."""

    @abstractmethod
    def _write_if_absent(
        self,
        connection: Connection,
        table: Table,
        values: Mapping[str, object] | Sequence[Mapping[str, object]],
    ) -> bool:
        """Insert one or more rows, ignoring duplicate keys; report any insertion. Adapters must return an accurate
        result without assuming that every driver gives the INSERT rowcount."""

    def read_settings(self) -> ScenarioSettings:
        """The scenario's settings; defaults when none are stored."""
        with self._transaction(write=False) as connection:
            return self.read_settings_in(connection, self._settings)

    @staticmethod
    def read_settings_in(connection: Connection, settings: ScopedTable) -> ScenarioSettings:
        """Read a store's settings from the same snapshot that selected its generation."""
        table = settings.table
        rows = connection.execute(select(table.c.name, table.c.value_json).where(settings.condition()))
        values = {name: json.loads(value_json) for name, value_json in rows}
        return ScenarioSettings(
            owner_change_step=values.get("owner_change_step"),
            artifact_evaluation=values.get("artifact_evaluation"),
            activation=values.get("activation"),
            owner=values.get("owner"),
            serving_config=ServingConfig.from_json(values.get("serving_config", {})),
            serves=values.get("serves", True),
            samples_config=values.get("samples_config", {}),
            recipe=values.get("recipe"),
        )

    @staticmethod
    def advance_owner_change_in(
        connection: Connection, settings: ScopedTable, expected: ScenarioSettings
    ) -> ScenarioSettings | None:
        """Advance only the marker. The caller holds the settings writer lock until commit."""
        table = settings.table
        current = SQLScenarioDatabase.read_settings_in(connection, settings)
        changed = current.after_owner_step(expected)
        if changed is None:
            return None
        marker = settings.condition() & (table.c.name == "owner_change_step")
        if changed.owner_change_step is None:
            connection.execute(delete(table).where(marker))
        else:
            connection.execute(update(table).where(marker).values(value_json=json.dumps(changed.owner_change_step)))
        return changed

    def write_settings(self, settings: ScenarioSettings) -> None:
        """Replace the stored settings in one transaction; a ``None`` setting, a true ``serves`` and an empty
        ``samples_config`` are not stored."""
        table = self._settings.table
        values = {
            "owner_change_step": settings.owner_change_step,
            "artifact_evaluation": (
                None if settings.artifact_evaluation is None else dict(settings.artifact_evaluation)
            ),
            "activation": None if settings.activation is None else dict(settings.activation),
            "owner": settings.owner,
            "serving_config": settings.serving_config.to_json() or None,
            "serves": None if settings.serves else False,
            "samples_config": dict(settings.samples_config) or None,
            "recipe": None if settings.recipe is None else dict(settings.recipe),
        }
        rows = [
            {**self._settings.scope, "name": name, "value_json": json.dumps(value, ensure_ascii=False)}
            for name, value in values.items()
            if value is not None
        ]
        with self._transaction(write=True) as connection:
            connection.execute(table.delete().where(self._settings.condition()))
            if rows:
                connection.execute(table.insert(), rows)
