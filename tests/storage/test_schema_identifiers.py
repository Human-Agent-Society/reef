"""PostgreSQL identifier-length and uniqueness checks for SQL schemas."""

from __future__ import annotations

import re

from sqlalchemy import Column, MetaData, String, Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from reef.storage.sql.coordination.schema import coordination_tables
from reef.storage.sql.data.schema import data_tables
from reef.storage.sql.scenario.commits import commit_table
from reef.storage.sql.scenario.evaluations import (
    evaluation_digest_table,
    evaluation_pending_activation_table,
    evaluation_progress_table,
    evaluation_recipe_call_table,
    evaluation_start_table,
    evaluation_stop_reason_table,
    evaluation_table,
)
from reef.storage.sql.scenario.samples import stage_record_log_table, stage_record_table
from reef.storage.sql.scenario.state_documents import generated_task_tables, state_document_table


PG_MAX_IDENTIFIER_LENGTH = 63
COLLIDING_TEST_SCHEMA = "reef_test_498e8fd85af74bffbc6c6a76b9918872"
CREATE_INDEX_RE = re.compile(r"CREATE (?:UNIQUE )?INDEX (\S+)")


def compiled_index_names(metadata: MetaData) -> list[str]:
    dialect = postgresql.dialect()
    names: list[str] = []
    for table in metadata.sorted_tables:
        for index in table.indexes:
            ddl = str(CreateIndex(index).compile(dialect=dialect))
            match = CREATE_INDEX_RE.search(ddl)
            assert match is not None, f"Could not parse index name from DDL: {ddl}"
            names.append(match.group(1).strip('"'))
    return names


def build_all_metadata(schema: str) -> list[tuple[str, MetaData]]:
    coordination_md = MetaData(schema=schema)
    coordination_tables(coordination_md, sqlite=False)

    data_md = MetaData(schema=schema)
    data_tables(data_md, sqlite=False)

    scenario_md = MetaData(schema=schema)
    Table("scenario_stores", scenario_md, Column("id", String(32), primary_key=True))
    fk = f"{schema}.scenario_stores.id"
    commit_table(scenario_md, foreign_key=fk)
    stage_record_table(scenario_md, foreign_key=fk)
    stage_record_log_table(scenario_md, foreign_key=fk)
    state_document_table(scenario_md, foreign_key=fk)
    generated_task_tables(scenario_md, foreign_key=fk)
    evaluation_table(scenario_md, foreign_key=fk)
    evaluation_digest_table(scenario_md)
    evaluation_recipe_call_table(scenario_md)
    evaluation_stop_reason_table(scenario_md)
    evaluation_pending_activation_table(scenario_md)
    evaluation_progress_table(scenario_md)
    evaluation_start_table(scenario_md, foreign_key=fk)

    return [
        ("coordination", coordination_md),
        ("data", data_md),
        ("scenario", scenario_md),
    ]


def test_postgres_index_names_fit_and_do_not_collide() -> None:
    """Every compiled PostgreSQL index name must be <= 63 chars and unique per schema."""
    for schema in (COLLIDING_TEST_SCHEMA, "s" * PG_MAX_IDENTIFIER_LENGTH):
        for group, metadata in build_all_metadata(schema):
            names = compiled_index_names(metadata)
            assert names, f"Expected indexes for {group}"
            for name in names:
                assert (
                    len(name) <= PG_MAX_IDENTIFIER_LENGTH
                ), f"{group} index name exceeds {PG_MAX_IDENTIFIER_LENGTH} chars in schema {schema!r}: {name!r}"
            duplicates = {name for name in names if names.count(name) > 1}
            assert (
                not duplicates
            ), f"{group} index name collision in schema {schema!r}: {sorted(duplicates)} (all: {sorted(names)})"
