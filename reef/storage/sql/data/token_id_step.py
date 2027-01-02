"""The schema step before the one-time migration of token IDs, and the refusal of data that it has not converted.

Before version 15 of the data tables, ``call_json`` of a trajectory node held the IDs of the whole prompt. The step
``SeparateTokenIds`` upgrades the tables and makes ``MIGRATION_TABLE`` when they hold nodes. ``TokenIdMigration`` then
moves the IDs of each node into ``tokens_json``, and drops the table. While the table exists, a store opens only to
migrate (``refuse_unmigrated``), and an earlier Reef refuses version 15, so no service reads partly migrated data.
"""

from __future__ import annotations

from sqlalchemy import BigInteger, Column, MetaData, Table, Text, insert, inspect, select
from sqlalchemy.engine import Connection

from reef.protocol.base import ReefError
from reef.storage.sql.schema_upgrades import SchemaStep

#: Its one row names the last node that the migration converted, in the order of ``owner`` and ``node_sequence``.
MIGRATION_TABLE = "data_token_id_migration"


def migration_table(schema: str | None) -> Table:
    """``MIGRATION_TABLE`` in the SQL schema ``schema``."""
    return Table(
        MIGRATION_TABLE,
        MetaData(schema=schema),
        Column("owner", Text, nullable=False),
        Column("node_sequence", BigInteger, nullable=False),
    )


class SeparateTokenIds(SchemaStep):
    """Version 14 to 15 of the data tables: ``data_record_node`` gets ``tokens_json`` and ``token_marks``. When it has
    nodes, ``MIGRATION_TABLE`` is made, and ``TokenIdMigration`` converts them afterwards."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        nodes = Table("data_record_node", MetaData(schema=schema), Column("owner", Text))
        present = {column["name"] for column in inspect(connection).get_columns("data_record_node", schema)}
        name = connection.dialect.identifier_preparer.format_table(nodes)
        for column in ("tokens_json", "token_marks"):
            if column not in present:
                connection.exec_driver_sql(f"ALTER TABLE {name} ADD COLUMN {column} TEXT")
        if connection.execute(select(nodes.c.owner).limit(1)).first() is not None:
            progress = migration_table(schema)
            progress.create(connection)
            connection.execute(insert(progress).values(owner="", node_sequence=0))


def refuse_unmigrated(connection: Connection, schema: str | None) -> None:
    """``ReefError`` while the tables hold calls that the migration has not converted. The caller's transaction rolls
    back, so the tables stay as they were."""
    if inspect(connection).has_table(MIGRATION_TABLE, schema=schema):
        raise ReefError(
            "the data store holds calls in the format of an earlier Reef. Stop every Reef service, back up the "
            "database and the segments, and run `reef migrate` with the configuration of this deployment"
        )


__all__ = ["MIGRATION_TABLE", "SeparateTokenIds", "migration_table", "refuse_unmigrated"]
