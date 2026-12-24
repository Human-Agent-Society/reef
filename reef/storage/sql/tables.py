"""Table helpers that every SQL store uses: a table restricted to one store's namespace (``ScopedTable``), and
the batches of values that fit in one SQL ``IN`` list (``batches``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Table, and_, true
from sqlalchemy.sql.elements import ColumnElement

#: The most values in one SQL ``IN`` list, below the variable limit of every supported SQLite build.
IN_LIST_SIZE = 500


def batches[T](values: Iterable[T], size: int = IN_LIST_SIZE) -> Iterable[list[T]]:
    """``values`` in order, in lists of at most ``size``."""
    batch: list[T] = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def item_row_batches(values: Sequence[Mapping[str, Any]]) -> Iterable[list[Mapping[str, Any]]]:
    """``values`` in lists that one statement can hold: a row takes one variable for each of its columns, so a
    list holds at most ``IN_LIST_SIZE`` divided by the columns of a row."""
    columns = len(values[0]) if values else 1
    return batches(values, max(1, IN_LIST_SIZE // columns))


@dataclass(frozen=True)
class ScopedTable:
    """One table of a database, and the namespace of one store in it.

    Values: ``table`` is a SQLAlchemy table. ``scope`` maps column names of
    ``table`` to values; every name in ``scope`` is a column of ``table``, and
    the constructor checks it. ``scope`` is empty for a table without a
    namespace, and it names ``storage_id`` for a table that has that column.

    Purpose: a SQL adapter makes it for one store. The store restricts each
    operation to the rows whose columns equal ``scope`` (``condition``) and
    writes ``scope`` into each row it inserts.
    """

    table: Table
    scope: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.scope) - set(self.table.c.keys())
        if unknown:
            raise ValueError(f"the scope names columns that {self.table.name} does not have: {sorted(unknown)!r}")

    def condition(self) -> ColumnElement[bool]:
        """Select the rows of this store: every column in ``scope`` equals its value."""
        return and_(true(), *(self.table.c[key] == value for key, value in self.scope.items()))
