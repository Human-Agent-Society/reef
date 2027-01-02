"""Table helpers that every SQL store uses: a table restricted to one store's namespace (``ScopedTable``), and
the batches of values that fit in one SQL ``IN`` list (``batches``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from sqlalchemy import Table, and_, bindparam, true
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

    def bound_condition(self) -> ColumnElement[bool]:
        """``condition`` for a statement that is built once: ``scope_values`` gives the values of its parameters."""
        return and_(true(), *(self.table.c[key] == bindparam(f"scope_{key}") for key in self.scope))

    @property
    def scope_values(self) -> dict[str, str]:
        return {f"scope_{key}": value for key, value in self.scope.items()}
