"""The statements that a SQL storage builds once (``Statements``)."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import cast

from sqlalchemy import Executable


class Statements:
    """The frequent statements of one database, each built at its first use: to build a statement takes longer than to run
    it, and SQLAlchemy keeps only the SQL.

    ``built`` maps the form of a statement to the statement. A form starts with a name of its own and holds all that
    changes the SQL.
    """

    def __init__(self) -> None:
        self.built: dict[tuple[Hashable, ...], Executable] = {}

    def get[E: Executable](self, form: tuple[Hashable, ...], build: Callable[[], E]) -> E:
        """The statement ``form``, which ``build`` makes at its first use. So ``build`` must read no value of one call, and
        give each of them a ``bindparam``. Two threads can build it at once, and both are right."""
        found = self.built.get(form)
        if found is None:
            found = self.built[form] = build()
        return cast(E, found)


__all__ = ["Statements"]
