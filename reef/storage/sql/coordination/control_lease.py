"""The control lease in the coordination tables (``SQLControlLease``): the SQL implementation of
``reef.storage.coordination.control_lease``."""

from __future__ import annotations

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from reef.protocol.base import require_text
from reef.storage.coordination.control_lease import ControlLease, ControlLeaseState
from reef.storage.sql.coordination.database import CoordinationDatabase


class SQLControlLease(ControlLease):
    """The control lease as the one row of ``control_lease``. Its times are those of the database
    (``CoordinationDatabase.current_time``), so control instances on hosts with different clocks agree on its end."""

    def __init__(self, database: CoordinationDatabase, *, lease_seconds: float = 30.0) -> None:
        super().__init__(lease_seconds=lease_seconds)
        self.database = database
        self.table = database.tables.control_lease

    def held(self, connection: Connection) -> ControlLeaseState | None:
        query = select(self.table).where(self.table.c.id == 1)
        if self.database.locks_rows:
            query = query.with_for_update()
        row = connection.execute(query).mappings().first()
        if row is None:
            return None
        return ControlLeaseState(row["instance_id"], int(row["number"]), float(row["expires_at"]))

    def write_state(self, connection: Connection, state: ControlLeaseState, *, existed: bool) -> ControlLeaseState:
        values = {"instance_id": state.instance_id, "number": state.number, "expires_at": state.expires_at}
        if existed:
            connection.execute(update(self.table).where(self.table.c.id == 1).values(**values))
        else:
            connection.execute(insert(self.table).values(id=1, **values))
        return state

    def acquire(self, instance_id: str, *, now: float | None = None) -> ControlLeaseState | None:
        require_text(instance_id, "instance_id")
        moment = self.database.moment(now)
        try:
            with self.database.connection(write=True) as connection:
                held = self.held(connection)
                if held is not None and held.instance_id == instance_id and held.expires_at >= moment:
                    number = held.number
                elif held is None or held.expires_at < moment:
                    number = 1 if held is None else held.number + 1
                else:
                    return None
                state = ControlLeaseState(instance_id, number, moment + self.lease_seconds)
                return self.write_state(connection, state, existed=held is not None)
        except IntegrityError:
            # Another instance took the first lease in the same moment: its row is there now, so this take lost.
            return None

    def extend(self, instance_id: str, *, now: float | None = None) -> ControlLeaseState | None:
        moment = self.database.moment(now)
        with self.database.connection(write=True) as connection:
            held = self.held(connection)
            if held is None or held.instance_id != instance_id:
                return None
            return self.write_state(
                connection, ControlLeaseState(instance_id, held.number, moment + self.lease_seconds), existed=True
            )

    def release(self, instance_id: str, *, now: float | None = None) -> bool:
        moment = self.database.moment(now)
        with self.database.connection(write=True) as connection:
            held = self.held(connection)
            if held is None or held.instance_id != instance_id or held.expires_at < moment:
                return False
            self.write_state(connection, ControlLeaseState(instance_id, held.number, moment), existed=True)
            return True

    def number_in(self, connection: Connection) -> int:
        """The current lease number, held against takeover until this transaction ends; 0 before the first take."""
        query = select(self.table.c.number).where(self.table.c.id == 1)
        if self.database.locks_rows:
            query = query.with_for_update()
        number = connection.execute(query).scalar()
        return 0 if number is None else int(number)

    def current(self) -> ControlLeaseState | None:
        with self.database.read() as connection:
            row = connection.execute(select(self.table).where(self.table.c.id == 1)).mappings().first()
        if row is None:
            return None
        return ControlLeaseState(row["instance_id"], int(row["number"]), float(row["expires_at"]))


__all__ = ["SQLControlLease"]
