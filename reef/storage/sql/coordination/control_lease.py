"""The control lease in the coordination tables (``SQLControlLease``): the SQL implementation of
``reef.storage.coordination.control_lease``."""

from __future__ import annotations

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from reef.protocol.base import require_text
from reef.storage.coordination.control_lease import ControlLease, ControlLeaseState
from reef.storage.sql.coordination.database import CoordinationDatabase
from reef.storage.sql.coordination.holder_lock import HolderLock


class SQLControlLease(ControlLease):
    """The control lease as the one row of ``control_lease``. Its times are those of the database
    (``CoordinationDatabase.current_time``), so control instances on hosts with different clocks agree on its end.

    ``holder_lock`` is the lock that the holder keeps when the store is a SQLite file, and None otherwise. An instance
    that finds the holder's process ended by it takes the lease before its end."""

    def __init__(self, database: CoordinationDatabase, *, lease_seconds: float = 30.0) -> None:
        super().__init__(lease_seconds=lease_seconds)
        self.database = database
        self.table = database.tables.control_lease
        self.holder_lock = None if database.holder_lock_path is None else HolderLock(database.holder_lock_path)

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
        lock = self.holder_lock
        if lock is None or lock.descriptor is not None:
            # Without a lock, or with its own, this process knows nothing of another one that ended.
            return self.take_row(instance_id, now=now, ended=None)
        ended = lock.take()
        state = None
        try:
            state = self.take_row(instance_id, now=now, ended=ended)
            if state is not None:
                lock.write_name(instance_id)
        finally:
            if state is None:
                lock.release()
        return state

    def take_row(self, instance_id: str, *, now: float | None, ended: str | None) -> ControlLeaseState | None:
        """``acquire`` in the table. ``ended`` names an instance whose process is known to have ended, so its lease does
        not hold."""
        moment = self.database.moment(now)
        try:
            with self.database.connection(write=True) as connection:
                held = self.held(connection)
                if held is not None and held.instance_id == instance_id and held.expires_at >= moment:
                    number = held.number
                elif held is None or held.expires_at < moment or held.instance_id == ended:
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
            is_holder = held is not None and held.instance_id == instance_id and held.expires_at >= moment
            if held is not None and is_holder:
                self.write_state(connection, ControlLeaseState(instance_id, held.number, moment), existed=True)
        # The lock ends after the row: another instance that gets it finds a lease that ended.
        if self.holder_lock is not None:
            self.holder_lock.forget(instance_id)
        return is_holder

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
