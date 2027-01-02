"""The connections of the PostgreSQL stores wait for the answers that somebody reads, and keep what SQLAlchemy promises."""

from contextlib import suppress
from itertools import pairwise

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import Column, Integer, MetaData, Table, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.schema import CreateSchema

from reef.storage.sql.postgres_engine import NO_ANSWER, postgres_engine
from reef.storage.sql.setup import postgres_url


@pytest.fixture
def engine(postgres_config):
    url, schema = postgres_config
    opened = postgres_engine(postgres_url(url))
    with opened.begin() as connection:
        connection.execute(CreateSchema(schema, if_not_exists=True))
        numbers(schema).create(connection)
    yield opened, numbers(schema)
    opened.dispose()


def numbers(schema: str) -> Table:
    """A table that refuses the same number twice."""
    return Table("number", MetaData(schema=schema), Column("id", Integer, primary_key=True), Column("seen", Integer))


def waits(engine, tmp_path, work) -> int:
    """How often ``work``, which gets an open connection, waits for the server: the times that the server answers."""
    with engine.connect() as connection:
        libpq = connection.connection.driver_connection.pgconn
        path = tmp_path / "trace"
        with path.open("wb") as file:
            libpq.trace(file.fileno())
            try:
                work(connection)
            finally:
                libpq.untrace()
        lines = [line.split("\t") for line in path.read_text().splitlines()]
        senders = [line[1] for line in lines if len(line) > 1 and line[1] in "FB"]
    return sum(before == "F" and after == "B" for before, after in pairwise(senders))


def test_a_transaction_waits_only_for_the_answers_that_are_read(engine, tmp_path) -> None:
    pool, table = engine

    def write(connection) -> None:
        with connection.begin():
            connection.execute(select(func.pg_advisory_xact_lock(1)), execution_options=NO_ANSWER)
            assert connection.scalar(select(func.count()).select_from(table)) == 0
            connection.execute(insert(table).values(id=1, seen=0), execution_options=NO_ANSWER)
            connection.execute(
                insert(table), [{"id": 2, "seen": 0}, {"id": 3, "seen": 0}], execution_options=NO_ANSWER
            )
            connection.execute(update(table).values(seen=1), execution_options=NO_ANSWER)

    assert waits(pool, tmp_path, write) == 2
    with pool.connect() as connection:
        assert connection.execute(select(table.c.id, table.c.seen).order_by(table.c.id)).all() == [
            (1, 1),
            (2, 1),
            (3, 1),
        ]

    def read(connection) -> None:
        connection.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)
        with connection.begin():
            assert connection.scalar(select(func.count()).select_from(table)) == 3

    assert waits(pool, tmp_path, read) == 1


@pytest.mark.parametrize("after_read", [False, True])
def test_a_connection_that_the_server_closed_is_replaced_when_it_is_borrowed(engine, after_read) -> None:
    pool, _ = engine
    options = {"isolation_level": "REPEATABLE READ", "postgresql_readonly": True} if after_read else {}
    with pool.connect().execution_options(**options) as connection, connection.begin():
        process = connection.scalar(select(func.pg_backend_pid()))
    with pool.connect() as other:
        borrowed = other.scalar(select(func.pg_backend_pid()))
        assert borrowed == process
        with postgres_engine(pool.url).connect() as killer:
            killer.execute(select(func.pg_terminate_backend(process, 5000)))
        other.invalidate()
    with pool.connect() as first:
        process = first.scalar(select(func.pg_backend_pid()))
    with postgres_engine(pool.url).connect() as killer:
        assert killer.scalar(select(func.pg_terminate_backend(process, 5000)))
    with pool.connect() as replaced:
        assert replaced.scalar(select(func.pg_backend_pid())) != process


STEPS = st.lists(
    st.tuples(
        st.sampled_from(["insert", "insert two", "update", "count", "savepoint"]), st.integers(0, 3), st.booleans()
    ),
    max_size=6,
)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.tuples(STEPS, st.booleans()), max_size=3))
def test_statements_without_an_answer_leave_what_answered_ones_leave(engine, transactions) -> None:
    """The same transactions, with and without ``NO_ANSWER``: each commits or fails as a whole in both, and the table is
    the same after each. A savepoint that ends with an error takes back its own statements only."""
    pool, table = engine

    def run(connection, steps, answered: bool) -> None:
        options = {} if answered else NO_ANSWER
        for kind, number, fails in steps:
            match kind:
                case "insert":
                    connection.execute(insert(table).values(id=number, seen=0), execution_options=options)
                case "insert two":
                    rows = [{"id": number + 10, "seen": 0}, {"id": number + 11, "seen": 0}]
                    connection.execute(insert(table), rows, execution_options=options)
                case "update":
                    connection.execute(
                        update(table).where(table.c.id == number).values(seen=table.c.seen + 1),
                        execution_options=options,
                    )
                case "count":
                    connection.scalar(select(func.count()).select_from(table))
                case _:
                    with suppress(IntegrityError, ZeroDivisionError), connection.begin_nested():
                        connection.execute(insert(table).values(id=number, seen=9), execution_options=options)
                        # The rule of ``NO_ANSWER``: the error must show before the savepoint ends.
                        connection.scalar(select(1))
                        if fails:
                            raise ZeroDivisionError

    outcomes = []
    for answered in (True, False):
        with pool.begin() as connection:
            connection.execute(text(f"TRUNCATE {table.fullname}"))
        seen = []
        for steps, stops in transactions:
            try:
                with pool.begin() as connection:
                    run(connection, steps, answered)
                    if stops:
                        raise KeyError
                end = "committed"
            except DBAPIError:
                end = "refused"
            except KeyError:
                end = "stopped"
            with pool.connect() as connection:
                rows = connection.execute(select(table.c.id, table.c.seen).order_by(table.c.id)).all()
            # An error that nobody waited for does not show in a transaction that stops anyway.
            seen.append(("stopped" if stops else end, rows))
        outcomes.append(seen)
    assert outcomes[0] == outcomes[1]
