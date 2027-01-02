"""``served_models`` in the coordination tables (``SQLServedModels``): the SQL implementation of
``reef.storage.coordination.served_models``."""

from __future__ import annotations

import json
import logging
import math
import uuid
from collections.abc import Collection, Mapping, Sequence
from typing import cast

from sqlalchemy import (
    ColumnElement,
    Integer,
    String,
    and_,
    bindparam,
    delete,
    exists,
    insert,
    literal_column,
    not_,
    or_,
    select,
)
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.sql.dml import ReturningInsert

from reef.core.messages import EmptyMessage
from reef.core.serving import ServedArtifact
from reef.core.work.inference import (
    AUTOMATIC_RETRIES,
    INFERENCE_OWNER_QUEUE,
    RECOVERY,
    REPLACED,
    SERVE_KIND_CONTRACT,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    ScenarioModel,
    ScheduledStop,
    ServePayload,
    ServeResult,
    serving_serial_key,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.served_models import ControlLeaseConflictError, ServedModelsWriter, ServingRequests
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import COMMIT_BEFORE_FLUSH, SERVED_SEQUENCE, SequenceCounter
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_rows import item_from_row
from reef.storage.sql.postgres_engine import FLUSH_AFTER
from reef.storage.sql.tables import IN_LIST_SIZE, batches

logger = logging.getLogger(__name__)


def served_from_row(row: RowMapping) -> ServedArtifact:
    return ServedArtifact(row["artifact_id"], row["url"], row["model_name"])


class SQLServedModels(ServedModelsWriter, ServingRequests):
    """Read and change serving work and routes in one coordination database.

    Values: ``work`` and the control ``lease`` share the same ``database`` and its ``tables``.
    Control selects requests under its lease. The inference worker completes each request
    or stop under both its work claim and its inference lease. The checks and writes use
    one transaction so a route change and its work result commit together.
    """

    def __init__(self, work: SQLWorkQueue, lease: SQLControlLease) -> None:
        if work.database is not lease.database:
            raise ValueError("serving work and the control lease must share a coordination database")
        self.work = work
        self.lease = lease
        self.database = work.database
        self.tables = self.database.tables

    def begin_request(self, scenario: str, served: ServedArtifact, *, require_artifact: bool = True) -> str | None:
        calls = self.tables.serving_request

        def build() -> ReturningInsert[str]:
            table = self.tables.served_model
            conditions = [
                table.c.scenario == bindparam("call_scenario"),
                table.c.url == bindparam("call_url"),
                table.c.model_name == bindparam("call_model"),
            ]
            if require_artifact:
                conditions.append(table.c.artifact_id == bindparam("call_artifact"))
            binding = select(bindparam("call_id", type_=String), table.c.url, table.c.model_name).where(*conditions)
            binding = binding.limit(literal_column("1", Integer))
            if self.database.locks_rows:
                # PostgreSQL's shared row lock orders admission against withdrawal (DELETE). SQLite
                # serializes writes. Neither holds a connection during inference.
                binding = binding.with_for_update(read=True)
            return insert(calls).from_select(["id", "url", "model_name"], binding).returning(calls.c.id)

        admit = self.database.statements.get(("begin request", require_artifact), build)
        bound = {
            "call_id": uuid.uuid4().hex,
            "call_scenario": scenario,
            "call_url": served.url,
            "call_model": served.model_name,
        }
        if require_artifact:
            bound["call_artifact"] = served.artifact_id
        # PostgreSQL can wait for a DELETE and miss the replacement row inserted by the same publication. It looks again
        # on a fresh snapshot before it refuses the call.
        for _ in range(2 if self.database.locks_rows else 1):
            with self.database.connection(write=not self.database.commits_statements) as connection:
                admitted = connection.execute(admit, bound, execution_options=FLUSH_AFTER).scalar()
            if admitted is not None:
                return admitted
        return None

    def end_request(self, request_id: str) -> None:
        table = self.tables.serving_request
        try:
            with self.database.connection(write=not self.database.commits_statements) as connection:
                end = self.database.statements.get(
                    ("end request",),
                    lambda: (
                        delete(table)
                        .where(table.c.id == bindparam("call_id"))
                        .returning(*([COMMIT_BEFORE_FLUSH] if self.database.releases_before_flush else [table.c.id]))
                    ),
                )
                connection.execute(end, {"call_id": request_id})
                # A call that a crash brings back ends at the stop deadline, as one of a replica that crashed.
                self.database.forgo_disk(connection)
        except (SQLAlchemyError, ReefError, OSError):
            # A failed cleanup must not turn a completed request or evaluation into a retry.
            logger.warning("Could not release an inference call. The stop deadline still applies.")

    def has_requests(self, served: ServedArtifact) -> bool:
        table = self.tables.serving_request
        with self.database.read() as connection:
            return bool(
                connection.scalar(
                    select(exists().where(table.c.url == served.url, table.c.model_name == served.model_name))
                )
            )

    def request_in(self, connection: Connection, scenario: str) -> WorkItem | None:
        table = self.tables.work_item
        row = (
            connection.execute(
                select(table)
                .where(table.c.queue == SERVING_QUEUE, table.c.kind == SERVING_KIND, table.c.scenario == scenario)
                .order_by(table.c.created_sequence.desc())
                .limit(1)
            )
            .mappings()
            .first()
        )
        return None if row is None else item_from_row(row)

    def current_request(self, scenario: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.request_in(connection, scenario)

    def current_requests(self, scenarios: Sequence[str]) -> dict[str, WorkItem]:
        table = self.tables.work_item
        requests: dict[str, WorkItem] = {}
        try:
            with self.database.read() as connection:
                # Each newest sequence is the first row of one scenario in the index by queue, scenario and sequence,
                # as in ``request_in``: older requests, which a scenario keeps for days, are not read. A lookup binds
                # five values with its limit, so a statement takes a fifth of the values of a list of ``IN_LIST_SIZE``.
                for batch in batches(scenarios, IN_LIST_SIZE // 5):
                    newest = [
                        select(table.c.created_sequence)
                        .where(
                            table.c.queue == SERVING_QUEUE, table.c.kind == SERVING_KIND, table.c.scenario == scenario
                        )
                        .order_by(table.c.created_sequence.desc())
                        .limit(1)
                        .scalar_subquery()
                        for scenario in batch
                    ]
                    sequences = {
                        scenario: sequence
                        for scenario, sequence in zip(batch, connection.execute(select(*newest)).one(), strict=True)
                        if sequence is not None
                    }
                    if not sequences:
                        continue
                    rows = connection.execute(
                        select(table).where(
                            table.c.queue == SERVING_QUEUE, table.c.created_sequence.in_(sorted(sequences.values()))
                        )
                    ).mappings()
                    for row in rows.all():
                        if sequences.get(row["scenario"]) != row["created_sequence"]:
                            continue
                        try:
                            requests[row["scenario"]] = item_from_row(row)
                        except (ValueError, TypeError):
                            # Left out: the publish of that scenario reads its request alone, and fails alone.
                            logger.exception("could not read the serving request of scenario %s", row["scenario"])
        except SQLAlchemyError:
            # As from a store that cannot read them all at once: the caller reads the request of each scenario alone.
            logger.exception("could not read the serving requests of %d scenarios at once", len(scenarios))
            return {}
        return requests

    def request(
        self,
        scenario: str,
        payload: ServePayload,
        *,
        control_lease_number: int,
        stop_delay_seconds: float = 0.0,
        retry_failed: bool = False,
        automatic_retries: int = 0,
        now: float | None = None,
    ) -> WorkItem:
        require_text(scenario, "scenario")
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        if isinstance(automatic_retries, bool) or not isinstance(automatic_retries, int) or automatic_retries < 0:
            raise ValueError("automatic_retries must be a non-negative integer")
        moment = self.database.moment(now)
        payload_json = canonical_json(payload.to_json())
        if payload.redeploy is None and not retry_failed:
            with self.database.read() as connection:
                current = self.request_in(connection, scenario)
                if (
                    current is not None
                    and canonical_json(SERVE_KIND_CONTRACT.payload_of(current).without_redeploy().to_json())
                    == payload_json
                ):
                    self.checked(connection, control_lease_number)
                    return current
        table = self.tables.work_item
        with (
            self.work.changes(SERVING_QUEUE) as (connection, counters),
            self.database.served_counter(connection) as served_counter,
        ):
            self.checked(connection, control_lease_number)
            current = self.request_in(connection, scenario)
            # Whether the new item retries the failed current item of the same payload.
            retried = False
            if (
                current is not None
                and payload.redeploy is None
                and canonical_json(SERVE_KIND_CONTRACT.payload_of(current).without_redeploy().to_json())
                == payload_json
            ):
                if not (retry_failed and current.state == "failed"):
                    return current
                retried = True
            waiting = connection.execute(
                select(table).where(
                    table.c.queue == SERVING_QUEUE,
                    table.c.kind == SERVING_KIND,
                    table.c.scenario == scenario,
                    table.c.state == "queued",
                )
            ).mappings()
            for row in waiting.all():
                self.work.rows.write_item(
                    connection,
                    counters,
                    item_from_row(row),
                    moment,
                    state="failed",
                    error=REPLACED,
                    ended_at=moment,
                )
            sequence = counters.next(SERVING_QUEUE)
            item = self.work.rows.append_item(
                connection,
                SERVE_KIND_CONTRACT.new_work(
                    SERVING_QUEUE,
                    f"serve:{sequence}",
                    scenario,
                    SERVING_KIND,
                    payload,
                    serial_key=serving_serial_key(scenario),
                ),
                sequence,
                moment,
            )
            if retried and automatic_retries:
                metadata = canonical_json({AUTOMATIC_RETRIES: automatic_retries})
                item = self.work.rows.write_item(connection, counters, item, moment, metadata_json=metadata)
            if payload.request is not None:
                return item
            self.write_routes(connection, served_counter, scenario, {}, moment + stop_delay_seconds)
            self.write_serving_config(connection, served_counter, scenario, {})
            traffic = self.tables.traffic_weights
            connection.execute(delete(traffic).where(traffic.c.scenario == scenario))
            return self.work.rows.finish_item(connection, counters, item, moment, ServeResult({}).to_json())

    def replaces_route(self, connection: Connection, newest: WorkItem, models: Mapping[str, ServedArtifact]) -> bool:
        """Whether superseded work that serves ``models`` must publish: ``models`` lacks a published route of the
        scenario of ``newest``, its newest request. Never for work that started nothing, or after a withdrawal."""
        if not models or SERVE_KIND_CONTRACT.payload_of(newest).request is None:
            return False
        table = self.tables.served_model
        rows = connection.execute(select(table).where(table.c.scenario == newest.scenario)).mappings().all()
        return not {served_from_row(row) for row in rows} <= set(models.values())

    def write_routes(
        self,
        connection: Connection,
        counter: SequenceCounter,
        scenario: str,
        models: Mapping[str, ServedArtifact],
        stop_after: float,
    ) -> None:
        """Replace a scenario's routes and schedule unreferenced old routes in the caller's transaction."""
        table = self.tables.served_model
        rows = connection.execute(select(table).where(table.c.scenario == scenario)).mappings().all()
        previous = {row["name"]: served_from_row(row) for row in rows}
        if previous == models:
            return
        connection.execute(delete(table).where(table.c.scenario == scenario))
        for name, served in models.items():
            connection.execute(
                insert(table).values(scenario=scenario, name=require_text(name, "model name"), **served.to_json())
            )
        self.schedule_unreferenced(connection, counter, set(previous.values()) - set(models.values()), stop_after)
        counter.next()

    def write_serving_config(
        self, connection: Connection, counter: SequenceCounter, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> None:
        """Make ``serving_config`` the scenario's override in the caller's transaction; an empty one removes it."""
        table = self.tables.serving_config
        stored = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        value_json = canonical_json(dict(serving_config)) if serving_config else None
        if stored == value_json:
            return
        connection.execute(delete(table).where(table.c.scenario == scenario))
        if value_json is not None:
            connection.execute(insert(table).values(scenario=scenario, value_json=value_json))
        counter.next()

    def schedule_unreferenced(
        self,
        connection: Connection,
        counter: SequenceCounter,
        models: set[ServedArtifact],
        stop_after: float,
    ) -> None:
        """Schedule stops for ``models`` that no published route names."""
        table = self.tables.served_model
        for served in models:
            referenced = connection.execute(
                select(table.c.scenario)
                .where(
                    table.c.url == served.url,
                    table.c.model_name == served.model_name,
                )
                .limit(1)
            ).first()
            if referenced is None:
                stops = self.tables.scheduled_stop
                connection.execute(delete(stops).where(*self.stop_condition(served)))
                connection.execute(insert(stops).values(stop_after=stop_after, **served.to_json()))
                counter.next()

    def complete_request(
        self,
        item: WorkItem,
        worker_id: str,
        models: Mapping[str, ServedArtifact],
        *,
        serving_config: Mapping[str, JsonValue],
        stop_delay_seconds: float,
        owner: WorkItem,
        now: float | None = None,
    ) -> WorkItem:
        if item.queue != SERVING_QUEUE or item.kind != SERVING_KIND:
            raise ValueError("only serving work can publish routes")
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        moment = self.database.moment(now)
        with self.work.changes(SERVING_QUEUE) as (connection, counters):
            self.checked_owner(connection, owner, worker_id, moment)
            held = self.work.rows.held(connection, item.queue, item.id, worker_id, moment, claim=item)
            current = self.request_in(connection, item.scenario)
            result = ServeResult({})
            with self.database.served_counter(connection) as served_counter:
                if current is not None and (current.id == item.id or self.replaces_route(connection, current, models)):
                    self.write_routes(connection, served_counter, item.scenario, models, moment + stop_delay_seconds)
                    self.write_serving_config(connection, served_counter, item.scenario, serving_config)
                    result = ServeResult(models)
                else:
                    self.schedule_unreferenced(
                        connection, served_counter, set(models.values()), moment + stop_delay_seconds
                    )
            return self.work.rows.finish_item(connection, counters, held, moment, result.to_json())

    def complete_stop(
        self,
        item: WorkItem,
        worker_id: str,
        stop: ScheduledStop,
        *,
        owner: WorkItem,
        now: float | None = None,
    ) -> WorkItem:
        if item.queue != SERVING_QUEUE or item.kind != STOP_SERVING_KIND:
            raise ValueError("only serving cleanup work can complete a stop")
        moment = self.database.moment(now)
        with self.work.changes(SERVING_QUEUE) as (connection, counters):
            self.checked_owner(connection, owner, worker_id, moment)
            held = self.work.rows.held(connection, item.queue, item.id, worker_id, moment, claim=item)
            with self.database.served_counter(connection) as served_counter:
                deleted = connection.execute(
                    delete(self.tables.scheduled_stop).where(
                        *self.stop_condition(stop.served), self.tables.scheduled_stop.c.stop_after == stop.stop_after
                    )
                ).rowcount
                if deleted:
                    served_counter.next()
                    # A crashed replica can leave a call behind until the normal stop deadline.
                    # Never clear calls on an endpoint that has since been published again.
                    routes = self.tables.served_model
                    calls = self.tables.serving_request
                    stops = self.tables.scheduled_stop
                    connection.execute(
                        delete(calls).where(
                            calls.c.url == stop.served.url,
                            calls.c.model_name == stop.served.model_name,
                            ~exists().where(routes.c.url == calls.c.url, routes.c.model_name == calls.c.model_name),
                            ~exists().where(stops.c.url == calls.c.url, stops.c.model_name == calls.c.model_name),
                        )
                    )
                return self.work.rows.finish_item(connection, counters, held, moment, EmptyMessage().to_json())

    def checked_owner(self, connection: Connection, owner: WorkItem, worker_id: str, now: float) -> None:
        """Check the inference owner's lease and attempt inside the serving transaction."""
        if owner.queue != INFERENCE_OWNER_QUEUE or owner.kind != INFERENCE_OWNER_QUEUE:
            raise ValueError("the inference owner must hold an inference-owner item")
        self.work.rows.held(connection, owner.queue, owner.id, worker_id, now, claim=owner)

    def recover_completed(
        self,
        owner: WorkItem,
        worker_id: str,
        *,
        stop_delay_seconds: float,
        kept: Collection[ServedArtifact],
        now: float | None = None,
    ) -> None:
        if not math.isfinite(stop_delay_seconds) or stop_delay_seconds < 0:
            raise ValueError("stop_delay_seconds must be finite and non-negative")
        moment = self.database.moment(now)
        table = self.tables.work_item
        newer = table.alias("newer_serving")
        latest = select(table).where(
            table.c.queue == SERVING_QUEUE,
            table.c.kind == SERVING_KIND,
            not_(
                exists(
                    select(newer.c.item_id).where(
                        newer.c.queue == SERVING_QUEUE,
                        newer.c.kind == SERVING_KIND,
                        newer.c.scenario == table.c.scenario,
                        newer.c.created_sequence > table.c.created_sequence,
                    )
                )
            ),
        )
        with (
            self.work.changes(SERVING_QUEUE) as (connection, counters),
            self.database.served_counter(connection) as served_counter,
        ):
            self.checked_owner(connection, owner, worker_id, moment)
            for row in connection.execute(latest).mappings().all():
                current = item_from_row(row)
                served = self.tables.served_model
                routes = connection.execute(select(served).where(served.c.scenario == current.scenario)).mappings()
                staying = {row["name"]: route for row in routes if (route := served_from_row(row)) in kept}
                self.write_routes(connection, served_counter, current.scenario, staying, moment + stop_delay_seconds)
                if current.state != "finished":
                    continue
                selected = SERVE_KIND_CONTRACT.payload_of(current)
                if selected.request is None:
                    continue
                sequence = counters.next(SERVING_QUEUE)
                recovery = self.work.rows.append_item(
                    connection,
                    SERVE_KIND_CONTRACT.new_work(
                        SERVING_QUEUE,
                        f"serve:{sequence}",
                        current.scenario,
                        SERVING_KIND,
                        selected.without_redeploy(),
                        serial_key=serving_serial_key(current.scenario),
                    ),
                    sequence,
                    moment,
                )
                self.work.rows.write_item(
                    connection, counters, recovery, moment, metadata_json=canonical_json({RECOVERY: True})
                )

    def checked(self, connection: Connection, control_lease_number: int) -> None:
        current = self.lease.number_in(connection)
        if current != control_lease_number:
            raise ControlLeaseConflictError(
                f"control lease number {control_lease_number} is not the current number {current}"
            )

    def read(self, key: ScenarioModel) -> ServedArtifact | None:
        table = self.tables.served_model
        with self.database.read() as connection:
            row = (
                connection.execute(select(table).where(table.c.scenario == key.scenario, table.c.name == key.name))
                .mappings()
                .first()
            )
        return None if row is None else served_from_row(row)

    def read_scenario(self, scenario: str) -> Mapping[str, ServedArtifact]:
        table = self.tables.served_model
        with self.database.read() as connection:
            rows = connection.execute(select(table).where(table.c.scenario == scenario)).mappings().all()
        return {row["name"]: served_from_row(row) for row in rows}

    def read_serving_config(self, scenario: str) -> Mapping[str, JsonValue]:
        table = self.tables.serving_config
        with self.database.read() as connection:
            value_json = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        return {} if value_json is None else cast(dict[str, JsonValue], json.loads(value_json))

    def read_traffic_weights(self, scenario: str) -> Mapping[str, int]:
        table = self.tables.traffic_weights
        with self.database.read() as connection:
            value_json = connection.execute(select(table.c.value_json).where(table.c.scenario == scenario)).scalar()
        return {} if value_json is None else cast(dict[str, int], json.loads(value_json))

    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int], *, control_lease_number: int) -> None:
        table = self.tables.traffic_weights
        with self.database.write_served() as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(table.c.scenario == scenario))
            if weights:
                connection.execute(insert(table).values(scenario=scenario, value_json=canonical_json(dict(weights))))
            counter.next()

    def changed_sequence(self) -> int:
        with self.database.read() as connection:
            return int(
                connection.execute(
                    select(self.tables.sequence.c.value).where(self.tables.sequence.c.id == SERVED_SEQUENCE)
                ).scalar_one()
            )

    def write(self, key: ScenarioModel, served: ServedArtifact, *, control_lease_number: int) -> None:
        table = self.tables.served_model
        with self.database.write_served() as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(table.c.scenario == key.scenario, table.c.name == key.name))
            connection.execute(insert(table).values(scenario=key.scenario, name=key.name, **served.to_json()))
            counter.next()

    def delete(self, key: ScenarioModel, *, control_lease_number: int) -> ServedArtifact | None:
        table = self.tables.served_model
        condition = and_(table.c.scenario == key.scenario, table.c.name == key.name)
        with self.database.write_served() as (connection, counter):
            self.checked(connection, control_lease_number)
            row = connection.execute(select(table).where(condition)).mappings().first()
            if row is None:
                return None
            connection.execute(delete(table).where(condition))
            counter.next()
            return served_from_row(row)

    def schedule_stop(self, stop: ScheduledStop, *, control_lease_number: int) -> None:
        table = self.tables.scheduled_stop
        served = stop.served
        with self.database.write_served() as (connection, counter):
            self.checked(connection, control_lease_number)
            connection.execute(delete(table).where(*self.stop_condition(served)))
            connection.execute(insert(table).values(stop_after=stop.stop_after, **served.to_json()))
            counter.next()

    def stop_condition(self, served: ServedArtifact) -> tuple[ColumnElement[bool], ...]:
        table = self.tables.scheduled_stop
        return (
            table.c.artifact_id == served.artifact_id,
            table.c.url == served.url,
            table.c.model_name == served.model_name,
        )

    def due_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        table = self.tables.scheduled_stop
        with self.database.read() as connection:
            rows = (
                connection.execute(select(table).where(table.c.stop_after <= now).order_by(table.c.stop_after))
                .mappings()
                .all()
            )
        return tuple(ScheduledStop(served_from_row(row), float(row["stop_after"])) for row in rows)

    def due_or_idle_stops(self, now: float) -> tuple[ScheduledStop, ...]:
        table, calls = self.tables.scheduled_stop, self.tables.serving_request
        # Grouping the calls first reads them once, not once per stop, and gives each stop at most one row.
        busy = select(calls.c.url, calls.c.model_name).distinct().subquery("busy")
        query = (
            select(table)
            .outerjoin(busy, and_(busy.c.url == table.c.url, busy.c.model_name == table.c.model_name))
            .where(or_(table.c.stop_after <= now, busy.c.url.is_(None)))
            .order_by(table.c.stop_after)
        )
        with self.database.read() as connection:
            rows = connection.execute(query).mappings().all()
        return tuple(ScheduledStop(served_from_row(row), float(row["stop_after"])) for row in rows)

    def all_served(self) -> frozenset[ServedArtifact]:
        with self.database.read() as connection:
            rows = connection.execute(select(self.tables.served_model)).mappings().all()
        return frozenset(served_from_row(row) for row in rows)


__all__ = ["SQLServedModels"]
