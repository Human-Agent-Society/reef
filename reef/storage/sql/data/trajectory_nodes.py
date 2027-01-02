"""The trajectory nodes of the data store's record items (``TrajectoryNodes``, RFC #1054), and the bytes that
evicting records frees with their nodes (``EvictionSizes``).

This module has no SQLite, filesystem, or scenario lifecycle dependencies.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain, product
from math import prod
from typing import Any, NamedTuple

from sqlalchemy import (
    BigInteger,
    Column,
    Index,
    Integer,
    MetaData,
    Select,
    String,
    Table,
    Text,
    Update,
    bindparam,
    func,
    literal_column,
    select,
    update,
)
from sqlalchemy.engine import Connection, Result, RowMapping
from sqlalchemy.sql.elements import ColumnElement

from reef.core.trajectory.atif_calls import AtifCall, CallShape, atif_entries, atif_reply, call_shape
from reef.core.trajectory.index import CallKey, ParentCandidate, best_parent, reply_sha256
from reef.core.trajectory.payloads import atif_agent
from reef.protocol.base import JsonValue, ReefError
from reef.storage.data.segments import SegmentLine, SegmentPartition
from reef.storage.sql.data.entry_marks import entry_marks, marks_of, read_entry_marks, same_entries
from reef.storage.sql.data.token_ids import (
    CallTokenIds,
    StoredTokenIds,
    attach_token_ids,
    detach_token_ids,
    read_marks,
    stored_token_ids,
)
from reef.storage.sql.postgres_engine import NO_ANSWER
from reef.storage.sql.statements import Statements
from reef.storage.sql.tables import IN_LIST_SIZE, ScopedTable, batches

#: The columns that place a row's content in a segment, NULL for content in the row itself.
SEGMENT_COLUMNS = ("segment_id", "segment_offset", "segment_length")
#: The longest prefixes of a new call that ``TrajectoryNodes.candidates`` looks up first. A turn of an agent adds one
#: message for each tool result and one for the reply, so the call before it is nearly always among them.
PROBED_PREFIXES = 16


def row_line(row: RowMapping) -> SegmentLine | None:
    """The segment line of a row with the ``SEGMENT_COLUMNS``, or None for a row that holds its own content."""
    if row["segment_id"] is None:
        return None
    return SegmentLine(row["segment_id"], int(row["segment_offset"]), int(row["segment_length"]))


def trajectory_node_table(metadata: MetaData, name: str, *scope_columns: Column[str], segments: bool = False) -> Table:
    """Define the node table of ``TrajectoryNodes`` in ``metadata``, named ``name``.

    ``scope_columns`` are the columns of a store's namespace: none in a database of one store, ``storage_id`` in the
    PostgreSQL record database, ``owner`` in the data store. Each node is unique by them and ``node_sequence``, and
    an index finds the nodes of a scenario by ``list_sha256``. With ``segments``, the table also has the
    ``SEGMENT_COLUMNS``, and ``entries_json``, ``call_json`` and ``tokens_json`` are NULL in a node that a segment holds.
    """
    scope_names = [column.name for column in scope_columns]
    segment_columns = (
        (
            Column("segment_id", Text),
            Column("segment_offset", BigInteger),
            Column("segment_length", BigInteger),
            Index(f"{name}_by_segment", *scope_names, "segment_id"),
        )
        if segments
        else ()
    )
    return Table(
        name,
        metadata,
        *scope_columns,
        Column("node_sequence", BigInteger, primary_key=True, autoincrement=False),
        Column("parent_sequence", BigInteger),
        Column("scenario", Text, nullable=False),
        Column("agent_record_id", Text, nullable=False),
        Column("entry_count", BigInteger, nullable=False),
        Column("list_sha256", String(64), nullable=False),
        Column("reply_count", BigInteger, nullable=False),
        Column("reply_sha256", String(64)),
        Column("entries_json", Text, nullable=segments),
        Column("shape_json", Text),
        Column("call_json", Text, nullable=segments),
        Column("tokens_json", Text),
        Column("token_marks", Text),
        Column("inherited_count", BigInteger),
        Column("entry_marks", Text),
        Column("body_bytes", BigInteger, nullable=False),
        Column("record_count", BigInteger, nullable=False),
        *segment_columns,
        Index(f"{name}_by_request_sequence", *scope_names, "scenario", "list_sha256", "node_sequence"),
        Index(f"{name}_by_reply_sequence", *scope_names, "scenario", "list_sha256", "reply_sha256", "node_sequence"),
        Index(f"{name}_by_record", *scope_names, "scenario", "agent_record_id"),
    )


class EntryPart(NamedTuple):
    """The first ``length`` of the entries in ``entries_json``, a part of the entries of a path."""

    entries_json: str
    length: int


def first_entries(parts: tuple[EntryPart, ...], count: int) -> tuple[EntryPart, ...]:
    """The first ``count`` entries of ``parts``, in parts."""
    kept: list[EntryPart] = []
    for part in parts:
        if count <= 0:
            break
        kept.append(part._replace(length=min(part.length, count)))
        count -= part.length
    return tuple(kept)


class NodeContent(NamedTuple):
    """What the trajectory nodes hold for one record's payload: its entries, in parts from the nodes on its path, the
    ``shape_json`` of its root, and the ``call_json`` and the token IDs of its own node."""

    entry_parts: tuple[EntryPart, ...]
    shape_json: str
    call_json: str
    token_ids: CallTokenIds | None = None

    def atif_call(self) -> AtifCall:
        """The record's ATIF call, parsed anew, so that no two records share an object."""
        entries = tuple(entry for part in self.entry_parts for entry in json.loads(part.entries_json)[: part.length])
        shape = json.loads(self.shape_json)
        call = json.loads(self.call_json)
        if self.token_ids is not None:
            call = attach_token_ids(call, self.token_ids)
        return AtifCall(
            CallShape(**shape["shape"]),
            entries,
            shape["agent"],
            tuple(call["reply"]),
            call["call"],
        )


def trajectory_json(value: object) -> str:
    """Keep object order in stored content. Templates print schemas and arguments in that order, while
    comparisons and digests use canonical JSON."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class NodeTexts(NamedTuple):
    """The content of one trajectory node, as its columns or its segment line hold it. ``shape_json`` is None for a
    node with a parent, and ``tokens_json`` for a call without token IDs."""

    entries_json: str
    shape_json: str | None
    call_json: str
    tokens_json: str | None

    def size(self) -> int:
        """The UTF-8 length of these values, the ``body_bytes`` of the node."""
        return sum(len(text.encode("utf-8")) for text in self if text is not None)

    def line(self) -> str:
        """The segment line of the node: one JSON object of these values. It has no ``tokens`` without token IDs."""
        tokens = "" if self.tokens_json is None else f',"tokens":{self.tokens_json}'
        return f'{{"call":{self.call_json},"entries":{self.entries_json},"shape":{self.shape_json or "null"}{tokens}}}'

    @classmethod
    def of_line(cls, line: str) -> NodeTexts:
        """The content of the node whose segment line is ``line``."""
        node = json.loads(line)
        return cls(
            trajectory_json(node["entries"]),
            None if node["shape"] is None else trajectory_json(node["shape"]),
            trajectory_json(node["call"]),
            trajectory_json(node["tokens"]) if "tokens" in node else None,
        )


@dataclass(frozen=True)
class NewNode:
    """The node of one record to add: its sequence, scenario and record ID, and its payload with that payload's key,
    shape, ``call_json`` and token IDs (``node_call``).

    Purpose: a store gives these to ``TrajectoryNodes.append_many`` when it writes records. All but the sequence
    depend on the record alone, so a store can make them before it takes a lock.
    """

    node_sequence: int
    scenario: str
    agent_record_id: str
    payload: Mapping[str, Any]
    key: CallKey
    shape: CallShape
    call_json: str
    token_ids: CallTokenIds | None = None
    #: The ``agent_record_id`` of the node that the record says it follows (``declared_parent``), or None.
    declared_parent: str | None = None


def hashes_of(wanted: Iterable[tuple[NewNode, Sequence[str]]]) -> list[str]:
    """The distinct hashes that ``wanted`` names for its nodes, sorted."""
    return sorted({value for _, values in wanted for value in values})


def node_call(payload: Mapping[str, Any], shape: CallShape) -> tuple[str, CallTokenIds | None]:
    """The ``call_json`` of the node of ``payload``, which is its reply entries and call fields without token IDs, and
    the token IDs."""
    reply, call = atif_reply(payload, shape)
    values: dict[str, JsonValue] = {"reply": [[*entries] for entries in reply], "call": call}
    detached = detach_token_ids(values)
    return (trajectory_json(values), None) if detached is None else (trajectory_json(detached[0]), detached[1])


@dataclass(frozen=True)
class TrajectoryNodes:
    """The trajectory nodes of one store's records, in one scoped node table (RFC #1054).

    Values: ``nodes`` is a ``ScopedTable`` whose table has the columns ``node_sequence``, ``parent_sequence``,
    ``scenario``, ``agent_record_id``, ``entry_count``, ``inherited_count``, ``entry_marks``, ``list_sha256``,
    ``reply_count``, ``reply_sha256``, ``entries_json``, ``shape_json``, ``call_json``, ``body_bytes`` and
    ``record_count``. Each row of the scope is
    the node of one record whose payload has a message list, keyed by the record's sequence, which no later record
    reuses. The node holds the record's ATIF call (``reef.core.trajectory.atif_calls.atif_call``):

    * ``parent_sequence`` is ``NULL`` or a node of the scope with the same ``scenario`` and the same trajectory
      hash, a smaller sequence and an ``entry_count`` at most this node's. ``entry_count`` counts the entries of a
      node and ``list_sha256`` is the call's ``CallKey.list_sha256`` (``reef.core.trajectory.index``).
    * The entries of a node are the first ``inherited_count`` entries of its parent, followed by the JSON list
      ``entries_json``. Two requests with one hash can have messages that differ in what the hash leaves out, so a
      node inherits only entries that are equal (``reef.storage.sql.data.entry_marks``), and ``entry_marks`` are the
      marks of its own. In the nodes of an earlier Reef both are NULL: such a node inherits all entries of its
      parent, and no node inherits from it.
    * The shape and the tools of a node are those of its root: ``shape_json`` of a root is the JSON of the call's
      ``shape`` and ``agent``, and ``shape_json`` of any other node is ``NULL``.
    * ``call_json`` is the JSON of the call's ``reply`` and ``call``: its reply and its other request and response
      fields. Its token IDs are not in it (``reef.storage.sql.data.token_ids``).
    * ``tokens_json`` and ``token_marks`` are NULL, or the ``StoredTokenIds`` of the call's token IDs.
    * ``reply_count`` and ``reply_sha256`` are those of the call's ``CallKey``.
    * ``body_bytes`` is the UTF-8 length of ``entries_json``, ``shape_json``, ``call_json`` and ``tokens_json``.
    * ``record_count`` is 1 while the node's record is stored, plus the number of child nodes. A node whose count
      reaches 0 is deleted, so a node stays while a stored record needs its entries.

    ``statements`` holds the frequent statements of the database.
    ``segments`` is None, or the segment partition of a table with the ``SEGMENT_COLUMNS``. There, a node whose
    ``entries_json`` is NULL keeps its ``NodeTexts`` in a segment line.

    Purpose: a SQL store makes it for its scope. The store adds a node when it writes a record (``append``), reads the
    ATIF calls of records back (``contents``) and releases the nodes of records that it deletes (``release``), in
    the same transaction. Writers of one scope must be serialized. A writer can read the candidate parents before it
    takes the lock (``candidates``), and ``append_many`` then keeps the ones still stored.
    """

    nodes: ScopedTable
    segments: SegmentPartition | None = None
    statements: Statements = field(default_factory=Statements)

    def append(
        self,
        connection: Connection,
        node_sequence: int,
        scenario: str,
        agent_record_id: str,
        payload: Mapping[str, Any],
        key: CallKey,
    ) -> None:
        """Add the node of the record at ``node_sequence``, whose payload ``payload`` has the key ``key``.

        The parent is the node of ``scenario`` that ``best_parent`` chooses among the nodes whose ``list_sha256``
        is one of the key's prefix hashes. Equal requests share their oldest copy. A longer request takes the
        longest stored prefix, preferring a resent reply and then the newest. The node converts only the request
        values after its parent's to ATIF. A node without a parent keeps the shape and the tools.
        """
        shape = call_shape(payload)
        if shape is None:
            raise ValueError(f"record {agent_record_id!r} has no message list, so it has no trajectory node")
        self.append_many(
            connection,
            [NewNode(node_sequence, scenario, agent_record_id, payload, key, shape, *node_call(payload, shape))],
        )

    def candidates(
        self, connection: Connection, new_nodes: Sequence[NewNode]
    ) -> dict[tuple[str, str], list[ParentCandidate]]:
        """The stored nodes among which ``best_parent`` finds the parent of each of ``new_nodes``, by ``(scenario,
        list_sha256)``. Of the nodes of a new node's scenario with its longest stored prefix, these are the newest and
        the newest whose reply the request resends, the oldest for an equal request, and each node with the
        record ID that it declares as its parent,
        which is a candidate when its request is a prefix of the new node's own.

        A call mostly extends the call before it by a few messages, so the ``PROBED_PREFIXES`` longest prefixes of
        each new node are looked up first, and the others only for a new node without a match. An agent that runs the
        same task again and again stores many nodes with one request, and the database leaves out all but the ones
        above. The number of statements grows only with the number of distinct hashes that are looked up.

        A store can read them before it takes the lock of the scope. For calls that require a unique reply,
        it reads under the lock and keeps both extremes of each matching prefix and reply to detect ties.
        """
        nodes = self.nodes.table.c
        candidates: dict[tuple[str, str], list[ParentCandidate]] = {}
        scoped = [node for node in new_nodes if node.key.require_unique_reply]
        ordinary = [node for node in new_nodes if not node.key.require_unique_reply]
        if scoped:
            self.add_unique_replies(connection, candidates, scoped)
        probed = [(node, node.key.prefix_sha256[-PROBED_PREFIXES:]) for node in ordinary]
        by_prefix = (nodes.scenario, nodes.list_sha256)
        self.add_extreme(connection, candidates, by_prefix, {nodes.list_sha256: hashes_of(probed)}, new_nodes)
        unmatched = [
            (node, node.key.prefix_sha256[:-PROBED_PREFIXES])
            for node, prefixes in probed
            if not any((node.scenario, prefix) in candidates for prefix in prefixes)
        ]
        self.add_extreme(connection, candidates, by_prefix, {nodes.list_sha256: hashes_of(unmatched)}, new_nodes)
        self.add_resent(connection, candidates, ordinary)
        # A retry reuses the first stored copy. Keep the newest too, since a longer request in the
        # same batch can need it. No extra read for conversations that only extend a prompt.
        repeated = sorted(
            {node.key.list_sha256 for node in ordinary if (node.scenario, node.key.list_sha256) in candidates}
        )
        self.add_extreme(connection, candidates, by_prefix, {nodes.list_sha256: repeated}, new_nodes, oldest=True)
        # Two stored nodes can have one record ID: a record that is written again after a purge, while a child keeps
        # the old node. ``best_parent`` takes the first of them, so each is read, also when one was read above.
        declared = sorted({node.declared_parent for node in new_nodes if node.declared_parent is not None})
        self.add_extreme(connection, candidates, (nodes.node_sequence,), {nodes.agent_record_id: declared}, new_nodes)
        return candidates

    def add_extreme(
        self,
        connection: Connection,
        candidates: dict[tuple[str, str], list[ParentCandidate]],
        group: Sequence[ColumnElement[Any]],
        wanted: Mapping[ColumnElement[str], Sequence[str]],
        new_nodes: Sequence[NewNode],
        *,
        oldest: bool = False,
    ) -> None:
        """Add to ``candidates`` the newest (or oldest) of the stored nodes with the same values of ``group``, among those of the
        scenarios of ``new_nodes`` that have one of the values of ``wanted`` in each of its columns. When the new
        nodes have their sequences, only the nodes before the first of them count."""
        table = self.nodes.table
        scenarios = sorted({node.scenario for node in new_nodes})
        # Inside the lock of the scope, the new nodes have their sequences (``append_many``). A node that another
        # writer stored with a later sequence is no parent, so it must not hide the newest older node of its group.
        first_sequence = min((node.node_sequence for node in new_nodes), default=0)
        aggregate = func.min if oldest else func.max
        selected_sequence: ColumnElement[Any] = aggregate(table.c.node_sequence)
        if first_sequence:
            # The bound filters the aggregate, so that the rows are still found by the values of ``wanted``. As a
            # condition of the rows it is a range of the primary key, and SQLite then reads every earlier node of
            # the scope to find the few that have these values.
            selected_sequence = aggregate(table.c.node_sequence).filter(table.c.node_sequence < first_sequence)
        # The lists of one statement share the variable limit of SQLite that ``IN_LIST_SIZE`` keeps.
        size = IN_LIST_SIZE // (1 + len(wanted))
        for scenario_batch, *value_batches in product(
            batches(scenarios, size), *(batches(values, size) for values in wanted.values())
        ):
            if (
                len(scenario_batch) == 1
                and table.c.list_sha256 in wanted
                and prod(map(len, value_batches)) <= PROBED_PREFIXES * 2
            ):
                rows = self.probe(
                    connection, scenario_batch[0], tuple(wanted), list(product(*value_batches)), first_sequence, oldest
                )
            else:
                selected = (
                    select(selected_sequence)
                    .where(
                        self.nodes.condition(),
                        table.c.scenario.in_(scenario_batch),
                        *(column.in_(batch) for column, batch in zip(wanted, value_batches, strict=True)),
                    )
                    .group_by(*group)
                )
                rows = connection.execute(
                    self.parent_columns().where(self.nodes.condition(), table.c.node_sequence.in_(selected))
                )
            for scenario, list_sha256, sequence, count, reply_count, reply, record_id in rows:
                found = ParentCandidate(int(sequence), int(count), int(reply_count), reply, record_id)
                same_request = candidates.setdefault((scenario, list_sha256), [])
                if found not in same_request:
                    same_request.append(found)

    def parent_columns(self) -> Select[str, str, int, int, int, str, str]:
        """The columns of a ``ParentCandidate``, after the two of its key."""
        nodes = self.nodes.table.c
        return select(
            nodes.scenario,
            nodes.list_sha256,
            nodes.node_sequence,
            nodes.entry_count,
            nodes.reply_count,
            nodes.reply_sha256,
            nodes.agent_record_id,
        )

    def probe(
        self,
        connection: Connection,
        scenario: str,
        columns: tuple[ColumnElement[str], ...],
        keys: Sequence[tuple[str, ...]],
        first_sequence: int,
        oldest: bool,
    ) -> Result[str, str, int, int, int, str, str]:
        """``add_extreme`` for the few ``keys`` of the usual lookup, of one conversation, each a value of each of
        ``columns``. A grouped MIN or MAX can scan every retry. This looks each key up alone, at one end of a covering
        index."""
        nodes = self.nodes.table.c

        def build() -> Select[str, str, int, int, int, str, str]:
            lookup = select(nodes.node_sequence).where(
                self.nodes.bound_condition(), nodes.scenario == bindparam("scenario")
            )
            if first_sequence:
                lookup = lookup.where(nodes.node_sequence < bindparam("first_sequence"))
            order = nodes.node_sequence.asc() if oldest else nodes.node_sequence.desc()
            lookups = [
                lookup.where(*(column == bindparam(f"{column.key}_{number}") for column in columns))
                .order_by(order)
                .limit(literal_column("1", Integer))
                .scalar_subquery()
                for number in range(len(keys))
            ]
            return self.parent_columns().where(self.nodes.bound_condition(), nodes.node_sequence.in_(lookups))

        names = tuple(column.key for column in columns)
        form = ("probe nodes", *self.nodes.scope, names, len(keys), bool(first_sequence), oldest)
        bound: dict[str, object] = {**self.nodes.scope_values, "scenario": scenario}
        if first_sequence:
            bound["first_sequence"] = first_sequence
        for number, values in enumerate(keys):
            bound |= {f"{name}_{number}": value for name, value in zip(names, values, strict=True)}
        return connection.execute(self.statements.get(form, build), bound)

    def add_unique_replies(
        self,
        connection: Connection,
        candidates: dict[tuple[str, str], list[ParentCandidate]],
        new_nodes: Sequence[NewNode],
    ) -> None:
        """Find strict continuations. An equal request cannot resend a reply. Probe the recent prefixes first,
        then earlier ones only if no recent prefix has a matching reply, including an ambiguous match."""
        recent: list[tuple[NewNode, str, int]] = []
        for node in new_nodes:
            count = node.key.entry_count
            recent.extend(
                (node, node.key.prefix_sha256[i - 1], i) for i in range(max(1, count - PROBED_PREFIXES), count)
            )
        self.add_replies(connection, candidates, recent, detect_ties=True)
        earlier: list[tuple[NewNode, str, int]] = []
        for node in new_nodes:
            end = node.key.entry_count - PROBED_PREFIXES
            if end <= 1 or any(
                node.key.continues(i, found.reply_count, found.reply_sha256)
                for i in range(end, node.key.entry_count)
                for found in candidates.get((node.scenario, node.key.prefix_sha256[i - 1]), ())
            ):
                continue
            earlier.extend((node, node.key.prefix_sha256[i - 1], i) for i in range(1, end))
        self.add_replies(connection, candidates, earlier, detect_ties=True)

    def add_resent(
        self,
        connection: Connection,
        candidates: dict[tuple[str, str], list[ParentCandidate]],
        new_nodes: Sequence[NewNode],
    ) -> None:
        """Add to ``candidates``, for each of ``new_nodes`` whose request goes on after its longest stored prefix, the
        newest node with that prefix whose reply is what follows. It looks only when the newest node with the prefix
        has another reply."""
        following: list[tuple[NewNode, str, int]] = []
        for node in new_nodes:
            stored = (
                (entry_count, prefix, candidates[node.scenario, prefix][0])
                for entry_count, prefix in reversed(list(enumerate(node.key.prefix_sha256, 1)))
                if (node.scenario, prefix) in candidates
            )
            entry_count, prefix, newest = next(stored, (node.key.entry_count, "", None))
            if (
                newest is not None
                and entry_count < node.key.entry_count
                and not node.key.continues(entry_count, newest.reply_count, newest.reply_sha256)
            ):
                following.append((node, prefix, entry_count))
        self.add_replies(connection, candidates, following, detect_ties=False)

    def add_replies(
        self,
        connection: Connection,
        candidates: dict[tuple[str, str], list[ParentCandidate]],
        following: Sequence[tuple[NewNode, str, int]],
        *,
        detect_ties: bool,
    ) -> None:
        """Fetch matching replies. The earliest and latest distinguish one match from any number of duplicates."""
        nodes = self.nodes.table.c
        # A part of ``following`` has at most a third of ``IN_LIST_SIZE`` scenarios and prefixes, so the statements of
        # the lookup grow with the number of calls, not with the product of their scenarios, prefixes and replies.
        for part in batches(following, IN_LIST_SIZE // 3):
            prefixes = sorted({prefix for _, prefix, _ in part})
            reply_counts: dict[str, set[int]] = {}
            first, first_prefix, start = part[0]
            remaining = first.key.entry_count - start
            if len(part) == 1 and remaining <= PROBED_PREFIXES:
                # A reply can use at most the remaining entries of this request. Probe those lengths
                # directly instead of enumerating every earlier retry to find distinct lengths.
                reply_counts[first_prefix] = set(range(1, remaining + 1))
            else:
                for prefix, reply_count in connection.execute(
                    select(nodes.list_sha256, nodes.reply_count)
                    .where(
                        self.nodes.condition(),
                        nodes.scenario.in_(sorted({node.scenario for node, _, _ in part})),
                        nodes.list_sha256.in_(prefixes),
                        nodes.reply_count > 0,
                    )
                    .distinct()
                ):
                    reply_counts.setdefault(prefix, set()).add(int(reply_count))
            replies = {
                reply_sha256([value.form for value in node.key.request[entry_count : entry_count + reply_count]])
                for node, prefix, entry_count in part
                for reply_count in reply_counts.get(prefix, ())
                if entry_count + reply_count <= node.key.entry_count
            }
            for oldest in (False, True) if detect_ties else (False,):
                self.add_extreme(
                    connection,
                    candidates,
                    (nodes.scenario, nodes.list_sha256, nodes.reply_sha256),
                    {nodes.list_sha256: prefixes, nodes.reply_sha256: sorted(replies)},
                    [node for node, _, _ in part],
                    oldest=oldest,
                )

    def append_many(
        self,
        connection: Connection,
        new_nodes: Sequence[NewNode],
        read: Mapping[tuple[str, str], Sequence[ParentCandidate]] | None = None,
    ) -> None:
        """Add ``new_nodes``, in sequence order, with a number of statements that does not grow with their count.

        The parent of each is as ``append`` gives, also among the earlier ones of ``new_nodes``. ``read`` is None, or
        the ``candidates`` of ``new_nodes`` that the caller read before it took the lock of the scope. When one of
        them was released in between, a child must not refer to it, and the candidates are read again; the ones of the
        first read that are still stored stay. A node stored in between with a later sequence is not a parent, so a new
        node can get a shorter parent. Its entries are still complete.
        """
        if not new_nodes:
            return
        table = self.nodes.table
        marked: dict[int, RowMapping] = {}
        if read is None:
            candidates = self.candidates(connection, new_nodes)
        else:
            read_sequences = {found.sequence for found_list in read.values() for found in found_list}
            # A call has few candidates, and its parent is one of them: read what the parent needs at once.
            marked = self.marked_nodes(connection, read_sequences)
            stored = set(marked)
            candidates = {
                key: [found for found in found_list if found.sequence in stored] for key, found_list in read.items()
            }
            if stored != read_sequences:
                # A released node can hide an older one of its request, so the candidates are read again. A node that
                # a writer stored in between can hide a stored one of the first read in turn, so those stay.
                for key, found_list in self.candidates(connection, new_nodes).items():
                    kept = candidates.setdefault(key, [])
                    kept.extend(found for found in found_list if found not in kept)
        # ``best_parent`` takes the first candidate with a declared ID: the nodes of one request are in arrival order.
        for found_list in candidates.values():
            found_list.sort(key=lambda found: found.sequence)
        values: list[dict[str, Any]] = []
        children: dict[int, int] = {}
        token_ids: dict[int, tuple[int | None, CallTokenIds]] = {}
        marks = {node.node_sequence: marks_of(node.payload, node.key, node.shape) for node in new_nodes}
        for node in new_nodes:
            shape = node.shape
            # A reader goes over the nodes in sequence order, so a parent comes before its child. A writer that took
            # a later sequence can store a node of the same request before this write reads the candidates again.
            parent: ParentCandidate | None
            copies = candidates.get((node.scenario, node.key.list_sha256)) if node.key.entry_count else None
            if (
                copies
                and not node.declared_parent
                and not node.key.require_unique_reply
                and copies[0].sequence < node.node_sequence
            ):
                parent = copies[0]
            else:
                parent = best_parent(
                    node.key,
                    (
                        found
                        for prefix in node.key.prefix_sha256
                        for found in candidates.get((node.scenario, prefix), ())
                        if found.sequence < node.node_sequence
                    ),
                    node.declared_parent,
                )
            shape_json = None
            if parent is None:
                agent = atif_agent(node.payload["tools"], shape.provider) if shape.has_tools else None
                shape_json = trajectory_json({"shape": shape.as_json(), "agent": agent})
            if node.token_ids is not None:
                token_ids[node.node_sequence] = (None if parent is None else parent.sequence, node.token_ids)
            values.append(
                {
                    **self.nodes.scope,
                    "node_sequence": node.node_sequence,
                    "parent_sequence": None if parent is None else parent.sequence,
                    "scenario": node.scenario,
                    "agent_record_id": node.agent_record_id,
                    "entry_count": node.key.entry_count,
                    "list_sha256": node.key.list_sha256,
                    "reply_count": node.key.reply_count,
                    "reply_sha256": node.key.reply_sha256,
                    "shape_json": shape_json,
                    "call_json": node.call_json,
                    "record_count": 1,
                }
            )
            if parent is not None:
                children[parent.sequence] = children.get(parent.sequence, 0) + 1
            candidates.setdefault((node.scenario, node.key.list_sha256), []).append(
                ParentCandidate(
                    node.node_sequence,
                    node.key.entry_count,
                    node.key.reply_count,
                    node.key.reply_sha256,
                    node.agent_record_id,
                )
            )
        stored_ids = self.stored_token_ids(connection, token_ids)
        inherited = self.inherited_entries(connection, values, marks, marked)
        for node, row in zip(new_nodes, values, strict=True):
            start = inherited[node.node_sequence]
            row["inherited_count"] = start
            row["entry_marks"] = entry_marks(marks[node.node_sequence], start)
            row["entries_json"] = trajectory_json(atif_entries(node.payload, node.shape, start))
            texts = NodeTexts(row["entries_json"], row["shape_json"], row["call_json"], None)
            sequence = row["node_sequence"]
            row.update(token_columns(texts, stored_ids[sequence] if sequence in token_ids else None))
        insert = self.statements.get(("insert nodes",), lambda: table.insert().inline())
        connection.execute(insert, values, execution_options=NO_ANSWER)
        # A parent that is new in this call gets its children here too. Most parents have one child, so this is
        # usually one statement.
        by_count: dict[int, list[int]] = {}
        for sequence, count in children.items():
            by_count.setdefault(count, []).append(sequence)

        def build() -> Update:
            named = table.c.node_sequence.in_(bindparam("sequences", expanding=True))
            counted = table.c.record_count + bindparam("children", type_=BigInteger)
            return update(table).where(self.nodes.bound_condition(), named).values(record_count=counted)

        count_children = self.statements.get(("count children", *self.nodes.scope), build)
        for count, sequences in by_count.items():
            for batch in batches(sequences):
                bound = {**self.nodes.scope_values, "children": count, "sequences": batch}
                connection.execute(count_children, bound, execution_options=NO_ANSWER)

    def marked_nodes(self, connection: Connection, sequences: Collection[int]) -> dict[int, RowMapping]:
        """The stored nodes of ``sequences``, by sequence, with what ``inherited_entries`` needs of a parent."""
        table = self.nodes.table

        def build() -> Select[tuple[object, ...]]:
            columns = (table.c.node_sequence, table.c.parent_sequence, table.c.inherited_count, table.c.entry_marks)
            named = table.c.node_sequence.in_(bindparam("sequences", expanding=True))
            return select(*columns).where(self.nodes.bound_condition(), named)

        query = self.statements.get(("marked nodes", *self.nodes.scope), build)
        nodes: dict[int, RowMapping] = {}
        for batch in batches(sorted(sequences)):
            found = connection.execute(query, {**self.nodes.scope_values, "sequences": batch}).mappings()
            nodes.update((int(row["node_sequence"]), row) for row in found)
        return nodes

    def inherited_entries(
        self,
        connection: Connection,
        rows: Sequence[Mapping[str, Any]],
        marks: Mapping[int, Sequence[str]],
        marked: Mapping[int, RowMapping],
    ) -> dict[int, int]:
        """How many entries each new node of ``rows`` inherits from its parent, by sequence: the longest start that is
        equal in both. ``marks`` holds the ``marks_of`` each new node, and ``marked`` the ``marked_nodes`` that the
        caller read.

        Nearly every call finds it in the marks of its parent. Only a request that changed earlier than the entries
        that its parent stores itself needs the nodes above."""
        parents = {int(row["parent_sequence"]) for row in rows if row["parent_sequence"] is not None}
        nodes = {**marked, **self.marked_nodes(connection, parents - marks.keys() - marked.keys())}
        inherited: dict[int, int] = {}
        for row in rows:
            sequence, above = int(row["node_sequence"]), row["parent_sequence"]
            own, limit = marks[sequence], int(row["entry_count"])
            count = 0 if above is None else None
            if above in marks:
                # A parent of the same write, so its marks are whole.
                count = same_entries(own, marks[above], 0, limit)
            while count is None:
                if above not in nodes:
                    path = self.paths(connection, [above], "inherited_count", "entry_marks")
                    nodes.update((int(node["node_sequence"]), node) for node in path)
                node = nodes[above]
                if node["entry_marks"] is None:
                    break
                start = int(node["inherited_count"])
                count = same_entries(own, read_entry_marks(node["entry_marks"]), start, limit)
                limit, above = min(limit, start), node["parent_sequence"]
            inherited[sequence] = count or 0
        return inherited

    def paths(
        self, connection: Connection, node_sequences: Iterable[int], *columns: str | ColumnElement[Any]
    ) -> list[RowMapping]:
        """The nodes on the paths from ``node_sequences`` to their roots, each once, with ``node_sequence``,
        ``parent_sequence`` and ``columns``: names of the table's columns, or labelled expressions over a node's row.
        """
        table = self.nodes.table
        found: dict[int, RowMapping] = {}
        for batch in batches(sorted(set(node_sequences))):
            path = (
                select(table.c.node_sequence, table.c.parent_sequence)
                .where(self.nodes.condition(), table.c.node_sequence.in_(batch))
                .cte("trajectory_path", recursive=True)
            )
            path = path.union(
                select(table.c.node_sequence, table.c.parent_sequence).where(
                    self.nodes.condition(), table.c.node_sequence == path.c.parent_sequence
                )
            )
            rows = connection.execute(
                select(
                    table.c.node_sequence,
                    table.c.parent_sequence,
                    *(table.c[column] if isinstance(column, str) else column for column in columns),
                ).where(self.nodes.condition(), table.c.node_sequence.in_(select(path.c.node_sequence)))
            ).mappings()
            found.update((int(row["node_sequence"]), row) for row in rows)
        return sorted(found.values(), key=lambda row: int(row["node_sequence"]))

    def texts(self, connection: Connection, rows: Sequence[RowMapping]) -> dict[int, NodeTexts]:
        """The content of the nodes of ``rows``, which ``paths`` read with ``content_columns``, by sequence."""
        texts: dict[int, NodeTexts] = {}
        packed: dict[int, SegmentLine] = {}
        for row in rows:
            sequence = int(row["node_sequence"])
            if row["entries_json"] is not None:
                texts[sequence] = NodeTexts(*(row[name] for name in NodeTexts._fields))
                continue
            line = None if self.segments is None else row_line(row)
            if line is None:
                raise ReefError(f"trajectory node {sequence} is in a segment, but the store has no segment store")
            packed[sequence] = line
        if packed and self.segments is not None:
            for sequence, text in zip(packed, self.segments.read_text(list(packed.values())), strict=True):
                texts[sequence] = NodeTexts.of_line(text)
        return texts

    def content_columns(self) -> tuple[str, ...]:
        """The columns that ``texts`` and ``token_ids`` read."""
        return (*NodeTexts._fields, "token_marks", *(SEGMENT_COLUMNS if self.segments is not None else ()))

    def contents(self, connection: Connection, node_sequences: Iterable[int]) -> dict[int, NodeContent]:
        """The content of each node of ``node_sequences``: the entries of its path, its root's shape and its call."""
        wanted = set(node_sequences)
        rows = self.paths(connection, wanted, "entry_count", "inherited_count", *self.content_columns())
        texts = self.texts(connection, rows)
        token_ids = resolved_token_ids(rows, texts, wanted)
        paths: dict[int, tuple[tuple[EntryPart, ...], str]] = {}
        entry_counts: dict[int, int] = {}
        contents: dict[int, NodeContent] = {}
        # A parent has a smaller sequence than its children, so it comes first.
        for row in rows:
            sequence = int(row["node_sequence"])
            parent = row["parent_sequence"]
            entries_json, shape_json, call_json, _ = texts[sequence]
            entry_count = entry_counts[sequence] = int(row["entry_count"])
            if parent is None:
                if shape_json is None:
                    raise ValueError(f"the root node {sequence} has no shape")
                paths[sequence] = ((EntryPart(entries_json, entry_count),), shape_json)
            else:
                above, root_shape_json = paths[int(parent)]
                count = row["inherited_count"]
                if count is None or count == entry_counts[int(parent)]:
                    count = entry_counts[int(parent)]
                else:
                    above = first_entries(above, count)
                own = entry_count - count
                # A retry adds no entry. This also keeps old stores with chains of retries cheap to read.
                paths[sequence] = ((*above, EntryPart(entries_json, own)) if own else above, root_shape_json)
            if sequence in wanted:
                contents[sequence] = NodeContent(*paths[sequence], call_json, token_ids.get(sequence))
        return contents

    def stored_token_ids(
        self, connection: Connection, calls: Mapping[int, tuple[int | None, CallTokenIds]]
    ) -> dict[int, StoredTokenIds]:
        """What each node of ``calls`` stores of its token IDs, by sequence. ``calls`` maps the sequence of a node that
        the caller writes to its parent or None, and to its token IDs. A parent is stored, or is in ``calls`` too.

        Only a prompt that does not continue its parent's IDs (``token_ids.stored_token_ids``) needs a read of them."""
        table = self.nodes.table
        parents = {parent for parent, _ in calls.values() if parent is not None and parent not in calls}
        marks: dict[int, tuple[tuple[int, str], ...]] = {}
        for batch in batches(sorted(parents)):
            rows = connection.execute(
                select(table.c.node_sequence, table.c.token_marks).where(
                    self.nodes.condition(), table.c.node_sequence.in_(batch), table.c.token_marks.is_not(None)
                )
            )
            marks.update((int(sequence), read_marks(marks_json)) for sequence, marks_json in rows)
        stored: dict[int, StoredTokenIds] = {}
        unlike: dict[int, int] = {}
        for sequence, (parent, token_ids) in calls.items():
            if parent is None:
                found = stored_token_ids(token_ids)
            elif parent in calls:
                found = stored_token_ids(token_ids, parent_sequence=calls[parent][1].sequence)
            else:
                found = stored_token_ids(token_ids, marks.get(parent, ()))
            if found is not None:
                stored[sequence] = found
            elif parent is not None:
                unlike[sequence] = parent
        if unlike:
            path_rows = self.paths(connection, set(unlike.values()), *self.content_columns())
            above = resolved_token_ids(path_rows, self.texts(connection, path_rows), set(unlike.values()))
            for sequence, parent in unlike.items():
                found = stored_token_ids(calls[sequence][1], parent_sequence=above[parent].sequence)
                if found is not None:
                    stored[sequence] = found
        return stored

    def release(self, connection: Connection, node_sequences: Iterable[int]) -> None:
        """Release the nodes of deleted records: each loses its record, and each node whose count reaches 0 is
        deleted and releases its parent in turn."""
        table = self.nodes.table
        pending: Counter[int] = Counter(node_sequences)
        while pending:
            by_change: dict[int, list[int]] = {}
            for sequence, change in pending.items():
                by_change.setdefault(change, []).append(sequence)
            for change, sequences in by_change.items():
                for batch in batches(sequences):
                    connection.execute(
                        update(table)
                        .where(self.nodes.condition(), table.c.node_sequence.in_(batch))
                        .values(record_count=table.c.record_count - change)
                    )
            released: list[tuple[int, int | None]] = []
            for batch in batches(sorted(pending)):
                rows = connection.execute(
                    select(table.c.node_sequence, table.c.parent_sequence).where(
                        self.nodes.condition(), table.c.node_sequence.in_(batch), table.c.record_count <= 0
                    )
                )
                released.extend((int(sequence), parent) for sequence, parent in rows)
            for batch in batches([sequence for sequence, _ in released]):
                connection.execute(table.delete().where(self.nodes.condition(), table.c.node_sequence.in_(batch)))
            pending = Counter(int(parent) for _, parent in released if parent is not None)


def token_columns(texts: NodeTexts, token_ids: StoredTokenIds | None) -> dict[str, object]:
    """The columns of a node with the content ``texts`` and the token IDs ``token_ids``, which are not in ``texts``."""
    tokens_json = None if token_ids is None else token_ids.to_json()
    return {
        "tokens_json": tokens_json,
        "token_marks": None if token_ids is None else token_ids.marks_json(),
        "body_bytes": texts._replace(tokens_json=tokens_json).size(),
    }


def resolved_token_ids(
    rows: Sequence[RowMapping], texts: Mapping[int, NodeTexts], wanted: Iterable[int]
) -> dict[int, CallTokenIds]:
    """The token IDs of each node of ``wanted`` that has some, from the ``rows`` of all nodes on their paths and the
    content ``texts`` of those."""
    stored: dict[int, StoredTokenIds] = {}
    parents: dict[int, int | None] = {}
    for row in rows:
        sequence = int(row["node_sequence"])
        parents[sequence] = None if row["parent_sequence"] is None else int(row["parent_sequence"])
        tokens_json, marks_json = texts[sequence].tokens_json, row["token_marks"]
        if (tokens_json is None) != (marks_json is None):
            raise ReefError(f"the token IDs of trajectory node {sequence} are damaged")
        if tokens_json is not None:
            stored[sequence] = StoredTokenIds.from_json(tokens_json, marks_json)
    found: dict[int, CallTokenIds] = {}
    for sequence in wanted:
        if sequence not in stored:
            continue
        # Each node up the path gives the part of the shared IDs that it does not share with its own parent.
        parts: list[list[int]] = []
        needed, above = stored[sequence].shared, parents[sequence]
        while needed and above is not None and above in stored:
            node = stored[above]
            if needed > node.shared:
                parts.append([*node.prompt, *node.completion][: needed - node.shared])
                needed = node.shared
            above = parents[above]
        found[sequence] = stored[sequence].resolved(list(chain.from_iterable(reversed(parts))))
    return found


class EvictionSizes:
    """The bytes that evicting records in a fixed order frees, with their trajectory nodes.

    Values: ``scope_names`` are the columns of a record row that scope its node in ``nodes``, the node table: empty
    in a database of one store, ``storage_id`` in a database of several. For each scope ``s`` (the values of
    ``scope_names`` in a row) and node ``n`` on the path of a counted record, ``seen[(s, n)]`` is ``(parent_sequence,
    record_count, body_bytes)`` of the node when ``read`` read it, and ``counted[(s, n)]`` the number of its counts
    that the counted records released. Both start empty.

    Purpose: a retention scan and its eviction (``RecordRetention.evict_records``) count records with it in eviction order. The size of
    a record is the bytes of its row plus the bytes of each node that evicting it deletes. The sizes hold while
    nothing writes the store between the counts and the eviction.
    """

    def __init__(self, nodes: Table, scope_names: Sequence[str]) -> None:
        self.nodes = nodes
        self.scope_names = tuple(scope_names)
        self.seen: dict[tuple[tuple[str, ...], int], tuple[int | None, int, int]] = {}
        self.counted: Counter[tuple[tuple[str, ...], int]] = Counter()

    def scope(self, row: RowMapping) -> tuple[str, ...]:
        """The scope of the node of the record row ``row``."""
        return tuple(str(row[name]) for name in self.scope_names)

    def trajectory_nodes(self, scope: tuple[str, ...]) -> TrajectoryNodes:
        """The trajectory nodes of one scope."""
        return TrajectoryNodes(ScopedTable(self.nodes, dict(zip(self.scope_names, scope, strict=True))))

    def read(self, connection: Connection, rows: Iterable[RowMapping]) -> None:
        """Read the nodes on the paths of ``rows`` that are not seen yet.

        Each row has the scope columns, ``sequence`` and ``message_field``. Already-seen nodes keep the
        ``record_count`` read when they were first seen so ``counted`` stays consistent across committed pages;
        unseen nodes below them read their current database ``record_count``, which earlier pages did not modify.
        """
        unseen: dict[tuple[str, ...], list[int]] = {}
        for row in rows:
            scope = self.scope(row)
            if row["message_field"] is not None and (scope, int(row["sequence"])) not in self.seen:
                unseen.setdefault(scope, []).append(int(row["sequence"]))
        for scope, sequences in unseen.items():
            for node in self.trajectory_nodes(scope).paths(connection, sequences, "record_count", "body_bytes"):
                key = (scope, int(node["node_sequence"]))
                if key not in self.seen:
                    parent = node["parent_sequence"]
                    self.seen[key] = (
                        None if parent is None else int(parent),
                        int(node["record_count"]),
                        int(node["body_bytes"]),
                    )

    def count(self, row: RowMapping) -> int:
        """Count the record row ``row`` as evicted after the records counted before; return its size.

        ``read`` has read the row's path.
        """
        scope = self.scope(row)
        size = int(row["body_bytes"])
        node: int | None = int(row["sequence"]) if row["message_field"] is not None else None
        while node is not None and (scope, node) in self.seen:
            self.counted[(scope, node)] += 1
            parent, record_count, body_bytes = self.seen[(scope, node)]
            if self.counted[(scope, node)] < record_count:
                break
            size += body_bytes
            node = parent
        return size
