"""The rule that links the model calls of one scenario into trajectories (RFC #1054).

An agent sends its whole conversation again in each model call, with the same tools. The request of a call therefore
starts with the request of the calls before it, followed by their replies. Each call links to the earlier call of the
same trajectory whose request is the longest prefix of its own; the links form a tree, and the path from the root to
a call is the trajectory that the call ends. A record store keeps this tree in SQL; ``TrajectoryIndex`` keeps it in
memory. Both use ``call_key`` and ``best_parent``, so they link the same calls.

Let ``P`` be a payload with a message list (``call_shape``), and ``canonical(v)`` the JSON of ``v`` with sorted
keys and compact separators. The request values of ``P`` are its ``system`` or ``instructions`` value, when it has
one, and then each message of its message list, each in its ATIF form (RFC #1300) with the content that this form
leaves out (``linked_form``). So a provider's spelling of one message, such as ``cache_control``, cannot split a
conversation, and two messages that a model reads as different ones never link as one. ``trajectory_sha256(P)``
hashes the provider, the field names, ``P["tools"]`` and any caller scope and session digest. The prefix hashes
add the JSON order of tool definitions and calls to their canonical inputs: a stored child inherits its parent's
request verbatim, and templates render those objects in order. A scoped call without a session requires a unique
continuation unless it declares its parent.
``prefix_sha256(P)[i]`` chains the first ``i + 1``
request values onto it, so two calls of one trajectory have a common prefix of ``i + 1`` request values if and only
if their ``i``-th prefix hashes are equal.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef.core.chat_requests import strip_billing_header_blocks
from reef.core.trajectory.atif_calls import CallShape, call_shape, plain_message
from reef.core.trajectory.payloads import ANTHROPIC, ELEMENTS, atif_message, content_left_out, reply_messages, step
from reef.core.trajectory.spelling import split_spelling
from reef.core.trajectory.streams import recorded_response
from reef.protocol.base import JsonValue, canonical_json
from reef.protocol.records import AgentRecord, RequestType


def sha256_text(text: str) -> str:
    """The hexadecimal SHA-256 of the UTF-8 bytes of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atif_form(value: Any, provider: str, *, system: bool = False, separator: str = "") -> Any:
    """The ATIF form of one request value or reply message (RFC #1300): its ATIF elements, without the patch that
    restores the raw value, with text-only content as one string. Two spellings of one message, such as a string and
    one text part, or a part with ``cache_control``, have one form. A value that is no message stays as it is.
    ``separator`` joins the text parts. The hashes of the store use none, so another one is for comparisons alone."""
    if system:
        if provider == ANTHROPIC and isinstance(value, list):
            value = strip_billing_header_blocks(value)
        elements = [step("system", atif_message(value))]
    elif isinstance(value, Mapping):
        elements = ELEMENTS[provider](value, copied=False)
    else:
        return value
    return [
        {
            name: plain_message(item, separator) if name in ("message", "content") else item
            for name, item in element.items()
        }
        for element in elements
    ]


def linked_form(value: JsonValue, provider: str, *, system: bool = False, separator: str = "") -> JsonValue:
    """What tells one request value or reply message from another one: its ``atif_form``, and after it an object with
    the content that this form leaves out (``content_left_out``), when there is some. Two messages that a model reads
    as different ones have different forms, but for the places where a text is split into parts. What belongs to one call
    alone (``split_spelling``) is in no form."""
    shared = split_spelling(value, is_system=system).value
    form = atif_form(shared, provider, system=system, separator=separator)
    left_out = content_left_out(shared, provider, separator) if isinstance(shared, Mapping) and not system else {}
    return [*form, {"left_out": left_out}] if left_out else form


def reply_sha256(values: Sequence[Any]) -> str:
    """The hash that compares reply messages with the messages of a later request, both in their ``linked_form``."""
    return sha256_text(canonical_json(list(values)))


def value_bytes(value: Any) -> bytes:
    """The pickle of the JSON value ``value``. Two values with the same bytes are equal, with equal types, so they
    have one ATIF form. Two equal values can have different bytes, for example two objects with another key order."""
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


#: How many identities a ``RequestValues`` keeps the trajectory hash of: the tool sets of the agents that a store
#: serves at one time are few. Each entry holds two hashes, never the tool definitions themselves.
MAX_KEPT_IDENTITIES = 256


def tool_order(value: object) -> str:
    """An extra, unambiguous prefix-hash input for objects printed by templates. A literal NUL cannot occur
    in JSON, so a tool-bearing prefix cannot match one stored before the store kept insertion order."""
    return "\0" + json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def identity_sha256(identity: Mapping[str, Any]) -> str:
    """The hash that starts the prefix hashes of a call with the shape and tools ``identity``."""
    order = tool_order(identity["tools"]) if identity.get("tools") else ""
    return sha256_text("trajectory:" + canonical_json(identity) + order)


def stored_value_sha256(value: JsonValue, *, system: bool) -> str:
    """The hash of the request value ``value`` as a store keeps it for every call that sends it: its canonical JSON
    without the parts that belong to one call (``split_spelling``)."""
    return sha256_text(canonical_json(split_spelling(value, is_system=system).value))


@dataclass(frozen=True)
class RequestValue:
    """One request value of a call: its ATIF form and the hash of that form.

    Values: ``form`` is the ``linked_form`` of the request value, a JSON value. ``provider_json`` is the
    UTF-8 ``canonical_json`` of the provider value itself, or None when the maker did not keep it; it takes no part
    in a comparison. ``stored_sha256`` is the ``stored_value_sha256`` of the provider value, or None as ``provider_json``.
    ``sha256`` hashes the canonical form plus the order of any tool calls. The constructor
    computes it, so it always fits the form.

    Purpose: ``call_key`` makes one for each request value of a payload, or takes it from a ``RequestValues``.
    ``CallKey`` chains the hashes into its prefix hashes, and ``best_parent`` compares the forms with a reply.
    """

    form: Any
    provider_json: bytes | None = field(default=None, compare=False, repr=False)
    stored_sha256: str | None = field(default=None, compare=False, repr=False)
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        encoded = canonical_json(self.form)
        if isinstance(self.form, list):
            for element in self.form:
                if isinstance(element, Mapping) and element.get("tool_calls"):
                    encoded += tool_order(element["tool_calls"])
        object.__setattr__(self, "sha256", sha256_text(encoded))


@dataclass
class RequestValues:
    """The request values that a reader of calls has made, each kept by the bytes of its provider value.

    Values: ``made`` maps ``(provider, system, value_bytes(value))`` to the ``RequestValue`` of the provider value
    ``value``, where ``system`` says whether ``value`` is a top-level ``system`` or ``instructions`` value.

    Purpose: an agent sends its whole conversation again in each call. A reader of the calls of one rollout gives
    one ``RequestValues`` to each ``TrajectoryIndex.add``, so ``call_key`` converts and hashes each message once,
    not once for each call that resends it. It holds every distinct message of those calls, so a reader that lives as
    long as its service does not keep one.
    """

    made: dict[tuple[str, bool, bytes], RequestValue] = field(default_factory=dict)
    trajectories: OrderedDict[bytes, str] = field(default_factory=OrderedDict, init=False, repr=False, compare=False)
    trajectories_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def trajectory(self, identity: Mapping[str, Any]) -> str:
        """The trajectory hash of ``identity``, the shape and the tools of a call (``identity_sha256``): the kept
        one for the same bytes, else a new one, which it keeps (at most ``MAX_KEPT_IDENTITIES``, oldest dropped).
        Threads may call it at once. Raises ``TypeError`` or ``ValueError`` as ``canonical_json`` does."""
        try:
            # Key by SHA-256 of the pickle bytes so tool definitions are not retained in memory.
            name = hashlib.sha256(value_bytes(identity)).digest()
        except RecursionError:
            return identity_sha256(identity)
        with self.trajectories_lock:
            found = self.trajectories.get(name)
            if found is not None:
                self.trajectories.move_to_end(name)
                return found
        made = identity_sha256(identity)
        with self.trajectories_lock:
            self.trajectories[name] = made
            self.trajectories.move_to_end(name)
            while len(self.trajectories) > MAX_KEPT_IDENTITIES:
                self.trajectories.popitem(last=False)
        return made

    def value(self, value: Any, provider: str, *, system: bool = False) -> RequestValue:
        """The ``RequestValue`` of the provider value ``value``: the one made before for the same bytes, else a new
        one, which it keeps. It does not keep a value that is too deep for pickle."""
        try:
            name = (provider, system, value_bytes(value))
        except RecursionError:
            # JSON can encode a deeper value than pickle can, so such a value still has a key.
            return RequestValue(linked_form(value, provider, system=system))
        found = self.made.get(name)
        if found is None:
            found = self.made[name] = RequestValue(linked_form(value, provider, system=system))
        return found


#: The memory that ``kept_bytes`` counts for the objects that each kept value has: the key, the ``RequestValue``, its
#: hash and its place in the mapping.
KEPT_VALUE_BYTES = 768


def kept_bytes(provider_bytes: bytes, kept: RequestValue) -> int:
    """The memory in bytes of one value that ``RecentRequestValues`` keeps: the size of ``provider_bytes`` and of
    ``kept.provider_json``, plus the size of each object in ``kept.form``, plus ``KEPT_VALUE_BYTES``. An object that
    the form holds in two places counts twice."""
    size = sys.getsizeof(provider_bytes) + sys.getsizeof(kept.provider_json) + KEPT_VALUE_BYTES
    pending: list[JsonValue] = [kept.form]
    while pending:
        item = pending.pop()
        size += sys.getsizeof(item)
        if isinstance(item, Mapping):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return size


@dataclass
class RecentRequestValues(RequestValues):
    """The request values that a writer of calls used last, within a limit of memory.

    Values: ``made`` is as in ``RequestValues``, in the order of the last use of each value, the oldest first. The
    form of each kept value shares no object with the provider value that made it. ``max_bytes`` is a positive int.
    ``held_bytes`` is the sum of the ``kept_bytes`` of the values in ``made``; after each ``value`` call it is at most
    ``max_bytes``. ``lock`` guards ``made`` and ``held_bytes``.

    Purpose: a store keeps one for its lifetime and gives it to ``call_key`` for each record that it writes. An
    agent sends its whole conversation again in each call, so the store converts and hashes only the messages that
    a call adds. A value that left ``made`` is made again when a call sends it, so the limit changes the work, not
    a key.
    """

    made: OrderedDict[tuple[str, bool, bytes], RequestValue] = field(default_factory=OrderedDict)
    max_bytes: int = 64 * 2**20
    held_bytes: int = field(default=0, init=False)
    lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("max_bytes is a positive int")
        if self.made:
            raise ValueError("a new RecentRequestValues holds no value")

    def value(self, value: JsonValue, provider: str, *, system: bool = False) -> RequestValue:
        """The ``RequestValue`` of the provider value ``value``: the kept one for the same bytes, which becomes the
        value used last, else a new one. It keeps a new one unless it alone passes ``max_bytes``, and then drops the
        values used longest ago until ``held_bytes`` is at most ``max_bytes``. It does not keep a value that is too
        deep for pickle. Threads may call it at once."""
        try:
            name = (provider, system, value_bytes(value))
        except RecursionError:
            # JSON can encode a deeper value than pickle can, so such a value still has a key.
            return RequestValue(linked_form(value, provider, system=system))
        with self.lock:
            found = self.made.pop(name, None)
            if found is not None:
                self.made[name] = found
                return found
        # The writer's caller can change ``value`` after the write. The kept form must not change with it, so it comes
        # from a copy. ``copy.deepcopy`` would raise ``RecursionError`` for a deep value that JSON can encode.
        copied = pickle.loads(name[2])
        made = RequestValue(
            linked_form(copied, provider, system=system),
            canonical_json(copied).encode("utf-8"),
            stored_value_sha256(copied, system=system),
        )
        size = kept_bytes(name[2], made)
        if size > self.max_bytes:
            return made
        with self.lock:
            if name not in self.made:
                self.made[name] = made
                self.held_bytes += size
                while self.held_bytes > self.max_bytes:
                    oldest, dropped = self.made.popitem(last=False)
                    self.held_bytes -= kept_bytes(oldest[2], dropped)
        return made


@dataclass
class CreateValues(RequestValues):
    """The request values of the calls that one write stores.

    Values: ``recent`` is the ``RecentRequestValues`` of the store. ``by_object`` maps ``(id(value), provider,
    system)`` to the ``RequestValue`` that ``recent`` gave for the provider value ``value``; ``made`` stays empty. The
    write holds its records, and so each provider value, for as long as it uses this object, so no ID names two values.

    Purpose: a write reads the values of a record for its digest and again for its key. The second read finds each
    value by its object, without the bytes of the message.
    """

    recent: RecentRequestValues = field(kw_only=True)
    by_object: dict[tuple[int, str, bool], RequestValue] = field(default_factory=dict)

    def value(self, value: JsonValue, provider: str, *, system: bool = False) -> RequestValue:
        name = (id(value), provider, system)
        found = self.by_object.get(name)
        if found is None:
            found = self.by_object[name] = self.recent.value(value, provider, system=system)
        return found

    def trajectory(self, identity: Mapping[str, Any]) -> str:
        """The trajectory hash that ``recent`` keeps, so that the next write of the store finds it."""
        return self.recent.trajectory(identity)


@dataclass(frozen=True)
class CallKey:
    """The hashes that place one call ``P`` in its trajectory, as the module docstring defines them.

    Values: ``request`` holds the request values of ``P``, each a ``RequestValue``, and ``prefix_sha256`` one chained
    hash per value, the first chained onto ``trajectory_sha256``. ``reply_count`` and ``reply_sha256`` describe the
    reply messages of ``P`` (``reply_messages``): their number and ``reply_sha256``, or ``0`` and ``None`` without a
    reply. The constructor checks the hashes and the lengths; it chains the hash that each value holds.

    Purpose: ``call_key`` makes it; a record store and ``TrajectoryIndex`` find a call's parent with it
    (``best_parent``).
    """

    trajectory_sha256: str
    request: tuple[RequestValue, ...]
    prefix_sha256: tuple[str, ...]
    reply_count: int
    reply_sha256: str | None
    require_unique_reply: bool = False

    def __post_init__(self) -> None:
        if len(self.request) != len(self.prefix_sha256):
            raise ValueError("each request value has one prefix hash")
        if (self.reply_sha256 is None) != (self.reply_count == 0):
            raise ValueError("a reply has a hash and at least one message, or neither")
        previous = self.trajectory_sha256
        for value, prefix in zip(self.request, self.prefix_sha256, strict=True):
            previous = sha256_text(previous + value.sha256)
            if previous != prefix:
                raise ValueError("a prefix hash is not the chained SHA-256 of the request values before it")

    @property
    def entry_count(self) -> int:
        """The number of request values."""
        return len(self.request)

    @property
    def list_sha256(self) -> str:
        """The hash of the shape, the tools and all request values: the last prefix hash, or the trajectory hash
        for a request without values."""
        return self.prefix_sha256[-1] if self.prefix_sha256 else self.trajectory_sha256

    def continues(self, entry_count: int, reply_count: int, reply: str | None) -> bool:
        """Whether this request resends, right after its first ``entry_count`` values, a reply of ``reply_count``
        messages whose hash is ``reply``."""
        following = [value.form for value in self.request[entry_count : entry_count + reply_count]]
        return reply is not None and len(following) == reply_count and reply_sha256(following) == reply


def call_key(
    payload: Mapping[str, Any], values: RequestValues | None = None, shape: CallShape | None = None
) -> CallKey | None:
    """The key of ``payload``, or ``None`` when the payload has no message list. With ``values``, a request value
    that ``values`` made before is not converted and hashed again; the key is the same either way. ``shape`` is the
    ``call_shape`` of ``payload`` when the caller has it.

    Raise ``TypeError`` when the payload holds a value that is not JSON.
    """
    shape = call_shape(payload) if shape is None else shape
    if shape is None:
        return None
    provider, message_field, system_field = shape.provider, shape.message_field, shape.system_field
    provider_values = [(message, False) for message in payload[message_field]]
    if system_field is not None:
        provider_values.insert(0, (payload[system_field], True))
    identity: dict[str, Any] = {"provider": provider, "message_field": message_field, "system_field": system_field}
    if "tools" in payload:
        identity["tools"] = payload["tools"]
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        tags = metadata.get("tags")
        scope = tags.get("trajectory-scope") if isinstance(tags, Mapping) else None
        session = metadata.get("session_key_sha256")
        if isinstance(scope, str) and scope:
            identity["scope"] = scope
        if isinstance(session, str) and session:
            identity["session"] = session
    try:
        trajectory = identity_sha256(identity) if values is None else values.trajectory(identity)
        if values is None:
            request = [RequestValue(linked_form(value, provider, system=system)) for value, system in provider_values]
        else:
            request = [values.value(value, provider, system=system) for value, system in provider_values]
    except (TypeError, ValueError, pickle.PicklingError) as exc:
        raise TypeError("a record must contain JSON-serializable values") from exc
    prefixes: list[str] = []
    previous = trajectory
    for value in request:
        previous = sha256_text(previous + value.sha256)
        prefixes.append(previous)
    response = payload.get("response")
    # Reef keeps some streams as the bytes that it sent. Their reply is what these bytes add up to.
    sent = recorded_response(response) if isinstance(response, Mapping) else None
    replies = [linked_form(message, provider) for message in reply_messages(sent) or []]
    try:
        reply = reply_sha256(replies) if replies else None
    except ValueError:
        if sent is response:
            raise
        # The bytes of a stream can spell what a record cannot hold, such as half of a surrogate pair or NaN.
        replies, reply = [], None
    return CallKey(
        trajectory,
        tuple(request),
        tuple(prefixes),
        len(replies),
        reply,
        require_unique_reply="scope" in identity and "session" not in identity,
    )


@dataclass(frozen=True)
class ParentCandidate:
    """A stored call whose request is a prefix of a new call's request.

    Values: ``sequence`` orders the calls as they arrived; ``entry_count``, ``reply_count`` and ``reply_sha256``
    are those of the stored call's key. ``record_id`` is the ID by which its reader names the call, or empty.
    Purpose: a record store or ``TrajectoryIndex`` reads the calls whose ``list_sha256`` is one of a new key's
    prefix hashes, and ``best_parent`` chooses among them.
    """

    sequence: int
    entry_count: int
    reply_count: int
    reply_sha256: str | None
    record_id: str = ""


def best_parent(
    key: CallKey, candidates: Iterable[ParentCandidate], declared: str | None = None
) -> ParentCandidate | None:
    """The parent of the call of ``key`` among ``candidates``: the candidate whose ``record_id`` is ``declared``, the
    call that the client named (``declared_parent``); else the longest prefix. Equal requests reuse their oldest
    node. Among proper prefixes of one length, prefer a reply the request resends and then the newest.
    ``None`` when there is no candidate. A declared call that is no candidate is not the parent. A scoped request
    without a session or a valid declaration instead requires a unique longest request followed by its recorded
    reply."""
    found = list(candidates)
    if not found:
        return None
    if declared:
        named = [candidate for candidate in found if candidate.record_id == declared]
        if named:
            return named[0]
    if key.require_unique_reply:
        # Shared prompts and repeated requests do not establish a continuation. Never break a tie by time.
        matching = [
            candidate
            for candidate in found
            if key.continues(candidate.entry_count, candidate.reply_count, candidate.reply_sha256)
        ]
        if not matching:
            return None
        longest = max(candidate.entry_count for candidate in matching)
        winners = [candidate for candidate in matching if candidate.entry_count == longest]
        return winners[0] if len(winners) == 1 else None
    # Only the longest prefix can win, so only its candidates need the hash of the span that follows it, once per
    # reply length.
    longest = max(candidate.entry_count for candidate in found)
    if longest == key.entry_count:
        # A retry adds no messages. Reuse the first copy instead of making the path grow with every retry.
        return min(
            (candidate for candidate in found if candidate.entry_count == longest),
            key=lambda candidate: candidate.sequence,
        )
    resent: dict[int, str | None] = {}

    def continues(candidate: ParentCandidate) -> bool:
        if candidate.reply_sha256 is None:
            return False
        if candidate.reply_count not in resent:
            following = [value.form for value in key.request[longest : longest + candidate.reply_count]]
            resent[candidate.reply_count] = (
                reply_sha256(following) if len(following) == candidate.reply_count else None
            )
        return resent[candidate.reply_count] == candidate.reply_sha256

    return max(
        (candidate for candidate in found if candidate.entry_count == longest),
        key=lambda candidate: (continues(candidate), candidate.sequence),
    )


def declared_parent(payload: Mapping[str, Any]) -> str | None:
    """The receipt of the call that a model call says it follows: the record's ``metadata.parent``, which the service
    takes from the ``x-reef-parent`` header (RFC #1964), or None."""
    metadata = payload.get("metadata")
    parent = metadata.get("parent") if isinstance(metadata, Mapping) else None
    return parent if isinstance(parent, str) and parent else None


def trajectory_calls(path: Sequence[tuple[str, int]]) -> tuple[str, ...]:
    """The calls of the trajectory that ends at the last call of ``path``, oldest first.

    ``path`` holds ``(record ID, entry count)`` for each call from the root to the last call. A call whose entry
    count equals the next call's has the same request: the next call retries it and takes its place.
    """
    calls = [path[-1][0]] if path else []
    for (record_id, count), (_, next_count) in zip(reversed(path[:-1]), reversed(path[1:]), strict=True):
        if count < next_count:
            calls.append(record_id)
    return tuple(reversed(calls))


@dataclass(frozen=True)
class RecordLink:
    """The place of one record item in its owner's trajectory tree (RFC #1054).

    Values: ``parent`` is None or a non-empty item ID: the item of the nearest ancestor of the item's trajectory node
    whose item the owner still stores, None when there is none. ``entry_count`` is a non-negative int, the number of
    ATIF entries of the item's request (``CallKey.entry_count``). An ancestor's ``entry_count`` is at most its
    descendant's; it is equal when the descendant retries the ancestor's request.

    Purpose: ``DataStore.record_links`` returns it, and ``TrajectoryIndex.add`` takes it for a call whose store linked
    it. A reader of record items forms each trajectory from the links:
    an end is a call that no later call continued or retried (``TrajectoryIndex.is_end``), and its calls are
    ``reef.core.trajectory.index.trajectory_calls`` of the path of ``(item ID, entry_count)`` from the root to it.
    """

    parent: str | None
    entry_count: int

    def __post_init__(self) -> None:
        if self.parent is not None and (not isinstance(self.parent, str) or not self.parent):
            raise ValueError("a record link's parent is None or a non-empty item ID")
        if isinstance(self.entry_count, bool) or not isinstance(self.entry_count, int) or self.entry_count < 0:
            raise ValueError("a record link's entry_count is a non-negative int")


@dataclass
class IndexedCall:
    """One call of a ``TrajectoryIndex``: its arrival order, parent, entry count, list hash and reply, whether a later
    call continued it (a child with more entries), whether a later call retried it (a child with as many), and the
    first child that did either (``next_call``). ``child_count``, zero or more, is the number of calls that the index
    holds with this call as their parent. A retry names its first equal ancestor in ``retry_root``. That ancestor
    tracks the most recent copy in ``last_retry``, even if a declaration or a legacy link names an intermediate copy.
    """

    sequence: int
    parent: str | None
    entry_count: int
    list_sha256: str
    reply_count: int
    reply_sha256: str | None
    continued: bool = False
    retried: bool = False
    next_call: str | None = None
    child_count: int = 0
    last_retry: str | None = None
    retry_root: str | None = None

    def __post_init__(self) -> None:
        if self.child_count < 0:
            raise ValueError("an indexed call's child_count is a non-negative int")


@dataclass
class TrajectoryIndex:
    """The inference records of one scenario linked into trajectories in memory, by the rule of this module.

    Values: ``calls`` maps the ID of each added inference record with a message list to its ``IndexedCall``;
    ``by_list`` maps a ``CallKey.list_sha256`` to the IDs of the calls with that hash; ``keyless`` holds the IDs of
    added inference records without a message list, each its own trajectory. A call's ``continued`` is true once a
    later call with more entries names it as parent, and ``retried`` once a later call with as many does. A call stays after ``forget`` drops its record, as a record
    store keeps a node that later calls need; ``forget`` only drops what it knows nothing more about.

    Purpose: a reader of records adds each inference record that it reads (``add``) and asks for the trajectory that a
    record ends (``trajectory``), and whether it ends a trajectory now (``is_end``). A replay of the retained
    records rebuilds it. A reader of a stored rollout adds each record and drops its body, then reads the
    ``conversations`` of the record IDs, so it holds one body at a time. It gives ``add`` one ``RequestValues`` for
    the rollout, because each call of a rollout resends the messages of the calls before it.
    """

    calls: dict[str, IndexedCall] = field(default_factory=dict)
    by_list: dict[str, list[str]] = field(default_factory=dict)
    keyless: set[str] = field(default_factory=set)
    next_sequence: int = 0

    def add(
        self,
        record: AgentRecord,
        values: RequestValues | None = None,
        *,
        link: RecordLink | None = None,
        named_parent: str | None = None,
    ) -> None:
        """Link an inference record into its trajectory; a record added before, or that is not an inference, is
        ignored. ``values`` goes to ``call_key``: it changes the work, not the links. ``named_parent`` is the ID, in
        this index, of the call that the record says it follows (``declared_parent``): the parent when its messages
        are a prefix of the record's (``best_parent``).

        With ``link``, the link that the record's store made when it wrote the record (``DataStore.record_links``),
        the call takes that parent, when the index holds it, and that entry count, and the index hashes nothing. Such
        a call is no candidate parent of a call added without a link: the calls of one index come all with links or
        all without."""
        record_id = record.agent_record_id
        if record.request_type is not RequestType.INFERENCE or record_id in self.calls or record_id in self.keyless:
            return
        if link is not None:
            parent = link.parent if link.parent in self.calls else None
            root = self.link_child(parent, record_id, link.entry_count)
            self.calls[record_id] = IndexedCall(
                self.next_sequence, parent, link.entry_count, "", 0, None, retry_root=root
            )
            self.next_sequence += 1
            return
        key = call_key(record.payload, values)
        if key is None:
            self.keyless.add(record_id)
            return
        copies = self.by_list.get(key.list_sha256) if key.entry_count else None
        if copies and not named_parent and not key.require_unique_reply:
            # The first copy wins regardless of the number of matching shorter prefixes.
            parent = copies[0]
        else:
            chosen = best_parent(
                key,
                (
                    ParentCandidate(call.sequence, call.entry_count, call.reply_count, call.reply_sha256, candidate_id)
                    for prefix in key.prefix_sha256
                    for candidate_id in self.by_list.get(prefix, ())
                    for call in (self.calls[candidate_id],)
                ),
                named_parent,
            )
            parent = chosen.record_id if chosen is not None else None
        root = self.link_child(parent, record_id, key.entry_count)
        self.calls[record_id] = IndexedCall(
            self.next_sequence,
            parent,
            key.entry_count,
            key.list_sha256,
            key.reply_count,
            key.reply_sha256,
            retry_root=root,
        )
        self.next_sequence += 1
        self.by_list.setdefault(key.list_sha256, []).append(record_id)

    def link_child(self, parent: str | None, record_id: str, entry_count: int) -> str | None:
        """Count the actual child link and mark the previous attempt replaced. Return the retry root, if any."""
        if parent is None:
            return None
        call = self.calls[parent]
        call.child_count += 1
        root = None
        if call.entry_count < entry_count:
            call.continued = True
        else:
            # A declared parent or a legacy link can point at any earlier copy. Keep the
            # chronological predecessor at the common root without walking that parent chain.
            root = call.retry_root or parent
            first = self.calls[root]
            previous = first.last_retry
            first.last_retry = record_id
            call = self.calls[previous] if previous is not None else first
            call.retried = True
        if call.next_call is None:
            call.next_call = record_id
        return root

    def path(self, record_id: str) -> tuple[str, ...]:
        """The IDs of the calls from the root to ``record_id``, retried calls included; ``(record_id,)`` for a record
        without a message list, and ``()`` for a record never added."""
        if record_id in self.keyless:
            return (record_id,)
        path: list[str] = []
        current: str | None = record_id
        while current is not None and current in self.calls:
            path.append(current)
            current = self.calls[current].parent
        return tuple(reversed(path))

    def trajectory(self, record_id: str) -> tuple[str, ...]:
        """The IDs of the calls of the trajectory that ends at ``record_id``, oldest first: its ``path`` without the
        calls that a retry replaced (``trajectory_calls``)."""
        if record_id in self.keyless:
            return (record_id,)
        return trajectory_calls([(call, self.calls[call].entry_count) for call in self.path(record_id)])

    def continued(self, record_id: str) -> bool:
        """Whether a later call with more entries continues the call ``record_id``."""
        call = self.calls.get(record_id)
        return call is not None and call.continued

    def next_call(self, record_id: str) -> str | None:
        """The first later call that continued or retried the call ``record_id``; None when no call did yet, or for a
        record without a message list."""
        call = self.calls.get(record_id)
        return None if call is None else call.next_call

    def is_end(self, record_id: str) -> bool:
        """Whether the added record ``record_id`` ends a trajectory now: no later call continued or retried it. A
        record without a message list always does."""
        if record_id in self.keyless:
            return True
        call = self.calls.get(record_id)
        return call is not None and not call.continued and not call.retried

    def conversations(self, record_ids: Sequence[str]) -> list[tuple[str, ...]]:
        """The trajectories that end at a record of ``record_ids`` now (``is_end``), each as the IDs of its calls
        (``trajectory``), in the order of their first calls in ``record_ids``. Each ID of ``record_ids`` was added."""
        return list(self.iter_conversations(record_ids))

    def iter_conversations(self, record_ids: Sequence[str]) -> Iterator[tuple[str, ...]]:
        """Yield each conversation's call IDs in first-call order. Branched conversations can share earlier calls."""
        order = {record_id: position for position, record_id in enumerate(record_ids)}
        ends = (record_id for record_id in record_ids if self.is_end(record_id))
        for end in sorted(ends, key=lambda record_id: order[self.trajectory(record_id)[0]]):
            yield self.trajectory(end)

    def forget(self, record_ids: Collection[str]) -> None:
        """Drop released records that no other call names as parent at the start. Others stay as links of later calls:
        a new call that branches off one of them still finds its path."""
        self.keyless.difference_update(record_ids)
        # A set: an ID that comes twice is one record.
        ends = {
            record_id for record_id in record_ids if record_id in self.calls and not self.calls[record_id].child_count
        }
        for record_id in ends:
            call = self.calls.pop(record_id)
            if call.parent is not None:
                parent = self.calls[call.parent]
                parent.child_count -= 1
                # An ID can be reused after purge, including for an unrelated request.
                if call.retry_root is not None and self.calls[call.retry_root].last_retry == record_id:
                    self.calls[call.retry_root].last_retry = None
            # A call added with its link has no list hash (``add``).
            if call.list_sha256:
                same_list = self.by_list[call.list_sha256]
                same_list.remove(record_id)
                if not same_list:
                    self.by_list.pop(call.list_sha256)


def conversations(records: Sequence[AgentRecord]) -> list[list[AgentRecord]]:
    """The inference records of ``records`` linked into conversations by ``TrajectoryIndex``, in the order of their
    first records. Each conversation holds its records oldest first, without the calls that a retry replaced."""
    index = TrajectoryIndex()
    # Each call resends the messages of the calls before it.
    request_values = RequestValues()
    for record in records:
        index.add(record, request_values)
    by_id = {record.agent_record_id: record for record in records}
    return [[by_id[record_id] for record_id in calls] for calls in index.conversations(list(by_id))]


__all__ = [
    "CallKey",
    "CreateValues",
    "ParentCandidate",
    "RecentRequestValues",
    "RecordLink",
    "RequestValue",
    "RequestValues",
    "TrajectoryIndex",
    "atif_form",
    "best_parent",
    "call_key",
    "conversations",
    "declared_parent",
    "reply_sha256",
    "sha256_text",
    "trajectory_calls",
    "value_bytes",
]
