"""The rules of an item's metadata in the data store.

``created_metadata`` checks the metadata that an item is created with, and ``patched_metadata`` checks a patch.
``ListChange`` adds values to a list of the metadata and removes values from it (RFC #1843). The other functions
check one part of the metadata, or read a value from it.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any, Self

from reef.core.evaluation.calls import Caller, EvaluationCallSummary, EvaluationCallTotals
from reef.core.model_calls import CallSummary
from reef.core.trajectory.index import declared_parent
from reef.core.values import check_finite_numbers, check_no_nul
from reef.core.work.data import ITEM_KINDS, ItemKind, check_owner
from reef.protocol.base import require_integer
from reef.storage.data.item_kinds import EVALUATION_SESSION, evaluation_call_location
from reef.storage.data.sets import HOLD_ITEM_KINDS, SET_KEYS
from reef.storage.data.task_collections import check_names
from reef.storage.data.tasks import SPLIT_NAMES

#: The metadata keys that Reef reads. ``kind``, ``owner``, ``origin`` and an evaluation call's ``evaluation_id`` are set
#: at creation and never change.
FIXED_KEYS = ("kind", "owner", "origin", "evaluation_id")


#: The ``origin.source`` of a record item that is a scenario's own traffic. A record item without ``source`` has it.
INFERENCE_SOURCE = "inference"

#: The fields of an ``EvaluationCallSummary`` that the ``run.session`` of an evaluation call holds.
SESSION_FIELDS = ("task_index", "repeat", "attempt", "caller")

#: The ``origin.source`` of a record item that is a model call of a run (RFC #2246): the kind of the run, such as
#: ``evaluation``. At most 31 characters, so it is never an evaluation ID.
RUN_SOURCE = re.compile(r"[a-z][a-z0-9-]{0,30}")


def check_item_id(item_id: object) -> str:
    """Return ``item_id`` if it is a non-empty string without a NUL; raise ``ValueError`` otherwise."""
    if not isinstance(item_id, str) or not item_id:
        raise ValueError(f"an item ID must be a non-empty string, got {item_id!r}")
    if "\0" in item_id:
        raise ValueError(f"an item ID must not contain a NUL character, got {item_id!r}")
    return item_id


def check_scenarios(value: object, kind: ItemKind) -> dict[str, str]:
    """Return ``value`` as the ``scenarios`` metadata of an item of ``kind``, or raise ``ValueError``.

    ``scenarios`` maps each scenario name (the rules of ``check_owner``) to a split, ``train`` or ``eval``. A
    trajectory and a record are always ``train``. An artifact has no ``scenarios``: a scenario uses an artifact
    item by importing it, so its ``scenarios`` is always empty.
    """
    if not isinstance(value, Mapping):
        raise ValueError("metadata.scenarios must be an object from scenario name to split")
    if kind == "artifact" and value:
        raise ValueError("a scenario uses an artifact item by importing it, so metadata.scenarios is empty")
    scenarios: dict[str, str] = {}
    for scenario, split in value.items():
        check_owner(scenario)
        if split not in SPLIT_NAMES:
            raise ValueError(f"metadata.scenarios.{scenario} must be train or eval, got {split!r}")
        if kind != "task" and split != "train":
            raise ValueError(f"a {kind} is always train, so metadata.scenarios.{scenario} must be train")
        scenarios[scenario] = split
    return scenarios


def check_set_names(metadata: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless each key of ``SET_KEYS`` that ``metadata`` has is on an item of the set's item
    kind (``HOLD_ITEM_KINDS``) and is a list of distinct non-empty strings: ``benchmarks`` of a task, the benchmarks
    that it is in (RFC #1312), and ``trajectory_sets`` of a trajectory, the trajectory sets that it is in."""
    for set_kind, key in SET_KEYS.items():
        if key not in metadata:
            continue
        if metadata["kind"] != HOLD_ITEM_KINDS[set_kind]:
            raise ValueError(f"only a {HOLD_ITEM_KINDS[set_kind]} item has metadata.{key}")
        if not isinstance(metadata[key], list):
            raise ValueError(f"metadata.{key} must be a list of distinct non-empty strings")
        check_names(metadata[key], f"metadata.{key}")


def check_origin(value: object) -> dict[str, str | None]:
    """Return ``{scenario, artifact_id}``.

    ``scenario`` is a valid scenario name. ``artifact_id`` is a non-empty string, or null when a record names no
    artifact. Raise ``ValueError`` for other shapes.
    """
    if not isinstance(value, Mapping) or set(value) != {"scenario", "artifact_id"}:
        raise ValueError("metadata.origin must be {scenario, artifact_id}")
    check_owner(value["scenario"])
    if value["artifact_id"] is not None and not (isinstance(value["artifact_id"], str) and value["artifact_id"]):
        raise ValueError("metadata.origin.artifact_id must be a non-empty string or null")
    return {key: value[key] for key in ("scenario", "artifact_id")}


def check_record_origin(value: object) -> dict[str, Any]:
    """Return ``value`` as the ``origin`` of a record item, or raise ``ValueError``.

    The origin is ``{scenario, artifact_id}`` (``check_origin``), with an optional ``source``: ``INFERENCE_SOURCE``,
    or the kind of a run (``RUN_SOURCE``) for a model call of that run (RFC #2246). The origin of a call of a run also
    has ``run``, ``{id, session}``: ``id`` names the run and is a non-empty string without ``:`` and ``/``, and
    ``session`` names the calls of the run that can link to each other and is a non-empty string without ``/``. It
    also has ``call``, each field of the call's ``CallSummary``, which its constructor checks: the summary is in the
    metadata so that a reader of the calls of a run needs no content.

    An evaluation call, whose source is ``evaluation``, has one of two forms, and ``evaluation_call_location`` reads
    both. In the run form, ``run.id`` is the evaluation ID, ``run.session`` matches ``EVALUATION_SESSION``, and the
    origin also has ``call``: each field of the call's ``EvaluationCallSummary`` that the session does not hold, but
    ``label`` may be absent. In the form from before RFC #2246, the origin has no ``run`` and no ``call``, and has
    ``evaluation``: the non-empty ``evaluation_id`` and each field of the summary, where ``caller`` and ``label``
    may be absent, as in a call kept before RFC #1293: the call is then an agent call without a label. The
    constructor of the summary checks its fields in both forms. The summary is in the metadata so that a reader of
    the calls of an evaluation needs no content.
    """
    if not isinstance(value, Mapping):
        raise ValueError("metadata.origin must be {scenario, artifact_id}")
    source = value.get("source", "inference")
    if source != INFERENCE_SOURCE and not (isinstance(source, str) and RUN_SOURCE.fullmatch(source)):
        raise ValueError(
            f"metadata.origin.source must be {INFERENCE_SOURCE} or the kind of a run "
            f"({RUN_SOURCE.pattern}), got {source!r}"
        )
    keys = {"scenario", "artifact_id"} | ({"source"} if "source" in value else set())
    if source == "evaluation":
        keys.update(("run", "call") if "run" in value else ("evaluation",))
    elif source != INFERENCE_SOURCE:
        keys.update(("run", "call"))
    if set(value) != keys:
        raise ValueError(
            "metadata.origin of a record is {scenario, artifact_id}, with an optional source, and run and call "
            "exactly when the source is the kind of a run; an evaluation call can have evaluation in place of both"
        )
    origin: dict[str, Any] = check_origin({key: value[key] for key in ("scenario", "artifact_id")})
    if "source" in value:
        origin["source"] = source
    if source != INFERENCE_SOURCE and "run" in value:
        run = value["run"]
        if (
            not isinstance(run, Mapping)
            or set(run) != {"id", "session"}
            or not all(isinstance(run[name], str) and run[name] for name in ("id", "session"))
            or ":" in run["id"]
            or "/" in run["id"] + run["session"]
        ):
            raise ValueError(
                "metadata.origin.run must be {id, session}: non-empty strings, id without ':' and '/', "
                "session without '/'"
            )
        origin["run"] = {"id": run["id"], "session": run["session"]}
    if source == "evaluation" and "run" in value:
        call = value["call"]
        names = tuple(entry.name for entry in fields(EvaluationCallSummary) if entry.name not in SESSION_FIELDS)
        if not EVALUATION_SESSION.fullmatch(origin["run"]["session"]):
            raise ValueError(
                "metadata.origin.run.session of an evaluation call is <task_index>:<repeat>:<attempt>, with "
                ":verifier for a verifier call"
            )
        if not isinstance(call, Mapping) or not set(names) - {"label"} <= set(call) <= set(names):
            raise ValueError("metadata.origin.call must be {" + ", ".join(names) + "}")
        origin["call"] = {name: call[name] for name in names if name in call}
        location = evaluation_call_location({"origin": origin})
        try:
            EvaluationCallSummary(**{name: item for name, item in location.items() if name != "evaluation_id"})
        except TypeError as exc:
            raise ValueError(f"metadata.origin.call is no call summary: {exc}") from exc
    elif source == "evaluation":
        location = value["evaluation"]
        names = ("evaluation_id", *(entry.name for entry in fields(EvaluationCallSummary)))
        optional = {"caller", "label"}
        if not isinstance(location, Mapping) or not set(names) - optional <= set(location) <= set(names):
            raise ValueError("metadata.origin.evaluation must be {" + ", ".join(names) + "}")
        names = tuple(name for name in names if name in location)
        if not isinstance(location["evaluation_id"], str) or not location["evaluation_id"]:
            raise ValueError("metadata.origin.evaluation.evaluation_id must be a non-empty string")
        try:
            EvaluationCallSummary(**{name: location[name] for name in names[1:]})
        except TypeError as exc:
            raise ValueError(f"metadata.origin.evaluation is no call summary: {exc}") from exc
        origin["evaluation"] = {name: location[name] for name in names}
    elif source != INFERENCE_SOURCE:
        call = value["call"]
        names = tuple(entry.name for entry in fields(CallSummary))
        if not isinstance(call, Mapping) or set(call) != set(names):
            raise ValueError("metadata.origin.call must be {" + ", ".join(names) + "}")
        try:
            CallSummary(**{name: call[name] for name in names})
        except TypeError as exc:
            raise ValueError(f"metadata.origin.call is no call summary: {exc}") from exc
        origin["call"] = {name: call[name] for name in names}
    return origin


def record_source(metadata: Mapping[str, Any]) -> str:
    """The source of the record item with ``metadata``: ``INFERENCE_SOURCE`` when its origin has none, else the kind
    of the run that made the call (``RUN_SOURCE``)."""
    return metadata["origin"].get("source", INFERENCE_SOURCE)


#: The totals of the kept calls of one evaluation rollout, by the attempt and the ``Caller`` that made them. An
#: attempt and caller without a call is no key.
RolloutCallTotals = dict[tuple[int, Caller], EvaluationCallTotals]


def sum_evaluation_calls(metadata: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, int, int], RolloutCallTotals]:
    """Add up the evaluation calls among the items with ``metadata``: the ``RolloutCallTotals`` of each rollout
    ``(origin scenario, evaluation_id, task_index, repeat)`` that one of them belongs to. An item that is no
    evaluation call adds nothing. Each item counts once, so a caller gives each item once."""
    summed: dict[tuple[str, str, int, int], RolloutCallTotals] = {}
    for value in metadata:
        if value["kind"] != "record" or record_source(value) != "evaluation":
            continue
        origin = value["origin"]
        call = evaluation_call_location(value)
        rollout = summed.setdefault(
            (origin["scenario"], call["evaluation_id"], call["task_index"], call["repeat"]), {}
        )
        key = (call["attempt"], call.get("caller", "agent"))
        found = rollout.get(key)
        rollout[key] = EvaluationCallTotals(
            (0 if found is None else found.count) + 1,
            (0 if found is None else found.failed) + (call["status"] != 200),
            (0 if found is None else found.prompt_tokens) + (call.get("prompt_tokens") or 0),
            (0 if found is None else found.completion_tokens) + (call.get("completion_tokens") or 0),
        )
    return summed


def declared_item_id(payload: Mapping[str, Any], metadata: Mapping[str, Any]) -> str | None:
    """The item ID of the record that a record item's call says it follows (``declared_parent``): the record of the
    same origin scenario with that receipt, or None. A store links the call to it when the content continues it."""
    parent = declared_parent(payload)
    return None if parent is None else f"{metadata['origin']['scenario']}/{parent}"


def record_link_scope(metadata: Mapping[str, Any]) -> str:
    """The calls that a record item with ``metadata`` can link to (RFC #1054): those of the same scope.

    The scope of a scenario's own call is its origin scenario. The scope of a call of a run is one session of the
    run, ``<scenario>/<source>:<run id>:<session>`` (RFC #2246). The scope of an evaluation call has no source, as
    before that RFC: ``<scenario>/<evaluation_id>:<task_index>:<repeat>:<attempt>`` for an agent call, and that
    attempt with ``:verifier`` for a verifier call, in both forms of its origin. A scenario name has no ``/``, so a
    call of a run never links to a scenario's own call, nor a scenario's own call to a call of a run. A source is
    no evaluation ID (``RUN_SOURCE``), so a call of another run never links to an evaluation call.
    """
    origin = metadata["origin"]
    source = record_source(metadata)
    if source == INFERENCE_SOURCE:
        return origin["scenario"]
    if source != "evaluation":
        return f"{origin['scenario']}/{source}:{origin['run']['id']}:{origin['run']['session']}"
    location = evaluation_call_location(metadata)
    rollout = ":".join(str(location[name]) for name in ("evaluation_id", "task_index", "repeat", "attempt"))
    caller = location.get("caller", "agent")
    return f"{origin['scenario']}/{rollout}" + ("" if caller == "agent" else f":{caller}")


def created_metadata(owner: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The metadata that an item of ``owner`` is created with, from the client's ``metadata``.

    ``kind`` is required. ``owner``, when given, must be ``owner``; it is set when it is missing. ``scenarios``
    defaults to ``{}``. ``origin`` is required for a record (``check_record_origin``). An evaluation call, a record
    whose origin source is ``evaluation``, has empty ``scenarios`` and the ``evaluation_id`` of its origin, and no
    other record item has ``evaluation_id``. An artifact may have an origin, with a non-null
    ``artifact_id``, when a scenario made it (``reef.storage.data.artifact_items``); a trajectory or a task may have one
    when a trainer of an older Reef made it (``check_stage_origin``). A trajectory that an evaluation's verifier wrote has
    empty ``scenarios``, an ``evaluation_id`` and ``evaluation`` (``check_evaluation_trajectory``), and no origin; no
    other item but an evaluation call has ``evaluation_id``. A task may have ``benchmarks``, and a trajectory ``trajectory_sets`` (``check_set_names``).
    Other keys are kept as they are. Raise ``ValueError``
    for metadata that breaks these rules.
    """
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be an object")
    check_finite_numbers(metadata, "metadata")
    check_no_nul(metadata, "metadata")
    kind = metadata.get("kind")
    if kind not in ITEM_KINDS:
        raise ValueError(f"metadata.kind must be one of {', '.join(ITEM_KINDS)}, got {kind!r}")
    if metadata.get("owner", owner) != owner:
        raise ValueError(f"metadata.owner must be {owner!r}, the owner that creates the item")
    created = copy.deepcopy(dict(metadata))
    created["owner"] = owner
    created["scenarios"] = check_scenarios(metadata.get("scenarios", {}), kind)
    check_set_names(created)
    if kind == "record":
        created["origin"] = check_record_origin(metadata.get("origin"))
        source = record_source(created)
        if source != INFERENCE_SOURCE and created["scenarios"]:
            raise ValueError("a call of a run is the data of no scenario, so metadata.scenarios is empty")
        evaluation_id = evaluation_call_location(created)["evaluation_id"] if source == "evaluation" else None
        if created.get("evaluation_id") != evaluation_id:
            raise ValueError("metadata.evaluation_id is the evaluation of an evaluation call, and only of one")
    elif kind == "artifact" and "origin" in metadata:
        origin = check_origin(metadata["origin"])
        if origin["artifact_id"] is None:
            raise ValueError("an artifact item's metadata.origin names its artifact_id")
        created["origin"] = origin
    elif "origin" in metadata:
        created["origin"] = check_stage_origin(metadata["origin"])
    if kind != "record" and ("evaluation_id" in metadata or "evaluation" in metadata):
        if kind != "trajectory" or "origin" in metadata or created["scenarios"]:
            raise ValueError(
                "only an evaluation call or a trajectory of an evaluation's verifier has an evaluation_id; such a "
                "trajectory has empty scenarios and no origin"
            )
        created["evaluation"] = check_evaluation_trajectory(metadata.get("evaluation"), metadata.get("evaluation_id"))
    return created


def check_evaluation_trajectory(value: object, evaluation_id: object) -> dict[str, Any]:
    """Return ``value`` as the ``evaluation`` of a trajectory that an evaluation's verifier wrote (RFC #1293), or
    raise ``ValueError``: ``{evaluation_id, task_index, repeat, attempt, index, name}``, the fields of its
    ``EvaluationTrajectory`` with the non-empty ``evaluation_id``, which is also the item's ``evaluation_id``."""
    names = ("evaluation_id", "task_index", "repeat", "attempt", "index", "name")
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError("metadata.evaluation must be {" + ", ".join(names) + "}")
    if not isinstance(evaluation_id, str) or not evaluation_id or value["evaluation_id"] != evaluation_id:
        raise ValueError("metadata.evaluation.evaluation_id is the item's non-empty evaluation_id")
    for name in ("task_index", "repeat", "index"):
        require_integer(value[name], f"metadata.evaluation.{name}")
    require_integer(value["attempt"], "metadata.evaluation.attempt", minimum=1)
    if not isinstance(value["name"], str) or not value["name"]:
        raise ValueError("metadata.evaluation.name is a non-empty string")
    return {name: value[name] for name in names}


def check_stage_origin(value: object) -> dict[str, Any]:
    """Return ``value`` as the ``origin`` of a trajectory or a task that a trainer of an older Reef made, or raise
    ``ValueError``: ``{scenario, component, records}``, the scenario (the rules of ``check_owner``), the trainer's
    component (``""`` for the only trainer of a scenario) and the IDs of the records that the sample came from."""
    if not isinstance(value, Mapping) or set(value) != {"scenario", "component", "records"}:
        raise ValueError("a stage sample's metadata.origin must be {scenario, component, records}")
    check_owner(value["scenario"])
    records = value["records"]
    if (
        not isinstance(value["component"], str)
        or not isinstance(records, list)
        or not all(isinstance(record_id, str) and record_id for record_id in records)
    ):
        raise ValueError("metadata.origin.component is a string and metadata.origin.records a list of record IDs")
    return {"scenario": value["scenario"], "component": value["component"], "records": list(records)}


def merge_patch(target: Any, patch: Any) -> Any:
    """Apply the JSON merge patch ``patch`` to ``target`` (RFC 7386) and return the result; ``target`` stays."""
    if not isinstance(patch, Mapping):
        return copy.deepcopy(patch)
    merged = copy.deepcopy(dict(target)) if isinstance(target, Mapping) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = merge_patch(merged.get(key), value)
    return merged


def patched_metadata(metadata: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """``metadata`` with the JSON merge patch ``patch`` applied, or ``ValueError``.

    The patch may not change a key of ``FIXED_KEYS``, or an ``artifact_id`` that the item has already. The patched ``scenarios`` must be valid for the
    item's kind; removing ``scenarios`` leaves it empty. A record item that its origin scenario uses stays in it:
    that scenario's record store keeps the record. An evaluation call stays in no scenario. Only ``DataStore.delete_scenario`` removes that use.
    The patched ``benchmarks`` and ``trajectory_sets`` must pass ``check_set_names``.
    """
    if not isinstance(patch, Mapping):
        raise ValueError("a metadata patch must be an object")
    patched = merge_patch(metadata, patch)
    for key in FIXED_KEYS:
        if patched.get(key) != metadata.get(key):
            raise ValueError(f"metadata.{key} is set at creation and never changes")
    if metadata["kind"] == "record" and metadata.get("evaluation_id") is not None:
        original = metadata.get("evaluation_requires_unique_reply")
        policy = patched.get("evaluation_requires_unique_reply")
        # A patch copies legacy container values. Only a literal False permits retry substitution, never 0.
        if "evaluation_requires_unique_reply" in patch and json.dumps(policy, sort_keys=True) != json.dumps(
            original, sort_keys=True
        ):
            raise ValueError("an evaluation call's reply policy is set at creation and never changes")
    if metadata.get("artifact_id") not in (None, patched.get("artifact_id")):
        raise ValueError("metadata.artifact_id is set once and never changes")
    check_finite_numbers(patched, "metadata")
    check_no_nul(patched, "metadata")
    patched["scenarios"] = check_scenarios(patched.get("scenarios", {}), metadata["kind"])
    check_set_names(patched)
    if metadata["kind"] == "record":
        origin = metadata["origin"]["scenario"]
        if origin in metadata["scenarios"] and origin not in patched["scenarios"]:
            raise ValueError(f"a record item stays in {origin!r}, the scenario that made it")
        if record_source(metadata) != INFERENCE_SOURCE and patched["scenarios"]:
            raise ValueError("a call of a run is the data of no scenario, so metadata.scenarios stays empty")
    return patched


@dataclass(frozen=True)
class ListChange:
    """The values to add to one list of an item's metadata, and the values to remove from it (RFC #1843).

    Values: ``added`` and ``removed`` are tuples of distinct non-empty strings, and no string is in both. Either can
    be empty.

    Purpose: a client builds it (``from_json``) to change one list of many items, such as a task's ``benchmarks``,
    without a read and a replace of the whole list. ``DataStore.update_lists`` applies it (``changed_lists``) to
    each item in one transaction, so that two writers that change one list keep each other's change.

    Operations: ``applied(values)`` is ``values`` without each string of ``removed``, then each string of ``added``
    that ``values`` does not have, in the order of ``added``. The other entries keep their order. A second
    ``applied`` of the result gives the same list.
    """

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # The fields hold tuples, so that a caller's later change of its list does not change the value.
        object.__setattr__(self, "added", check_names(self.added, "the added values"))
        object.__setattr__(self, "removed", check_names(self.removed, "the removed values"))
        both = set(self.added) & set(self.removed)
        if both:
            raise ValueError(f"a list change adds and removes {min(both)!r}")

    def applied(self, values: list[Any]) -> list[Any]:
        removed = set(self.removed)
        kept = [value for value in values if not isinstance(value, str) or value not in removed]
        present = {value for value in kept if isinstance(value, str)}
        return kept + [value for value in self.added if value not in present]

    @classmethod
    def from_json(cls, value: object) -> Self:
        """The change of the JSON object ``{add, remove}``: ``add`` gives ``added`` and ``remove`` gives
        ``removed``, each an array of strings. Each key can be absent, but not both. ``ValueError`` for another
        value."""
        if not isinstance(value, Mapping) or not value or not set(value) <= {"add", "remove"}:
            raise ValueError("a list change is an object of add, remove or both")
        added, removed = value.get("add", []), value.get("remove", [])
        if not isinstance(added, list) or not isinstance(removed, list):
            raise ValueError("add and remove of a list change are arrays of strings")
        return cls(tuple(added), tuple(removed))


def changed_lists(metadata: Mapping[str, Any], changes: Mapping[str, ListChange]) -> dict[str, Any]:
    """The JSON merge patch that applies ``changes`` to ``metadata``: for each key of ``changes``, the list under the
    key with ``ListChange.applied``. A missing key is an empty list, and stays missing when the change leaves it
    empty. Raise ``ValueError`` when ``changes`` is empty, or a key holds a value that is not a list.
    ``patched_metadata`` then checks the result, so a key of ``FIXED_KEYS``, or a set key on an item of another kind,
    is refused."""
    if not changes:
        raise ValueError("a change of lists names at least one key")
    patch: dict[str, Any] = {}
    for key, change in changes.items():
        values = metadata.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"metadata.{key} is not a list")
        changed = change.applied(values)
        if changed or key in metadata:
            patch[key] = changed
    return patch


def group_value(metadata: Mapping[str, Any], key: str) -> str | None:
    """The value of the group of ``key`` that an item with ``metadata`` is in: its string under ``key``, else None."""
    value = metadata.get(key)
    return value if isinstance(value, str) else None
