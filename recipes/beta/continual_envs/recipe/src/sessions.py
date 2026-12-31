"""The traffic sessions of the scenario, and the record folders that a generation run reads from them.

A session is a report whose every call has the source tag. The report scores the session, and its last reference is the
session's last call, whose request holds the whole conversation. One session becomes one record folder::

    <source folder>/session.json   {record_id, score, feedback, calls, request, response}

Of the report it keeps only ``score`` and ``feedback``, never its metadata, so no verifier output reaches the run.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The name of the run source that carries the sessions; the spec's mine stage reads it.
SOURCE_NAME = "traffic"
#: The keys that Reef adds to the provider's request body when it records a call.
RECORDED_KEYS = ("metadata", "artifact_id", "response")


@dataclass(frozen=True)
class Session:
    """A traffic session, by its records.

    Values: ``report`` is the ID of its report. ``calls`` holds the IDs of its calls, those of the trajectories that
    the report references, in reference order, each once. ``last`` is the call that the report references last. ``score``
    is the report's score, or None. Purpose: ``read_session`` makes it, and ``failed_sessions`` picks those of a window
    that a run builds from.
    """

    report: str
    calls: tuple[str, ...]
    last: str
    score: float | None


def kept_record(reef: Reef, record_id: str) -> dict[str, Any] | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def read_session(
    reef: Reef, report_id: str, tag: tuple[str, str], tags: Mapping[str, Mapping[str, Any]]
) -> Session | None:
    """The session of the report ``report_id``, or None for a report that is no traffic session: without references,
    with a call that lacks the ``tag`` or that the scenario no longer keeps, or with a reference inside the trajectory
    of another one. ``tags`` holds the tags of calls that the script knows already."""
    report = kept_record(reef, report_id)
    if report is None or not report["references"]:
        return None
    references = report["references"]
    known = dict(tags)
    calls: dict[str, None] = {}
    for reference in references:
        end = kept_record(reef, reference)
        trajectory = [] if end is None else end.get("trajectory") or []
        names = [call["record"] for call in trajectory]
        if end is None or not names or not all(call["kept"] for call in trajectory):
            return None
        if any(other in names for other in references if other != reference):
            return None
        known[reference] = end["tags"]
        calls.update(dict.fromkeys(names))
    name, value = tag
    for call in calls:
        if call not in known:
            detail = kept_record(reef, call)
            known[call] = {} if detail is None else detail["tags"]
        if known[call].get(name) != value:
            return None
    score = report.get("score")
    number = float(score) if isinstance(score, int | float) and not isinstance(score, bool) else None
    return Session(report_id, tuple(calls), references[-1], number)


def failed_sessions(window: Sequence[Session], max_score: float, repeated: Set[str]) -> list[dict[str, Any]]:
    """The sessions of ``window`` that a run builds from: each ``{report, last, calls}``, with the IDs of its calls up to
    the last one. These are the sessions that scored at most ``max_score``. A call belongs to the
    first session of the window that has it: a session whose last call an earlier session has gives none, and neither
    does one of the reports ``repeated``, whose last call an earlier report scored."""
    chosen = []
    seen: set[str] = set()
    for session in window:
        own = [call for call in session.calls if call not in seen]
        seen.update(own)
        if session.report in repeated or session.last not in own or session.score is None or session.score > max_score:
            continue
        chosen.append({"report": session.report, "last": session.last, "calls": own[: own.index(session.last) + 1]})
    return chosen


def run_source(
    reef: Reef, window: int, sessions: Sequence[Mapping[str, Any]], max_bytes: int
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """The source of the run of the window number ``window``, ``{name, kind, id, files}``, and the IDs of the records of
    each session in it, its calls and then its report, by its source folder.

    The files are ``{"<source folder>/session.json": text}`` in canonical JSON, so the same sessions give the same
    source. The sessions fit in order while their files together hold at most ``max_bytes`` bytes. A session that does
    not fit, or whose records the scenario no longer keeps, is left out."""
    files: dict[str, str] = {}
    records: dict[str, list[str]] = {}
    size_bytes = 0
    for session in sessions:
        report, last = kept_record(reef, session["report"]), kept_record(reef, session["last"])
        if report is None or last is None:
            print(f"window {window} leaves out the session {session['report']}: its records are gone")
            continue
        text = json.dumps(session_document(report, last, len(session["calls"])), ensure_ascii=False, sort_keys=True)
        length_bytes = len(text.encode())
        if size_bytes + length_bytes > max_bytes:
            print(f"window {window} leaves out the session {session['report']}: it is over the source limit")
            continue
        folder = source_folder(session["report"])
        files[f"{folder}/session.json"] = text
        records[folder] = [*session["calls"], session["report"]]
        size_bytes += length_bytes
    return {"name": SOURCE_NAME, "kind": "records", "id": f"generation-{window:05d}", "files": files}, records


def session_document(report: Mapping[str, Any], last: Mapping[str, Any], calls: int) -> dict[str, Any]:
    """The content of a session's ``session.json``: ``last`` is its last call, as the provider saw it."""
    feedback, payload, score = report["payload"].get("feedback"), last["payload"], report.get("score")
    return {
        "record_id": report["agent_record_id"],
        "score": None if score is None else float(score),
        "feedback": feedback if isinstance(feedback, str) else None,
        "calls": calls,
        "request": {key: value for key, value in payload.items() if key not in RECORDED_KEYS},
        "response": payload.get("response"),
    }


def source_folder(record_id: str) -> str:
    """The folder of the report ``record_id``: its ID when that is a safe directory name, else a name of its hash."""
    safe = re.fullmatch(r"[A-Za-z0-9_.-]{1,255}", record_id) and record_id not in (".", "..")
    if safe and not record_id.startswith("reef-id-"):
        return record_id
    return "reef-id-" + hashlib.sha256(record_id.encode()).hexdigest()


def start_request_id(generator: str, source: Mapping[str, Any], attempt: int) -> str:
    """The request ID of the start of ``generator``'s run on ``source`` in ``attempt``: the hex SHA-256 of the three as
    canonical JSON. A start whose answer was lost thus finds its run again, and a new attempt or another window gets
    another run."""
    canonical = json.dumps([generator, source, attempt], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
