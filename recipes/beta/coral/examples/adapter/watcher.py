"""Watch CORAL's finalized attempts and report each one to Reef exactly once.

CORAL's grader daemon finalizes every attempt as a JSON record under the
run's ``.coral`` directory (``public/attempts/*.json``, or
``islands/<id>/attempts/*.json`` in multi-island runs). That on-disk record
is the integration surface: this module reads the JSON directly, so the
adapter package keeps its no-CORAL-import contract while consuming the real
runtime's output.

For each newly finalized attempt the watcher resolves the attempt's
inference references from the call journal and posts one
:class:`~recipes.beta.coral.examples.adapter.reporter.AttemptReport`. What gets reported:

- ``real`` attempts, whatever their score — the recipe's round script decides what
  trains; the report is the record of what happened.
- ``grader_error`` and ``tune`` attempts are skipped: the former is the
  eval machinery failing (no policy signal in it), the latter is a config
  sweep CORAL itself excludes from optimization budgets.
- an attempt is reported once, in its first terminal state. A later regrade
  under the same commit would produce a conflicting resend of the same
  deterministic report id, which reef rejects loudly — terminal means
  terminal.

Reference resolution: the gateway journals every call with the worktree's
HEAD at call time — the *parent* the agent was editing, not the commit
``coral eval`` creates afterwards. So an attempt's calls are the journal
records carrying its agent id and its parent hash. Consecutive attempts an
agent makes from the same parent (a revert, a rejected eval retried) share
that coordinate; a call belongs to the first of them that was submitted after
it (``attempt_calls``), whenever each was graded. The report references the last
call of each conversation among them, by Reef's own rule
(``reef.core.trajectory.index.conversations``): Reef finds the earlier calls,
and refuses a report that names them.

Crash safety: the reported commits persist to a JSON state file after every
answered report. The references follow from the journal and the attempts alone,
so a report that is sent again, after a crash or a lost answer, is the same
report, and the reporter's deterministic client-supplied id makes it dedup
server-side.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any

from reef_client import ReefClient, ReefClientError

from recipes.beta.coral.examples.adapter.journal import CallJournal, CallRecord, commit_matches
from recipes.beta.coral.examples.adapter.reporter import AttemptReport, report_attempt
from reef.core.trajectory.index import conversations
from reef.protocol.records import AgentRecord, RequestType

logger = logging.getLogger(__name__)

#: ``metadata.budget_class`` values (CORAL's attempt classification) the
#: watcher reports. Attempts without the key are ``real`` (CORAL default).
_REPORTED_BUDGET_CLASSES = frozenset({"real"})

#: The answers that refuse one report for its content. Another error, such as an expired token or a proxy's 502, says
#: nothing about the report, which waits for the next poll.
_REFUSED_STATUSES = frozenset({400, 409, 413, 422})


@dataclass(frozen=True)
class SubmittedAttempt:
    """The slice of CORAL's on-disk attempt record the adapter consumes.

    ``timestamp`` is the ISO time of the submission, which grading does not change.
    """

    commit_hash: str
    agent_id: str
    score: float | None
    status: str
    parent_hash: str | None
    timestamp: str
    title: str = ""
    feedback: str = ""
    budget_class: str = "real"
    archived: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubmittedAttempt:
        datetime.fromisoformat(data["timestamp"])  # ValueError: a record without its time is malformed
        metadata = data.get("metadata") or {}
        budget_class = metadata.get("budget_class")
        if budget_class not in ("real", "grader_error", "tune"):
            budget_class = "real"
        score = data.get("score")
        return cls(
            commit_hash=data["commit_hash"],
            agent_id=data["agent_id"],
            score=float(score) if score is not None else None,
            status=data.get("status", "crashed"),
            parent_hash=data.get("parent_hash"),
            timestamp=data["timestamp"],
            title=data.get("title", ""),
            feedback=data.get("feedback", ""),
            budget_class=budget_class,
            archived=metadata.get("archived") is True,
        )


def iter_attempt_files(coral_dir: Path) -> Iterator[Path]:
    """Every attempt JSON under a run's ``.coral`` directory.

    Single-island runs keep attempts in ``public/attempts/``; multi-island
    runs shard them under ``islands/<id>/attempts/``. Both layouts are
    scanned so the watcher does not care which mode the run used.
    """
    for attempts_dir in (
        coral_dir / "public" / "attempts",
        *sorted((coral_dir / "islands").glob("*/attempts")),
    ):
        if attempts_dir.is_dir():
            yield from sorted(attempts_dir.glob("*.json"))


def read_attempts(coral_dir: Path) -> list[SubmittedAttempt]:
    """Parse every attempt record, graded or not, in the order of their submission.

    Malformed files (a write races the scan; CORAL writes atomically, but a
    foreign file could sit in the directory) are skipped, never fatal.
    """
    attempts: list[SubmittedAttempt] = []
    for path in iter_attempt_files(coral_dir):
        try:
            attempts.append(SubmittedAttempt.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
            continue
    attempts.sort(key=lambda a: instant(a.timestamp))
    return attempts


def read_finalized_attempts(coral_dir: Path) -> list[SubmittedAttempt]:
    """The attempts that the grader finished, unarchived, oldest first."""
    return [a for a in read_attempts(coral_dir) if a.status != "pending" and not a.archived]


def instant(timestamp: str) -> float:
    """The seconds since the epoch of an ISO time."""
    return datetime.fromisoformat(timestamp).timestamp()


def attempt_calls(
    attempt: SubmittedAttempt, attempts: Sequence[SubmittedAttempt], records: Sequence[CallRecord]
) -> list[str]:
    """The receipts of the journal ``records`` that belong to ``attempt``, each once: the calls of its agent from its
    parent commit that ended by its submission, and after that of the attempt before it from the same parent.

    ``attempts`` are all attempts of the run, pending ones included. A later record or attempt never changes the
    result, since both carry the time at which they were written."""
    if not attempt.parent_hash:
        return []
    end = instant(attempt.timestamp)
    earlier = [
        instant(other.timestamp)
        for other in attempts
        if (other.agent_id, other.parent_hash) == (attempt.agent_id, attempt.parent_hash)
        and instant(other.timestamp) < end
    ]
    start = max(earlier, default=float("-inf"))
    calls = [
        record.agent_record_id
        for record in records
        if record.agent_record_id
        and record.agent_id == attempt.agent_id
        and commit_matches(record.commit_hash, attempt.parent_hash)
        and start < instant(record.timestamp) <= end
    ]
    return list(dict.fromkeys(calls))


class AttemptWatcher:
    """Poll a run's attempts and report each finalized one to Reef once.

    Drive it with :meth:`poll_once` from any loop the caller owns, or run
    :meth:`run` on a thread beside CORAL's monitor loop, with a final
    :meth:`poll_once` after the run stops (see ``README.md``).
    ``self.reports`` accumulates every acknowledged report in post order.
    """

    def __init__(
        self,
        *,
        coral_dir: Path,
        journal: CallJournal,
        reef_url: str,
        scenario: str,
        run_id: str,
        token: str | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.coral_dir = Path(coral_dir)
        self.journal = journal
        self.reef_url = reef_url
        self.scenario = scenario
        self.run_id = run_id
        self.token = token
        self.state_path = Path(state_path) if state_path else self.coral_dir / "reef_reported.json"
        self.reports: list[AttemptReport] = []
        self._reported: set[str] = set()  # commit hashes that reef answered for, or skipped for good
        self._load_state()

    # -- state persistence --------------------------------------------------

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._reported = set(state.get("reported_commits", []))
        except (json.JSONDecodeError, OSError, TypeError):
            logger.warning("unreadable watcher state at %s; starting fresh", self.state_path)

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"reported_commits": sorted(self._reported)})
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.state_path)

    # -- reference resolution ------------------------------------------------

    def _conversation_ends(self, calls: Sequence[str]) -> tuple[str, ...]:
        """The last call of each conversation of ``calls``, in the order of their first calls. A call that the scenario
        no longer keeps is left out. Any other failed read raises ``ReefClientError`` or ``OSError``."""
        client = ReefClient(self.reef_url, token=self.token)
        kept: list[tuple[int, AgentRecord]] = []
        for call in calls:
            try:
                detail = client.record(self.scenario, call)
            except ReefClientError as exc:
                if exc.code != "record_not_found":
                    raise
                logger.warning("the scenario no longer keeps the call %s; its attempt goes out without it", call)
                continue
            record = AgentRecord.create(
                scenario=self.scenario,
                request_type=RequestType.INFERENCE,
                payload=detail["payload"],
                agent_record_id=call,
            )
            kept.append((detail["sequence"], record))
        # Reef links the calls in the order in which it stored them.
        kept.sort(key=lambda entry: entry[0])
        return tuple(
            conversation[-1].agent_record_id for conversation in conversations([record for _, record in kept])
        )

    def _settle(self, attempt: SubmittedAttempt) -> None:
        """Never look at the attempt again."""
        self._reported.add(attempt.commit_hash)
        self._save_state()

    # -- the poll ------------------------------------------------------------

    def poll_once(self) -> list[AttemptReport]:
        """Report every newly finalized attempt that has a score; returns the reports posted.

        An attempt that ended without a score, such as a crashed one, gets no
        report: the recipe cannot train on it, and Reef refuses it. A report
        that Reef refuses for its content is logged as an error and not sent
        again. After any other failure, the next poll sends the same report
        again.
        """
        posted: list[AttemptReport] = []
        # The attempts first: a call that ended before a submission is in the journal by then.
        attempts = read_attempts(self.coral_dir)
        records = self.journal.records()
        for attempt in attempts:
            if attempt.status == "pending" or attempt.archived or attempt.commit_hash in self._reported:
                continue
            if attempt.budget_class not in _REPORTED_BUDGET_CLASSES:
                self._settle(attempt)
                continue
            if attempt.score is None:
                self._settle(attempt)
                logger.info("attempt %s has no score (%s); not reported", attempt.commit_hash[:12], attempt.status)
                continue
            calls = attempt_calls(attempt, attempts, records)
            try:
                report = AttemptReport(
                    scenario=self.scenario,
                    agent_id=attempt.agent_id,
                    commit_hash=attempt.commit_hash,
                    score=attempt.score,
                    status=attempt.status,
                    parent_hash=attempt.parent_hash,
                    run_id=self.run_id,
                    feedback=attempt.feedback or None,
                    references=self._conversation_ends(calls),
                    calls=tuple(calls),
                )
                ack = report_attempt(self.reef_url, report, token=self.token)
            except (ReefClientError, OSError, HTTPException) as exc:
                if isinstance(exc, ReefClientError) and exc.status in _REFUSED_STATUSES:
                    self._settle(attempt)
                    logger.error("Reef refused the report of attempt %s: %s", attempt.commit_hash[:12], exc)
                    continue
                logger.warning("the report of attempt %s waits for the next poll: %s", attempt.commit_hash[:12], exc)
                continue
            self._settle(attempt)
            self.reports.append(report)
            posted.append(report)
            logger.info(
                "reported attempt %s (agent=%s score=%s refs=%d ack=%s)",
                attempt.commit_hash[:12],
                attempt.agent_id,
                attempt.score,
                len(report.references),
                ack.get("agent_record_id"),
            )
        return posted

    def run(self, stop_event: Any, interval_s: float = 5.0) -> None:
        """Poll until ``stop_event`` is set, then drain one final time."""
        while not stop_event.is_set():
            self.poll_once()
            stop_event.wait(interval_s)
        self.poll_once()
