"""Report finalized CORAL attempts to Reef as training signal.

One ``POST /reef/report`` per attempt: the grader score, the attempt's
captured inference references, the CORAL coordinates in metadata, and a
deterministic client-supplied id so grader re-runs dedup server-side.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef_client import ReefClient

from recipes.beta.coral.examples.adapter.journal import deterministic_report_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttemptReport:
    """The reef-facing projection of one finalized CORAL attempt.

    ``calls`` are the attempt's own model calls. An agent keeps one conversation over its attempts, so the
    conversations that ``references`` end can also hold the calls of earlier attempts. A report without ``calls``
    trains all of them.
    """

    scenario: str
    agent_id: str
    commit_hash: str
    score: float
    status: str
    parent_hash: str | None = None
    run_id: str | None = None
    feedback: str | Mapping[str, Any] | None = None
    references: tuple[str, ...] = ()
    calls: tuple[str, ...] | None = None
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "coral": {
                "agent_id": self.agent_id,
                "commit_hash": self.commit_hash,
                "status": self.status,
                "parent_hash": self.parent_hash,
                "run_id": self.run_id,
                **({} if self.calls is None else {"calls": list(self.calls)}),
            },
            **dict(self.extra_metadata),
        }
        body: dict[str, Any] = {
            "agent_record_id": deterministic_report_id(self.scenario, self.agent_id, self.commit_hash),
            "score": float(self.score),
            "metadata": metadata,
        }
        if self.feedback is not None:
            body["feedback"] = self.feedback if isinstance(self.feedback, str) else dict(self.feedback)
        if self.references:
            body["references"] = list(self.references)
        return body


def report_attempt(
    reef_url: str,
    report: AttemptReport,
    *,
    token: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """POST one report; returns reef's acknowledgement.

    Raises ``ReefClientError`` when Reef answers with an error, such as 409 for
    another payload under the same client id, and ``OSError`` when it cannot be reached.
    """
    return ReefClient(reef_url, token=token, timeout_s=timeout).report(report.scenario, report.payload())
