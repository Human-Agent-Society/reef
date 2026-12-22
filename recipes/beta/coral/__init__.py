"""The client side of CORAL test-time training: it connects a CORAL run to Reef.

- ``middleware`` — the ASGI layer that stamps Reef scenario/tag headers onto
  CORAL gateway traffic and captures Reef receipts.
- ``journal`` — the append-only call journal correlation reads.
- ``reporter`` — finalized CORAL attempts posted to ``/reef/report``.
- ``watcher`` — CORAL's on-disk attempt records, reported exactly once each.
- ``gateway_launcher`` — splices the middleware under CORAL's gateway (a
  ``GatewayManager`` the caller owns, or the one ``AgentManager`` builds).

The recipe directory ``recipe/`` trains on the reports, in rounds. ``README.md`` says how to connect a CORAL run.
"""

from recipes.beta.coral.journal import CallJournal, CallRecord
from recipes.beta.coral.middleware import ReefGatewayMiddleware
from recipes.beta.coral.reporter import AttemptReport, report_attempt
from recipes.beta.coral.watcher import AttemptWatcher, FinalizedAttempt

__all__ = [
    "AttemptReport",
    "AttemptWatcher",
    "CallJournal",
    "CallRecord",
    "FinalizedAttempt",
    "ReefGatewayMiddleware",
    "report_attempt",
]
