"""CORAL test-time training through Reef: one method, one package.

- ``middleware`` — the ASGI layer that stamps Reef scenario/tag headers onto
  CORAL gateway traffic and captures Reef receipts.
- ``journal`` — the append-only call journal correlation reads.
- ``reporter`` — finalized CORAL attempts posted to ``/reef/report``.
- ``watcher`` — CORAL's on-disk attempt records, reported exactly once each.
- ``recipe`` — ``CoralRecipe``: the class of each step of the loop. Its algorithm is TTT-Discover's, the training
  backend's built-in ``tttd``.
- ``samples`` — the samples service: ``CoralSamples`` makes each scored attempt one sample and holds the
  siblings of one parent commit until the group is complete.
- ``jobs`` — control: ``CoralJobData`` makes the data of one job from complete sibling groups.
- ``bundle`` — the run's result bundle, derived from journal + reports.
- ``gateway_launcher`` — splices the middleware under CORAL's gateway (a
  ``GatewayManager`` the caller owns, or the one ``AgentManager`` builds).

The runnable example lives in ``examples/coral_demo``.
"""

from recipes.beta.coral.journal import CallJournal, CallRecord
from recipes.beta.coral.middleware import ReefGatewayMiddleware
from recipes.beta.coral.recipe import CoralRecipe
from recipes.beta.coral.reporter import AttemptReport, report_attempt
from recipes.beta.coral.watcher import AttemptWatcher, FinalizedAttempt

__all__ = [
    "AttemptReport",
    "AttemptWatcher",
    "CallJournal",
    "CallRecord",
    "CoralRecipe",
    "FinalizedAttempt",
    "ReefGatewayMiddleware",
    "report_attempt",
]
