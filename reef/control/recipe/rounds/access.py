"""Which round a round token opens, read from the store of its scenario (RFC #2370).

The authentication middleware checks a token's signature, scenario and expiry (``reef.core.http.auth``). Only the
round store knows whether the token's round is still open. Control checks it under the scenario's lock
(``reef.control.operations.recipe_rounds.open_round``). The inference service, which loads no scenario, checks it in
the scenario's store before a script's call to the served model or to a named model (``require_open_round``).
"""

from __future__ import annotations

import time

from reef.control.recipe.rounds.models import RUNS_STORE_NAME, RoundRecord
from reef.control.recipe.rounds.store import read_newest_rounds, read_run
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.storage.scenario.state_documents import StateStoreReads
from reef.storage.scenario.store import ScenarioStorage


class RoundClosedError(RequestStatusError):
    """A round token whose round, attempt or phase is not the current one: the round moved on, or never opened."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_closed", status=403)


def current_round(store: StateStoreReads, credential: RoundCredential) -> RoundRecord:
    """The current record of the credential's run in ``store``, the scenario's store of recipe runs.

    ``RoundClosedError`` when the run does not run, its deadline passed, or its current record has another round or
    attempt than the credential. The deadline counts here at once, also before the round loop ends the run. The
    caller checks the stage (``require_stage``)."""
    run = read_run(store, credential.run_id)
    if run is None or run.state != "running":
        raise RoundClosedError(f"recipe run {credential.run_id} does not run")
    if run.deadline is not None and time.time() > run.deadline:
        raise RoundClosedError(f"the deadline of recipe run {credential.run_id} passed")
    record = next(iter(read_newest_rounds(store, credential.run_id, 1)), None)
    if record is None or (record.round, record.attempt) != (credential.round, credential.attempt):
        raise RoundClosedError(f"round {credential.round}, attempt {credential.attempt} is not the current round")
    return record


def require_stage(record: RoundRecord, credential: RoundCredential) -> None:
    """Raise ``RoundClosedError`` unless the round of ``record`` runs the credential's script."""
    if record.stage != credential.phase:
        raise RoundClosedError(f"round {record.round} is in the {record.stage} stage, not {credential.phase}")


def require_open_round(storage: ScenarioStorage, credential: RoundCredential) -> None:
    """Raise ``RoundClosedError`` unless the credential's round is open and runs the credential's script now.

    It reads the scenario's store in ``storage`` and changes nothing, so it needs no lock and no loaded scenario. Each
    call reads the store: with a kept answer, a script of a closed round could call a model. It blocks on the store:
    call it off the event loop."""
    with storage.state_reads(credential.scenario) as states:
        record = current_round(states.open(RUNS_STORE_NAME), credential)
    require_stage(record, credential)


__all__ = ["RoundClosedError", "current_round", "require_open_round", "require_stage"]
