"""What the routes of a scenario's recipe runs and of their rounds do (RFC #2370).

``start_recipe_run``, ``read_recipe_run`` and ``stop_recipe_run`` start, read and stop a scenario's run; ``open_round`` checks that a round
token opens the current round, in its phase. The runs and rounds themselves are kept by
``reef.control.recipe.rounds.store``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from reef.control.recipe.directory import read_recipe_directory
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.rounds.access import current_round, require_stage
from reef.control.recipe.rounds.models import RUNS_STORE_NAME, RecipeRun, RoundRecord
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import train_action_progress
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.live_objects import LiveObjects, component_objectives
from reef.control.scenario.scenario import Scenario
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue

#: The rounds that the answer of one run holds: the newest ones.
ANSWERED_ROUNDS = 20


class RoundPermissionError(RequestStatusError):
    """A request that the token's phase may not make, such as ``src`` writing ``tests_state``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_forbidden", status=403)


def open_round(current: Scenario, credential: RoundCredential) -> tuple[ScenarioRounds, RoundRecord]:
    """The rounds of the credential's run and its current record, when the credential opens it.

    The credential's run must run; the current record must have the credential's round and attempt, and be in the
    credential's phase: ``src`` while ``src`` runs, ``tests`` while the tests run. The tests run after ``src`` ended,
    so the first call with a tests token of a round in ``src`` moves the round to ``tests``: from then on, ``src``'s
    token opens nothing. ``RoundClosedError`` otherwise. The caller holds the scenario's lock.
    """
    store = current.store.tasks.open(RUNS_STORE_NAME)
    rounds, record = current_round(store, credential)
    if credential.phase == "tests" and record.stage == "src":
        record = rounds.advance(record, "tests")
    require_stage(record, credential)
    return rounds, record


def require_phase(credential: RoundCredential, phase: Literal["src", "tests"], action: str) -> None:
    """Raise ``RoundPermissionError`` unless the credential is of ``phase``."""
    if credential.phase != phase:
        raise RoundPermissionError(f"only {phase} may {action}")


def start_recipe_run(
    access: ScenarioAccess, live: LiveObjects, scenario: str, body: Mapping[str, JsonValue]
) -> RecipeRun:
    """Start a run of the recipe directory that ``body`` names on ``scenario``.

    ``body`` holds ``source``, the digest of a recipe source, and optionally ``config``, an object merged into the
    manifest's ``config``. The manifest is read and checked first (``read_recipe_directory``); a refused one raises
    ``ValueError``, and a scenario that runs a recipe ``RunConflictError``.
    """
    unknown = sorted(set(body) - {"source", "config"})
    if unknown:
        raise ValueError(f"a recipe run takes source and config, not {unknown}")
    try:
        manifest = read_recipe_directory(
            body.get("source"),
            body.get("config", {}),
            live.recipe_sources,
            component_objectives(live),
        )
    except RecipeConfigError as exc:
        raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc
    with access.locked(scenario) as current:
        return scenario_recipe_runs(current).start(
            str(body["source"]),
            manifest.target,
            manifest.config,
            actions=manifest.permissions.actions,
            objectives=manifest.permissions.objectives,
        )


def read_recipe_run(access: ScenarioAccess, queue: WorkQueue, scenario: str, run_id: str) -> dict[str, JsonValue]:
    """The run ``run_id`` of ``scenario`` as its route answers it: the run, and in ``rounds`` its newest rounds, at
    most ``ANSWERED_ROUNDS``, in increasing order.

    A round holds its record (``RoundRecord.document``) with two more keys. ``decision`` is the round's summary with
    the tests' metrics and reason, or None until the round is decided. ``training`` is the progress of the training
    for whose end the next round waits (``TrainingProgress.document``), with the error of a failed job, or None when
    the round waits for none or Reef keeps nothing of it any more. ``MissingResourceError`` for an unknown run.
    """
    with access.locked(scenario) as current:
        run = scenario_recipe_runs(current).read(run_id)
        if run is None:
            raise MissingResourceError(f"scenario {scenario!r} has no recipe run {run_id!r}")
        store = scenario_recipe_rounds(current, run_id)
        records = store.newest(ANSWERED_ROUNDS)
        # One read of the commits for all the rounds: a scenario may have many.
        waits = any(record.resume is not None and record.resume.done is not None for record in records)
        history = current.store.history() if waits else ()
        rounds: list[JsonValue] = []
        for record in records:
            # Control stores the summary before it marks the round decided, and may stop between the two.
            summary = store.summary(record.round) if record.stage == "decided" else None
            key = None if record.resume is None else record.resume.done
            training = None if key is None else train_action_progress(current, queue, run_id, key, history)
            rounds.append(
                record.document()
                | {
                    "decision": None if summary is None else summary.document(for_tests=True),
                    "training": None if training is None else training.document(),
                }
            )
        return run.document() | {"rounds": rounds}


def stop_recipe_run(access: ScenarioAccess, scenario: str, run_id: str) -> RecipeRun:
    """Stop the run ``run_id`` of ``scenario``; ``RunConflictError`` for a run that does not run. The stop writes
    the run alone: the next step of the round loop cancels the trial of its open round and decides the round
    (``RoundLoop.close``), also when control stops right after the stop."""
    with access.locked(scenario) as current:
        runs = scenario_recipe_runs(current)
        run = runs.read(run_id)
        if run is None:
            raise MissingResourceError(f"scenario {scenario!r} has no recipe run {run_id!r}")
        return runs.end(run, "stopped", "a person stopped the run")
