"""What the routes of a scenario's recipe runs and of their rounds do (RFC #2370).

``start_recipe_run`` and ``stop_recipe_run`` start and stop a scenario's run; ``open_round`` checks that a round
token opens the current round, in its phase. The runs and rounds themselves are kept by
``reef.control.recipe.round_store``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from reef.control.dispatcher import Dispatcher
from reef.control.recipe.directory import read_recipe_directory
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.round_store import (
    RecipeRun,
    RoundRecord,
    ScenarioRecipeRuns,
    ScenarioRounds,
    scenario_recipe_rounds,
    scenario_recipe_runs,
)
from reef.control.scenario.live_objects import component_objectives
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.protocol.base import JsonValue


class RoundClosedError(RequestStatusError):
    """A round token whose round, attempt or phase is not the current one: the round moved on, or never opened."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_closed", status=403)


class RoundPermissionError(RequestStatusError):
    """A request that the token's phase may not make, such as ``src`` writing ``tests_state``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="round_forbidden", status=403)


def scenario_runs(dispatcher: Dispatcher, scenario: str) -> ScenarioRecipeRuns:
    """The recipe runs of ``scenario``. The caller holds the scenario's lock."""
    return scenario_recipe_runs(dispatcher.lifecycle.registry.require(scenario))


def scenario_rounds(dispatcher: Dispatcher, scenario: str, run_id: str) -> ScenarioRounds:
    """The rounds of the run ``run_id`` of ``scenario``. The caller holds the scenario's lock."""
    return scenario_recipe_rounds(dispatcher.lifecycle.registry.require(scenario), run_id)


def open_round(dispatcher: Dispatcher, credential: RoundCredential) -> tuple[ScenarioRounds, RoundRecord]:
    """The rounds of the credential's run and its current record, when the credential opens it.

    The credential's run must run; the current record must have the credential's round and attempt, and be in the
    credential's phase: ``src`` while ``src`` runs, ``tests`` while the tests run. The tests run after ``src`` ended,
    so the first call with a tests token of a round in ``src`` moves the round to ``tests``: from then on, ``src``'s
    token opens nothing. ``RoundClosedError`` otherwise. The caller holds the scenario's lock.
    """
    running = scenario_runs(dispatcher, credential.scenario).running()
    if running is None or running.run_id != credential.run_id:
        raise RoundClosedError(f"recipe run {credential.run_id} does not run")
    rounds = scenario_rounds(dispatcher, credential.scenario, credential.run_id)
    record = rounds.current()
    if record is None or (record.round, record.attempt) != (credential.round, credential.attempt):
        raise RoundClosedError(f"round {credential.round}, attempt {credential.attempt} is not the current round")
    if credential.phase == "tests" and record.stage == "src":
        record = rounds.advance(record, "tests")
    if record.stage != credential.phase:
        raise RoundClosedError(f"round {record.round} is in the {record.stage} stage, not {credential.phase}")
    return rounds, record


def require_phase(credential: RoundCredential, phase: Literal["src", "tests"], action: str) -> None:
    """Raise ``RoundPermissionError`` unless the credential is of ``phase``."""
    if credential.phase != phase:
        raise RoundPermissionError(f"only {phase} may {action}")


def start_recipe_run(dispatcher: Dispatcher, scenario: str, body: Mapping[str, JsonValue]) -> RecipeRun:
    """Start a run of the recipe directory that ``body`` names on ``scenario``.

    ``body`` holds ``source``, the digest of a recipe source, and optionally ``config``, an object merged into the
    manifest's ``config``. The manifest is read and checked first (``read_recipe_directory``); a refused one raises
    ``ValueError``, and a scenario that runs a recipe ``RunConflictError``.
    """
    unknown = sorted(set(body) - {"source", "config"})
    if unknown:
        raise ValueError(f"a recipe run takes source and config, not {unknown}")
    live = dispatcher.live
    try:
        manifest = read_recipe_directory(
            body.get("source"),
            body.get("config", {}),
            live.recipe_sources,
            component_objectives(live),
        )
    except RecipeConfigError as exc:
        raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc
    with dispatcher.lifecycle.registry.lock_for(scenario):
        return scenario_runs(dispatcher, scenario).start(
            str(body["source"]),
            manifest.target,
            manifest.config,
            actions=manifest.permissions.actions,
            objectives=manifest.permissions.objectives,
        )


def stop_recipe_run(dispatcher: Dispatcher, scenario: str, run_id: str) -> RecipeRun:
    """Stop the run ``run_id`` of ``scenario``; ``RunConflictError`` for a run that does not run. The stop writes
    the run alone: the next step of the round loop cancels the trial of its open round and decides the round
    (``RoundLoop.close``), also when control stops right after the stop."""
    with dispatcher.lifecycle.registry.lock_for(scenario):
        runs = scenario_runs(dispatcher, scenario)
        run = runs.read(run_id)
        if run is None:
            raise MissingResourceError(f"scenario {scenario!r} has no recipe run {run_id!r}")
        return runs.end(run, "stopped", "a person stopped the run")
