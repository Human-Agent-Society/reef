"""What the routes of a scenario's recipe runs and of their rounds do (RFC #2370).

``check_recipe_run`` checks a run before anything changes; ``start_recipe_run``, ``read_recipe_run`` and
``stop_recipe_run`` start, read and stop a scenario's run; ``read_round_output`` reads what the scripts of one of its
rounds printed; ``open_round`` checks that a round token opens the current round, in its phase. The runs and rounds
themselves are kept by ``reef.control.recipe.rounds.store``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from reef.control.recipe.directory import RecipeDirectory, read_recipe_directory
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.rounds.access import current_round, require_stage
from reef.control.recipe.rounds.models import KEPT_OUTPUT_ROUNDS, NEVER, RecipeRun, RoundRecord
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import train_action_progress
from reef.control.recipe.sources import RecipeSources, check_source_digest
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.live_objects import LiveObjects, component_objectives
from reef.control.scenario.scenario import Scenario
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.labels import check_labels
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue

#: The rounds that the answer of one run holds: the newest ones.
ANSWERED_ROUNDS = 20


@dataclass(frozen=True)
class RecipeRunStart:
    """A recipe run that passed every check and has not started.

    Values: ``source`` is the digest of a recipe source that the deployment keeps, and ``directory`` its checked
    recipe directory, with the run's config merged in (``read_recipe_directory``). ``deadline`` is the finite Unix time
    at which the run ends, or None for a run without one. ``labels`` are checked labels (``check_labels``).

    Purpose: ``check_recipe_run`` makes it before anything changes, and ``start_recipe_run`` starts it. Construction
    checks the types and the form of the digest; ``check_recipe_run`` checks both against the deployment.
    """

    source: str
    directory: RecipeDirectory
    deadline: float | None = None
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_source_digest(self.source)
        if not isinstance(self.directory, RecipeDirectory):
            raise TypeError("a recipe run start's directory is a RecipeDirectory")
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("a recipe run start's deadline is a finite Unix time")
        object.__setattr__(self, "labels", check_labels(self.labels))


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
    rounds = scenario_recipe_rounds(current, credential.run_id)
    record = current_round(rounds.store, credential)
    if credential.phase == "tests" and record.stage == "src":
        record = rounds.advance(record, "tests")
    require_stage(record, credential)
    return rounds, record


def require_phase(credential: RoundCredential, phase: Literal["src", "tests"], action: str) -> None:
    """Raise ``RoundPermissionError`` unless the credential is of ``phase``."""
    if credential.phase != phase:
        raise RoundPermissionError(f"only {phase} may {action}")


def run_sources(live: LiveObjects) -> RecipeSources:
    """The recipe sources of a deployment that can run a recipe directory. ``NotImplementedError``, which HTTP
    answers with 501, names the setting that is missing: no round of a run could start without it."""
    if live.recipe_sources is None:
        raise NotImplementedError("this deployment keeps no recipe sources: set reef.recipe-sources")
    if live.recipe_api_url is None:
        raise NotImplementedError("this deployment gives a round no address of Reef: set reef.recipe-api-url")
    return live.recipe_sources


def run_deadline(value: object, limit: datetime | None) -> float | None:
    """The Unix time at which a run ends: the earlier one of ``value``, the ``deadline`` of its start request, and
    ``limit``, the deadline of its manifest's budget. None for neither. ``ValueError`` unless ``value`` is None or a
    Unix time that is still to come."""
    limits = [] if limit is None else [limit.timestamp()]
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not time.time() < value < NEVER:
            raise ValueError("deadline of a recipe run is a Unix time in seconds that is still to come")
        limits.append(float(value))
    return min(limits, default=None)


def check_recipe_run(live: LiveObjects, scenario: str, body: object) -> RecipeRunStart:
    """Read and check the recipe run that ``body`` asks for on ``scenario``, which need not exist, and start nothing.

    ``body`` is an object with ``source``, the digest of a recipe source, and optionally ``config``, an object merged
    into the manifest's ``config`` (``read_recipe_directory``), ``deadline`` (``run_deadline``) and ``labels``
    (``check_labels``). Raise ``ValueError`` for a refused one, and
    ``NotImplementedError`` for a deployment without a setting that each run needs (``run_sources``).
    """
    if not isinstance(body, Mapping):
        raise ValueError("a recipe run is an object with source, config, deadline and labels")
    unknown = sorted(set(body) - {"source", "config", "deadline", "labels"})
    if unknown:
        raise ValueError(f"a recipe run takes source, config, deadline and labels, not {unknown}")
    labels = check_labels(body.get("labels", {}))
    sources = run_sources(live)
    try:
        directory = read_recipe_directory(
            body.get("source"),
            body.get("config", {}),
            sources,
            component_objectives(live),
            isolated=live.rounds_isolated,
        )
    except RecipeConfigError as exc:
        raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc
    deadline = run_deadline(body.get("deadline"), directory.manifest.budget.deadline)
    return RecipeRunStart(str(body["source"]), directory, deadline, labels)


def start_recipe_run(access: ScenarioAccess, scenario: str, start: RecipeRunStart) -> RecipeRun:
    """Start the checked run ``start`` on ``scenario``. Raise ``ScenarioNotFoundError`` for an unknown scenario, and
    ``RunConflictError`` for one that runs a recipe."""
    manifest = start.directory.manifest
    with access.locked(scenario) as current:
        return scenario_recipe_runs(current).start(
            start.source,
            manifest.target,
            manifest.config,
            actions=manifest.permissions.actions,
            objectives=manifest.permissions.objectives,
            report_schema=start.directory.report_schema,
            name=manifest.name,
            version=manifest.version,
            deadline=start.deadline,
            labels=start.labels,
        )


def read_recipe_run(access: ScenarioAccess, queue: WorkQueue, scenario: str, run_id: str) -> dict[str, JsonValue]:
    """The run ``run_id`` of ``scenario`` as its route answers it: the run, and in ``rounds`` its newest rounds, at
    most ``ANSWERED_ROUNDS``, in increasing order.

    A round holds its record (``RoundRecord.answer``) with its times and attempts (``RoundRecord.history``) and two more
    keys. ``decision`` is the round's summary with the tests' metrics and reason, or None until the round is decided.
    ``training`` is the progress of the training for whose end the next round waits (``TrainingProgress.document``),
    with the error of a failed job, or None when the round waits for none or Reef keeps nothing of it any more.
    ``MissingResourceError`` for an unknown run.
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
                record.answer()
                | record.history()
                | {
                    "decision": None if summary is None else summary.document(for_tests=True),
                    "training": None if training is None else training.document(),
                }
            )
        return run.document() | {"rounds": rounds}


def read_round_output(
    access: ScenarioAccess, scenario: str, run_id: str, round_number: int, attempt: int | None = None
) -> dict[str, JsonValue]:
    """What the scripts of ``attempt`` of round ``round_number`` of the run ``run_id`` of ``scenario`` printed, as its
    route answers it: ``round``, ``attempt``, and the output of each script (``RoundOutput.document``).

    ``attempt`` None means the newest attempt whose output Reef keeps. ``MissingResourceError`` says why there is none:
    an unknown run, round or attempt, a round that is older than the newest ``KEPT_OUTPUT_ROUNDS``, an attempt that has
    not ended, or one that left no output."""
    with access.locked(scenario) as current:
        if scenario_recipe_runs(current).read(run_id) is None:
            raise MissingResourceError(f"scenario {scenario!r} has no recipe run {run_id!r}")
        store = scenario_recipe_rounds(current, run_id)
        record, newest = store.read(round_number), store.current()
        if record is None or newest is None:
            raise MissingResourceError(f"recipe run {run_id} has no round {round_number}")
        if attempt is not None and not 1 <= attempt <= record.attempt:
            raise MissingResourceError(f"round {round_number} has no attempt {attempt}: it has 1 to {record.attempt}")
        kept = store.output_attempts(round_number)
        chosen = (kept[-1] if kept else record.attempt) if attempt is None else attempt
        output = store.output(round_number, chosen)
        if output is not None:
            return {"round": round_number, "attempt": chosen, **output.document()}
        if round_number <= newest.round - KEPT_OUTPUT_ROUNDS:
            raise MissingResourceError(
                f"the output of round {round_number} is gone: Reef keeps that of the newest {KEPT_OUTPUT_ROUNDS} rounds"
            )
        if chosen == record.attempt and record.stage != "decided":
            raise MissingResourceError(
                f"attempt {chosen} of round {round_number} has not ended: Reef keeps its output once it ends"
            )
        raise MissingResourceError(f"attempt {chosen} of round {round_number} left no output")


def stop_recipe_run(access: ScenarioAccess, scenario: str, run_id: str) -> RecipeRun:
    """Stop the run ``run_id`` of ``scenario``; ``RunConflictError`` for a run that does not run. The stop writes
    the run alone: the next step of the round loop cancels the trial of its open round and decides the round
    (``RoundLoop.close``), also when control stops right after the stop."""
    with access.locked(scenario) as current:
        runs = scenario_recipe_runs(current)
        run = runs.read(run_id)
        if run is None:
            raise MissingResourceError(f"scenario {scenario!r} has no recipe run {run_id!r}")
        return runs.end(run, "stopped", "a person stopped the run", commit_number=current.commit_number)
