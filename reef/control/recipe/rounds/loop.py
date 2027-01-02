"""Control's round loop: it runs each scenario's recipe run round by round (RFC #2370).

For each loaded scenario with a running recipe run, one step of the loop does the next thing that the run needs:

- No round is open, or the current round is decided: open the next round and queue its trial (``RoundWork``),
  with the history of the decided rounds and the files that the last one carried. A decided round whose script
  finished the run ends it as ``finished`` instead; one whose script set a resume condition (``RoundResume``) waits
  until it holds.
- The current round's trial runs: wait.
- The trial ended with an error, or its item failed: run the round again as its next attempt, up to
  ``MAX_ATTEMPTS``; then the run fails.
- The trial ended: decide the round. The candidate that the tests activate serves, when ``src`` proposed it; a recipe
  without tests serves the last candidate of the round. The round keeps what serves when that is neither
  its choice nor the artifact that served when its attempt opened. The round's summary and carried files go to the
  next round.

A run also ends when its budget's deadline passes, or when a person stops it; the next step then closes its open
round: it cancels the round's trial and decides the round as failed. The loop keeps nothing in memory but the
manifest of each source: each step reads the runs, the round and the trial's item, so a restart of control or
another control instance goes on from the store. The loop stops when control loses its lease.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path

from reef.control.recipe.rounds.models import RecipeRun, RoundRecord, RoundResume
from reef.control.recipe.rounds.store import (
    ScenarioRecipeRuns,
    ScenarioRounds,
    round_evaluation,
    runs_generation,
    scenario_recipe_rounds,
    scenario_recipe_runs,
)
from reef.control.recipe.rounds.training import train_action_progress
from reef.control.recipe.sources import RecipeSourceError, RecipeSourceNotFoundError, RecipeSources, unpack_source
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.core.recipe_rounds.manifest import RecipeManifest, RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.core.work.evaluation import RECIPE_ROUNDS_CONTRACT, round_result_of
from reef.core.work.queue import WorkItem
from reef.core.work.recipe_rounds import (
    ISOLATED_RECIPE_ROUND_KIND,
    RECIPE_ROUND_KIND,
    RECIPE_ROUNDS_QUEUE,
    RoundTrialResult,
    RoundWork,
    round_item_id,
)
from reef.execution.workers import IntervalWorker
from reef.protocol.base import ReefError, failure_text
from reef.protocol.records import RequestType
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)

#: The attempts of one round before its run fails.
MAX_ATTEMPTS = 3
#: The seconds that a round's tokens open the routes beyond the timeouts of its scripts.
TOKEN_GRACE_SECONDS = 3600
#: The seconds between two steps of the loop.
STEP_SECONDS = 5.0


class RoundChoiceError(ReefError):
    """The artifact that a round chose cannot serve: the scenario does not list it as an artifact of the component,
    or its snapshot cannot be restored. The message says why.

    Purpose: ``RoundActivation`` raises it; the loop then runs the round again as its next attempt.
    """


class RoundKeepsActiveError(ReefError):
    """The artifact that a round chose does not serve, and the active artifact stays: the active one is neither the
    choice nor the artifact that it may replace. The message names it.

    Purpose: ``RoundActivation`` raises it; the loop then decides the round and keeps what serves.
    """


class RoundActivation(ABC):
    """What the loop asks of the dispatcher: serve a candidate that a round chose.

    Purpose: ScenarioServing implements it; the loop serves each round's choice through it.
    """

    @abstractmethod
    def activate_round_artifact(
        self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
    ) -> None:
        """Make ``artifact_id`` the active artifact of ``component`` of ``scenario``, and publish what the scenario
        serves. ``component`` may be None when the scenario has one component.

        ``replaces`` is the artifact that the choice may replace, or None when none was active. A choice that is
        active already changes nothing, and is only published again. Raise ``RoundKeepsActiveError`` when a third
        artifact is active, and ``RoundChoiceError`` when the choice cannot serve, both before
        anything changes. Any other error, such as a commit that waits or a lost control lease, says nothing of the
        choice: the loop decides the round again at its next step."""


class RoundLoop(IntervalWorker):
    """The loop of a control process that runs the recipe runs of the loaded scenarios (module docstring).

    Values: ``registry`` holds the loaded scenarios; ``queue`` holds the round trials; ``sources`` holds the recipe
    directories, or is None in a deployment that keeps none; ``activation`` serves the candidates. With ``isolated``,
    only a worker that gives each round a sandbox of its own takes the trials that the loop queues. One step of every
    loaded scenario runs each ``step_seconds``, a positive number, and at once after a decision and when the watcher
    of the shared store sees a trial that ran to its end (``wake``). ``manifests`` keeps the manifest of each recipe
    source that a step read, by digest: the bytes of a digest never change. ``ended`` is set by the first
    ``begin_stop`` or ``stop`` and never cleared, under ``lifecycle_lock`` with ``start``: a loop that began to stop
    never starts again, since control lost its lease and another instance runs the rounds now.

    Purpose: the assembly of a process that runs control starts one. ``run_round`` is one step of every scenario (an
    ``IntervalWorker`` round, not a recipe round), and ``step_scenario`` the step of one scenario, which a test calls
    directly.
    """

    def __init__(
        self,
        registry: ScenarioRegistry,
        queue: WorkQueue,
        sources: RecipeSources | None,
        activation: RoundActivation,
        *,
        isolated: bool = False,
        step_seconds: float = STEP_SECONDS,
    ) -> None:
        super().__init__(
            thread_name="reef-round-loop",
            interval_seconds=step_seconds,
            round_error="the round loop failed a step",
        )
        self.registry = registry
        self.queue = queue
        self.sources = sources
        self.activation = activation
        self.round_kind = ISOLATED_RECIPE_ROUND_KIND if isolated else RECIPE_ROUND_KIND
        #: The manifest of each recipe source that the loop read, by its digest: a source never changes.
        self.manifests: dict[str, RecipeManifest] = {}
        self.manifests_lock = threading.Lock()
        #: Scenarios observed with no open runs at ``(id(current), runs_generation(name))``.
        self.idle_scenarios: dict[str, tuple[int, tuple[int, int]]] = {}
        #: Serializes ``start`` with ``begin_stop`` and ``stop``, so a stop during a start is never cleared.
        self.lifecycle_lock = threading.Lock()
        #: Set by the first stop, and never cleared: the loop never runs again.
        self.ended = False

    def start(self) -> None:
        with self.lifecycle_lock:
            if self.ended:
                return
            super().start()

    def begin_stop(self) -> None:
        with self.lifecycle_lock:
            self.ended = True
            super().begin_stop()

    def stop(self) -> None:
        with self.lifecycle_lock:
            self.ended = True
        super().stop()

    def run_round(self) -> None:
        """One step of each loaded scenario with open runs; idle scenarios skip locking."""
        for current in self.registry.loaded_scenarios():
            if self.stopped.is_set():
                # Control lost its lease, or the process stops: another instance runs the rounds now.
                return
            if self.idle_scenarios.get(current.name) == (id(current), runs_generation(current.name)):
                continue
            try:
                self.step_scenario(current.name)
            except Exception:
                logger.exception("the round loop failed a step of scenario %r", current.name)

    def step_scenario(self, scenario: str) -> None:
        """One step of the recipe runs of ``scenario``: close the open round of each ended open run (``close``), then
        take the next step of the running run, if it has one. Downloads and unpacks recipe manifests outside
        ``lock_for(scenario)``."""
        pending_run: RecipeRun | None = None
        manifest: RecipeManifest | str | None = None
        with self.registry.lock_for(scenario):
            # A stop while the step waited for the lock: another control instance may run the rounds now.
            if self.stopped.is_set():
                return
            current = self.registry.get_optional(scenario)
            if current is None:
                self.idle_scenarios.pop(scenario, None)
                return
            runs = scenario_recipe_runs(current)
            open_list = runs.open_runs()
            for ended in open_list:
                if ended.state != "running":
                    self.close(current, ended, runs=runs)
            run = next((item for item in open_list if item.state == "running"), None)
            if run is None:
                self.idle_scenarios[scenario] = (id(current), runs_generation(scenario))
                return
            self.idle_scenarios.pop(scenario, None)
            with self.manifests_lock:
                manifest = self.manifests.get(run.source)
            if manifest is None:
                pending_run = run
            else:
                self.step_running_run(current, run, manifest, runs)
                return
        if pending_run is not None:
            loaded_manifest = self.manifest(pending_run)
            with self.registry.lock_for(scenario):
                if self.stopped.is_set():
                    return
                current = self.registry.get_optional(scenario)
                if current is None:
                    self.idle_scenarios.pop(scenario, None)
                    return
                runs = scenario_recipe_runs(current)
                latest_run = runs.read(pending_run.run_id)
                if latest_run is None or latest_run.state != "running":
                    return
                self.step_running_run(current, latest_run, loaded_manifest, runs)

    def step_running_run(
        self,
        current: Scenario,
        run: RecipeRun,
        manifest: RecipeManifest | str,
        runs: ScenarioRecipeRuns,
    ) -> None:
        if isinstance(manifest, str):
            runs.end(run, "failed", manifest, commit_number=current.commit_number)
            return
        limit = manifest.budget.deadline
        if run.deadline is None and limit is not None:
            # A run of a release that kept no deadline: keep it now, so that the round's tokens end with it too
            # (``current_round``).
            run = runs.write(replace(run, deadline=limit.timestamp()))
        if run.deadline is not None and time.time() > run.deadline:
            # The run ends first; the next step closes its open round (``close``).
            runs.end(run, "finished", "the run's deadline passed", commit_number=current.commit_number)
            return
        rounds = scenario_recipe_rounds(current, run.run_id)
        record = rounds.current()
        if record is not None and record.stage == "decided":
            if record.finish_reason is not None:
                runs.end(run, "finished", record.finish_reason, commit_number=current.commit_number)
                return
            if record.resume is not None and not self.resumes(current, rounds, record.resume):
                return
        if record is None or record.stage == "decided":
            self.open(current, run, manifest, rounds, 0 if record is None else record.round + 1, 1)
            return
        item = self.round_item(run, record)
        if item is None:
            # The round opened, and its item was never queued, such as when control stopped in between.
            self.queue_trial(current, run, manifest, rounds, record)
            return
        if not item.final:
            return
        result = round_result_of(item)
        if result is not None and result.output is not None:
            # First of all, so that no later step that stops leaves the attempt without its output.
            rounds.write_output(record, result.output)
        if result is None or result.error is not None:
            # An item without a result says why it ended, such as that no worker can receive it.
            error = (item.error or "the round's trial failed") if result is None else result.error
            self.retry(current, run, manifest, runs, rounds, record, str(error))
            return
        self.decide(current, run, manifest, runs, rounds, record, result)

    def round_item(self, run: RecipeRun, record: RoundRecord) -> WorkItem | None:
        """The queued trial of ``record`` without its payload, which holds the run's history and the carried files: each
        step of a trial that runs for hours reads it."""
        item_id = round_item_id(run.run_id, record.round, record.attempt)
        found = self.queue.read_items(RECIPE_ROUNDS_QUEUE, [item_id], payload=False)
        return found[0] if found else None

    def drop_payload(self, run: RecipeRun, record: RoundRecord) -> None:
        """Drop what the trial of ``record`` received: the history of the run and the carried files. The trial ended and
        no attempt reads them again, but its item stays for the retention of the queue, so the history of each round
        would stay once for each later round. Its result stays: a control instance that lost its lease can still read
        it."""
        item_id = round_item_id(run.run_id, record.round, record.attempt)
        self.queue.maintenance.drop_payload(RECIPE_ROUNDS_QUEUE, item_id)

    def resumes(self, current: Scenario, rounds: ScenarioRounds, resume: RoundResume) -> bool:
        """Whether the condition ``resume`` of the next round of ``rounds``' run holds now."""
        if resume.at is not None:
            return time.time() >= resume.at
        if resume.new_records is not None and resume.after_sequence is not None:
            records = current.records
            kind = None if resume.request_type is None else RequestType(resume.request_type)
            removed_after = 0
            if resume.retained_before is not None and resume.lost_before is not None:
                # Retention removes the oldest records first: of those it removed since the call, the ones beyond the
                # records kept up to the cursor then came after it. The loss is read before the count, so a record
                # that retention removes between the two reads counts in neither, never in both.
                removed = records.loss(current.name).record_count - resume.lost_before
                removed_after = max(0, removed - resume.retained_before)
            kept = records.count(current.name, request_type=kind, after_sequence=resume.after_sequence)
            return kept + removed_after >= resume.new_records
        # The resume route checked the key, so a missing action holds back no round.
        done = str(resume.done)
        progress = train_action_progress(current, self.queue, rounds.run_id, done)
        if progress is not None and not progress.ended:
            return False
        evaluation = None if resume.script is None else round_evaluation(current, rounds, resume.script, done)
        return evaluation is None or evaluation.finished_at is not None

    def close(self, current: Scenario, run: RecipeRun, *, runs: ScenarioRecipeRuns | None = None) -> None:
        """Close the open round of ``run``, which ended: cancel its trial, whose worker then stops it, and decide the
        round as failed with the run's reason. A trial that finished before the cancel keeps its output. When a
        decision began before the run ended, and its choice went live, the round is ``served``: the choice stays
        active. A round that is decided, or none, needs nothing. Marks ``run`` closed in the open-run index once
        decided."""
        rounds = scenario_recipe_rounds(current, run.run_id)
        record = rounds.current()
        if record is None or record.stage == "decided":
            if record is not None:
                self.drop_payload(run, record)
            (runs or scenario_recipe_runs(current)).mark_closed(run.run_id)
            return
        reason = failure_text(run.reason or "", default=f"the run {run.state}")
        item = self.round_item(run, record)
        if item is not None and not item.final:
            item = self.queue.cancel(RECIPE_ROUNDS_QUEUE, item.id, reason)
        result = None if item is None else round_result_of(item)
        if result is not None and result.output is not None:
            rounds.write_output(record, result.output)
        summary = None if result is None else self.live_summary(current, run, record, result, reason)
        if summary is not None:
            rounds.write_summary(summary)
            rounds.advance(record, "decided")
        else:
            rounds.write_summary(RoundSummary(record.round, "failed", record.candidates, reason=reason))
            rounds.advance(record, "decided", error=reason)
        self.drop_payload(run, record)
        (runs or scenario_recipe_runs(current)).mark_closed(run.run_id)

    def live_summary(
        self, current: Scenario, run: RecipeRun, record: RoundRecord, result: RoundTrialResult, reason: str
    ) -> RoundSummary | None:
        """The summary of the open ``record`` of ``run``, which ended for ``reason``, when the choice of its trial's
        ``result`` went live before the run ended. None when no decision began, its attempt failed, or the choice did
        not serve by then: a person can activate it after the run."""
        failed = result.error is not None or any(
            entry.error is not None for entry in record.attempts if entry.attempt == record.attempt
        )
        if failed or record.activation_commit is None:
            return None
        choice, _ = round_choice(record, result)
        if choice is None or not current.was_active(choice, run.target, record.activation_commit, run.ended_commit):
            return None
        check = result.check
        return RoundSummary(
            record.round,
            "served",
            record.candidates,
            choice,
            {} if check is None else check.feedback,
            {} if check is None else check.metrics,
            f"{reason} (the round's choice {choice} went live before)",
        )

    def manifest(self, run: RecipeRun) -> RecipeManifest | str:
        """The manifest of the recipe directory of ``run``, or why it cannot be read."""
        with self.manifests_lock:
            known = self.manifests.get(run.source)
        if known is not None:
            return known
        if self.sources is None:
            return "this deployment keeps no recipe sources"
        with tempfile.TemporaryDirectory(prefix="reef-round-loop-") as directory:
            try:
                unpack_source(self.sources.get(run.source), Path(directory))
                manifest = read_recipe_manifest(Path(directory))
            except (RecipeSourceNotFoundError, RecipeSourceError, RecipeManifestError) as exc:
                return f"recipe source {run.source}: {exc}"
        with self.manifests_lock:
            self.manifests[run.source] = manifest
        return manifest

    def open(
        self,
        current: Scenario,
        run: RecipeRun,
        manifest: RecipeManifest,
        rounds: ScenarioRounds,
        round_number: int,
        attempt: int,
        error: str | None = None,
    ) -> None:
        """Open ``attempt`` of round ``round_number`` from what the scenario serves now, and queue its trial. ``error``
        says why the attempt before it failed."""
        previous = rounds.current()
        if previous is not None:
            # Before the next record: a stop of control in between repeats this step, and nothing finds the item later.
            self.drop_payload(run, previous)
        status = current.artifact_status().get(manifest.target, {})
        record = rounds.open(round_number, attempt, status.get("training_start"), status.get("active"), error=error)
        self.queue_trial(current, run, manifest, rounds, record)

    def queue_trial(
        self, current: Scenario, run: RecipeRun, manifest: RecipeManifest, rounds: ScenarioRounds, record: RoundRecord
    ) -> None:
        """Queue the trial of ``record``; a repeat of the same item ID adds nothing."""
        tests = 0.0 if manifest.tests is None else manifest.tests.timeout_seconds
        lifetime = manifest.src.timeout_seconds + tests + TOKEN_GRACE_SECONDS
        work = RoundWork(
            run_id=run.run_id,
            round=record.round,
            attempt=record.attempt,
            source=run.source,
            config=run.config,
            start_artifact=record.start_artifact,
            serving_artifact=record.serving_artifact,
            history=rounds.summaries(),
            carry=rounds.carry(),
            expires_at=int(time.time() + lifetime),
        )
        item_id = round_item_id(run.run_id, record.round, record.attempt)
        kind = RECIPE_ROUNDS_CONTRACT.work_kind(self.round_kind)
        self.queue.append(kind.new_work(RECIPE_ROUNDS_QUEUE, item_id, current.name, self.round_kind, work))

    def retry(
        self,
        current: Scenario,
        run: RecipeRun,
        manifest: RecipeManifest,
        runs: ScenarioRecipeRuns,
        rounds: ScenarioRounds,
        record: RoundRecord,
        error: str,
    ) -> None:
        """Run the failed ``record`` again as its next attempt; after ``MAX_ATTEMPTS`` the run fails. The run ends
        before its round is decided: the next step closes the round (``close``), so a stop of control between the
        writes never opens another round. The round's record keeps ``error`` with the attempt."""
        if record.attempt < MAX_ATTEMPTS:
            # The error can hold the scripts' output, so it stays in the round's item and record, not in the log.
            logger.info(
                "attempt %d of round %d of recipe run %s failed; trying again",
                record.attempt,
                record.round,
                run.run_id,
            )
            self.open(current, run, manifest, rounds, record.round, record.attempt + 1, error)
            return
        rounds.end_attempt(record, error)
        ended = runs.end(
            run,
            "failed",
            f"round {record.round} failed {MAX_ATTEMPTS} times: {error}",
            commit_number=current.commit_number,
        )
        self.close(current, ended, runs=runs)

    def decide(
        self,
        current: Scenario,
        run: RecipeRun,
        manifest: RecipeManifest,
        runs: ScenarioRecipeRuns,
        rounds: ScenarioRounds,
        record: RoundRecord,
        result: RoundTrialResult,
    ) -> None:
        """Decide ``record`` from the trial's ``result``: serve its choice, and keep its summary and carried files. A
        choice that cannot serve fails the attempt (``retry``).

        The scripts made the choice from what served when the attempt opened. So the choice replaces only that
        artifact: when another one is active at the decision, that one stays and the round is ``kept``
        (``RoundKeepsActiveError``). No attempt fails then: the scripts did their work, and the next round starts from
        what is active.

        Another error of the activation leaves the round open, and the next step decides it again; so does a step that
        stops between the writes. The record keeps where the activation began, so the repeated decision knows whether
        the choice went live. If it did, the round is ``served``, and the choice replaces nothing that was activated
        after it."""
        check = result.check
        served, reason = round_choice(record, result)
        if served is not None:
            component = manifest.target if len(current.artifact_status()) > 1 else None
            began = record.activation_commit
            if began is None:
                began = current.commit_number
                record = rounds.begin_activation(record, began)
            # True when an earlier decision of the round activated the choice, or when it is active already.
            went_live = current.was_active(served, manifest.target, began)
            replaces = served if went_live else record.serving_artifact
            try:
                self.activation.activate_round_artifact(current.name, served, component, replaces)
            except RoundChoiceError as exc:
                self.retry(
                    current, run, manifest, runs, rounds, record, f"the round's choice {served} cannot serve: {exc}"
                )
                return
            except RoundKeepsActiveError as exc:
                if went_live:
                    reason = f"{reason} (the round's choice {served} served, and does not serve now: {exc})"
                else:
                    reason = f"{reason} (the round's choice {served} does not serve: {exc})"
                    served = None
        summary = RoundSummary(
            record.round,
            "served" if served is not None else "kept",
            record.candidates,
            served,
            {} if check is None else check.feedback,
            {} if check is None else check.metrics,
            reason,
        )
        rounds.write_summary(summary)
        rounds.write_carry(result.carry)
        rounds.advance(record, "decided")
        # The next step opens the next round. It starts now, not after the interval.
        self.wake()


def round_choice(record: RoundRecord, result: RoundTrialResult) -> tuple[str | None, str]:
    """The candidate of ``record`` that its trial's ``result`` chooses to serve, or None, and why."""
    check = result.check
    if check is None:
        # A recipe without tests serves what its last proposal made.
        if not record.candidates:
            return None, "the round has no tests"
        return record.candidates[-1], "the round has no tests: it chooses its last candidate"
    if check.activate is None or check.activate in record.candidates:
        return check.activate, check.reason
    return None, f"{check.reason} (the tests chose {check.activate}, which src did not propose)"


__all__ = ["MAX_ATTEMPTS", "RoundActivation", "RoundChoiceError", "RoundKeepsActiveError", "RoundLoop"]
