"""An artifact that a recipe round trained serves only when the round is decided for it (RFC #2370): the scenario's
activation rule activates it neither at its commit nor after an evaluation of it."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.backend import DefaultStart
from reef.control.evaluations.settlement.results import EvaluationResults
from reef.control.operations import recipe_actions, recipe_sets
from reef.control.operations.recipe_rounds import stop_recipe_run
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.models import RecipeRun, RoundRecord
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import round_request_id
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.artifact_changes import ArtifactChanges
from reef.control.scenario.scenario_artifacts import ScenarioArtifactCatalog
from reef.control.trainers.trainer_types import CommittedJob, committed_jobs
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.http.auth import RoundCredential
from reef.core.recipe_rounds.round_values import RoundCheckResult, RoundSummary
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.data.training_job import TrainingJob
from tests.support.polling import became_true
from tests.support.recipe_sources import tar_gz
from tests.support.records import inference
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

SRC_ONLY = b"""\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.sh, timeout_sec: 600}
permissions: {actions: [register_set, train]}
"""
WITH_TESTS = SRC_ONLY + b"tests: {entry: tests/test.sh, timeout_sec: 300}\n"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]}


class HeldComponent(UploadComponent):
    """An upload component whose jobs each save one checkpoint once ``released`` is set."""

    def __init__(self, tmp_path: Path) -> None:
        super().__init__([], DefaultStart())
        self.checkpoint_root = tmp_path / "checkpoints"
        self.released = threading.Event()
        self.released.set()

    def train(self, job: TrainingJob):
        super().train(job)
        assert self.released.wait(30)
        return StubTrainingComponent.train(self, job)


class RoundRun:
    """The scenario ``s`` of a dispatcher with a stub trainer, and a started run of a recipe that the round loop
    ``loop`` runs; round 0 is open. ``root`` is the artifact that the scenario started with."""

    def __init__(
        self,
        tmp_path: Path,
        manifest: bytes,
        activation: dict[str, object] | None = None,
        *,
        keeps_history: bool = True,
    ) -> None:
        self.component = HeldComponent(tmp_path)
        runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
        self.dispatcher = dispatcher_for(
            tmp_path,
            live=live_objects(self.component, runtime),
            keeps_history=keeps_history,
        )
        self.dispatcher.lifecycle.round_loop.stop()
        self.current = self.dispatcher.lifecycle.create_scenario("s", activation=activation)[0]
        self.root = self.active()
        files = {
            "recipe.yml": manifest,
            "environment/Dockerfile": b"FROM python:3.12-slim\n",
            "src/run.sh": b"#!/bin/bash\n",
        }
        if manifest is WITH_TESTS:
            files["tests/test.sh"] = b"#!/bin/bash\n"
        data = tar_gz(files)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        self.loop = RoundLoop(
            self.dispatcher.lifecycle.registry,
            self.dispatcher.coordination.work_queue,
            sources,
            self.dispatcher.serving,
        )
        with self.dispatcher.lifecycle.registry.lock_for("s"):
            self.run: RecipeRun = scenario_recipe_runs(self.current).start(
                source_digest(data), "weights", {}, actions=("register_set", "train"), objectives=("sft",)
            )
        self.step()

    def close(self) -> None:
        self.component.released.set()
        self.dispatcher.close()

    def step(self) -> None:
        self.loop.step_scenario("s")

    def active(self) -> str | None:
        return self.current.artifact_status()["weights"]["active"]

    def credential(self) -> RoundCredential:
        return RoundCredential("s", self.run.run_id, 0, 1, "src", int(time.time()) + 600)

    def register(self, key: str) -> str:
        """The trajectory set of one new call of the served model."""
        self.dispatcher.records.accept_record(
            inference(f"i-{key}", scenario="s", messages=[{"role": "user", "content": key}], response=REPLY)
        )
        body = {"key": key, "records": [f"i-{key}"]}
        return str(recipe_sets.register_set(self.dispatcher, self.credential(), body)["set"])

    def file_training(self, key: str) -> None:
        body = {"key": key, "sets": [{"name": self.register(key)}], "objective": "sft"}
        recipe_actions.train(self.dispatcher, self.credential(), body)

    def ended_job(self, request_id: str) -> str:
        """The artifact of the job of the training request ``request_id``, once control committed the job's end."""
        found: list[CommittedJob] = []

        def ended() -> bool:
            jobs = committed_jobs(self.current.store.history()).values()
            found[:] = [job for job in jobs if job.request_id == request_id and job.outcome is not None]
            return bool(found)

        assert became_true(ended, timeout_seconds=30)
        assert found[0].outcome == "finished" and found[0].artifact_id is not None, found[0]
        return found[0].artifact_id

    def trained(self, key: str) -> str:
        """The artifact that the ``train`` action ``key`` of round 0 made."""
        self.file_training(key)
        return self.ended_job(round_request_id(self.run.run_id, key))

    def propose(self, artifact_id: str) -> None:
        with self.dispatcher.lifecycle.registry.lock_for("s"):
            rounds = scenario_recipe_rounds(self.current, self.run.run_id)
            rounds.propose(rounds.current(), artifact_id)

    def finish_trial(self, result: RoundTrialResult) -> None:
        """End the trial of the current round with ``result``, and take the next step of the loop."""
        queue = self.dispatcher.coordination.work_queue
        item = queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert item is not None
        queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
        self.step()

    def end_trial(self, check: RoundCheckResult | None) -> None:
        """End the trial of the current round with the result ``check`` of the tests, and decide the round."""
        self.finish_trial(RoundTrialResult(None, check))

    def record(self) -> RoundRecord:
        """The current round."""
        with self.dispatcher.lifecycle.registry.lock_for("s"):
            record = scenario_recipe_rounds(self.current, self.run.run_id).current()
        assert record is not None
        return record

    def summary(self) -> RoundSummary:
        """The summary of the last decided round."""
        with self.dispatcher.lifecycle.registry.lock_for("s"):
            return scenario_recipe_rounds(self.current, self.run.run_id).summaries()[-1]


@pytest.mark.integration
@pytest.mark.parametrize("chosen", [True, False])
def test_a_trained_artifact_serves_once_the_tests_choose_it_and_never_when_they_refuse(
    tmp_path: Path, chosen: bool
) -> None:
    run = RoundRun(tmp_path, WITH_TESTS)
    try:
        artifact_id = run.trained("job")
        row = next(row for row in run.current.artifact_catalog.artifacts() if row["artifact_id"] == artifact_id)
        assert (row["operation"], row["active"], row["activated"]) == ("training", False, False)
        # The next job still continues from it.
        assert run.current.artifact_status()["weights"] == {"active": run.root, "training_start": artifact_id}
        run.propose(artifact_id)
        run.step()
        assert run.active() == run.root
        run.end_trial(RoundCheckResult(artifact_id if chosen else None, "the result of the tests"))
        assert run.active() == (artifact_id if chosen else run.root)
    finally:
        run.close()


@pytest.mark.integration
def test_the_last_candidate_of_a_round_without_tests_serves(tmp_path: Path) -> None:
    run = RoundRun(tmp_path, SRC_ONLY)
    try:
        first, last = run.trained("first"), run.trained("last")
        run.propose(first)
        run.propose(last)
        assert run.active() == run.root
        run.end_trial(None)
        assert run.active() == last
    finally:
        run.close()


#: A place where control stops in ``decide``: the method that never returns, and whether it did its work before.
STOPS = {
    "before-the-activation": (ArtifactChanges, "activate", False),
    "after-the-activation": (ArtifactChanges, "activate", True),
    "after-the-summary": (ScenarioRounds, "write_summary", True),
    "after-the-carry": (ScenarioRounds, "write_carry", True),
}


def stop_control(monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    """Make the next call of the method of ``STOPS[stop]`` end with an error, as if control stopped there."""
    owner, name, works = STOPS[stop]
    method = getattr(owner, name)

    def stopped(*arguments: object) -> None:
        monkeypatch.setattr(owner, name, method)
        if works:
            method(*arguments)
        raise ReefError("control stopped")

    monkeypatch.setattr(owner, name, stopped)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stop", "person"),
    [
        ("before-the-activation", "nothing"),
        ("before-the-activation", "goes-back"),
        ("before-the-activation", "activates-another"),
        ("after-the-activation", "goes-back"),
        ("after-the-activation", "activates-another"),
        # The later stops only repeat writes of the same decision.
        ("after-the-summary", "goes-back"),
        ("after-the-carry", "nothing"),
    ],
)
def test_a_decision_that_runs_again_undoes_no_activation_and_says_whether_its_choice_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, person: str
) -> None:
    run = RoundRun(tmp_path, WITH_TESTS)
    try:
        other, choice = run.trained("other"), run.trained("choice")
        run.propose(choice)
        stop_control(monkeypatch, stop)
        with pytest.raises(ReefError, match="control stopped"):
            run.end_trial(RoundCheckResult(choice, "better"))
        went_live = stop != "before-the-activation"
        assert run.active() == (choice if went_live else run.root)
        if person == "activates-another":
            run.dispatcher.serving.activate("s", other)
        elif person == "goes-back":
            # Before the choice was active, the person tries another artifact first.
            run.dispatcher.serving.activate("s", run.root if went_live else other)
            run.dispatcher.serving.activate("s", run.root)
        run.step()
        # An activation that a person made after the choice went live stays.
        undone = went_live and person == "goes-back"
        active = other if person == "activates-another" else run.root if undone else choice
        assert run.active() == active
        summary = run.summary()
        served = went_live or active == choice
        assert (summary.outcome, summary.served_artifact) == (("served", choice) if served else ("kept", None))
        assert (f"another artifact, {active}, was activated" in summary.reason) == (active != choice)
        run.step()
        assert (run.record().round, run.record().serving_artifact) == (1, active)
    finally:
        run.close()


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["stop", "deadline"])
@pytest.mark.parametrize("stop", ["before-the-activation", "after-the-activation"])
def test_a_run_that_ends_during_a_decision_says_whether_its_choice_went_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, ending: str
) -> None:
    run = RoundRun(tmp_path, WITH_TESTS)
    try:
        choice = run.trained("choice")
        run.propose(choice)
        stop_control(monkeypatch, stop)
        with pytest.raises(ReefError, match="control stopped"):
            run.end_trial(RoundCheckResult(choice, "better"))
        if ending == "stop":
            stop_recipe_run(run.dispatcher.lifecycle.access, "s", run.run.run_id)
        else:
            with run.dispatcher.lifecycle.registry.lock_for("s"):
                scenario_recipe_runs(run.current).write(replace(run.run, deadline=time.time() - 1))
            run.step()
        ended = scenario_recipe_runs(run.current).read(run.run.run_id)
        assert ended.state != "running" and ended.ended_commit == run.current.commit_number
        # An activation after the end of the run is no result of the run.
        run.dispatcher.serving.activate("s", run.root)
        run.dispatcher.serving.activate("s", choice)
        run.step()
        summary, record = run.summary(), run.record()
        assert record.stage == "decided" and run.active() == choice
        if stop == "after-the-activation":
            assert (summary.outcome, summary.served_artifact) == ("served", choice)
            assert summary.reason == f"{ended.reason} (the round's choice {choice} went live before)"
            assert record.attempts[-1].error is None
        else:
            assert (summary.outcome, summary.served_artifact, summary.reason) == ("failed", None, ended.reason)
            assert record.attempts[-1].error == ended.reason
    finally:
        run.close()


@pytest.mark.integration
def test_a_choice_that_a_person_activated_first_stays_served_after_the_person_goes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = RoundRun(tmp_path, SRC_ONLY)
    try:
        choice = run.trained("choice")
        run.propose(choice)
        run.dispatcher.serving.activate("s", choice)
        # The activation of the round finds its choice active, and writes no commit.
        stop_control(monkeypatch, "after-the-activation")
        with pytest.raises(ReefError, match="control stopped"):
            run.end_trial(None)
        run.dispatcher.serving.activate("s", run.root)
        run.step()
        assert run.active() == run.root
        assert (run.summary().outcome, run.summary().served_artifact) == ("served", choice)
    finally:
        run.close()


@pytest.mark.integration
def test_a_scenario_without_a_history_serves_its_first_artifact_again(tmp_path: Path) -> None:
    run = RoundRun(tmp_path, SRC_ONLY, keeps_history=False)
    try:
        body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": run.register("set")}]}
        run.dispatcher.records.accept_request("s", body, request_id="ordinary")
        trained = run.ended_job("ordinary")
        assert run.active() == trained != run.root
        run.end_trial(None)
        run.step()
        assert run.record().serving_artifact == trained
        run.propose(run.root)
        run.end_trial(None)
        # Nothing was activated meanwhile, so the choice replaces the trained artifact.
        assert run.active() == run.root
        assert (run.summary().outcome, run.summary().served_artifact) == ("served", run.root)
    finally:
        run.close()


@pytest.mark.integration
def test_a_trained_choice_does_not_replace_an_artifact_activated_since_its_attempt_opened(tmp_path: Path) -> None:
    run = RoundRun(tmp_path, SRC_ONLY)
    try:
        other, choice = run.trained("other"), run.trained("choice")
        run.dispatcher.serving.activate("s", other)
        # The first attempt fails. The next one opens while the other artifact is active, so its choice replaces it.
        run.finish_trial(RoundTrialResult("src failed"))
        assert (run.record().attempt, run.record().serving_artifact) == (2, other)
        run.propose(choice)
        run.end_trial(None)
        assert run.active() == choice
        run.step()
        run.propose(other)
        run.dispatcher.serving.activate("s", run.root)
        run.end_trial(None)
        assert run.active() == run.root
        assert (run.summary().outcome, run.summary().candidates) == ("kept", (other,))
        assert f"another artifact, {run.root}, was activated" in run.summary().reason
        run.step()
        assert (run.record().round, run.record().attempt, run.record().serving_artifact) == (2, 1, run.root)
    finally:
        run.close()


@pytest.mark.integration
def test_a_job_that_ends_after_its_run_stopped_serves_nothing(tmp_path: Path) -> None:
    run = RoundRun(tmp_path, SRC_ONLY)
    try:
        run.component.released.clear()
        run.file_training("job")
        assert became_true(lambda: len(run.component.submitted) == 1, timeout_seconds=30)
        with run.dispatcher.lifecycle.registry.lock_for("s"):
            scenario_recipe_runs(run.current).end(run.run, "stopped", "a person stopped the run")
        run.component.released.set()
        run.ended_job(round_request_id(run.run.run_id, "job"))
        run.step()
        assert run.active() == run.root
    finally:
        run.close()


@pytest.mark.integration
def test_an_evaluation_activates_no_artifact_of_a_round(tmp_path: Path) -> None:
    rule = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
    run = RoundRun(tmp_path, SRC_ONLY, rule)
    try:
        of_round = run.trained("job")
        body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": run.register("set")}]}
        run.dispatcher.records.accept_request("s", body, request_id="ordinary")
        ordinary = run.ended_job("ordinary")
        results = EvaluationResults(
            run.dispatcher.lifecycle.access, run.dispatcher.evaluation_reads.work, run.dispatcher.serving, 3600
        )
        passed = PolicyEvaluation(
            harness=PolicyHarness("terminus-2"),
            model=PolicyModel("served"),
            scores=RolloutScores.by_task(["task-1"], [RolloutScore(1.0)]),
        )
        activates = {}
        for artifact_id in (of_round, ordinary):
            request = ArtifactEvaluationRequest(artifact_id, "weights", harness={"name": "terminus-2"})
            with run.dispatcher.lifecycle.registry.lock_for("s"):
                run.current.store.evaluations.create(
                    evaluation_id=f"evaluation-{artifact_id}", owner="test", request=request, created_at=time.time()
                )
                activates[artifact_id] = results.end(run.current, f"evaluation-{artifact_id}", request, passed)
        assert activates == {of_round: False, ordinary: True}
    finally:
        run.close()


@pytest.mark.property
def test_the_first_commit_that_bound_an_artifact_made_it() -> None:
    def checkpoint(number: int, *, isolated: bool = False, **artifact_ids: str) -> SimpleNamespace:
        return SimpleNamespace(
            commit_number=number, artifact_ids=artifact_ids, isolated=isolated, training_job_id=None
        )

    from itertools import product

    creation = {"weights": "w0", "harness": "h0"}
    for changed in product(creation, repeat=4):
        history = []
        expected = {"w0": None, "h0": None, "unknown": None}
        active = dict(creation)
        for number, component in enumerate(changed, 1):
            artifact = f"{component[0]}{number}"
            active[component] = artifact
            expected[artifact] = number
            history.append(checkpoint(number, isolated=number % 2 == 1, **active))
        catalog = ScenarioArtifactCatalog(
            store=SimpleNamespace(history=lambda rows=tuple(history): rows),
            components=None,
            artifacts=SimpleNamespace(commits=SimpleNamespace(commit_number=len(history))),
            snapshot_queries=SimpleNamespace(creation_components=lambda number: creation),
        )
        for artifact, number in expected.items():
            record = catalog.making_record(artifact)
            assert (record and record.commit_number) == number
            assert catalog.isolated_artifact(artifact) == (number in (1, 3))


# Fixes: f28261168, 69fb31699
@pytest.mark.integration
@settings(max_examples=6, deadline=None)
@given(st.sampled_from(("before_proposal", "after_proposal", "unchanged")), st.booleans())
def test_a_training_choice_is_decided_against_the_active_artifact_at_decision_time(when, accepted):
    with TemporaryDirectory() as directory:
        run = RoundRun(Path(directory), WITH_TESTS)
        try:
            candidate = run.trained("candidate")
            other = run.trained("other")
            assert run.active() == run.root
            if when == "before_proposal":
                run.dispatcher.serving.activate("s", other)
            run.propose(candidate)
            if when == "after_proposal":
                run.dispatcher.serving.activate("s", other)
            assert run.active() == (run.root if when == "unchanged" else other)
            run.end_trial(RoundCheckResult(candidate if accepted else None, "tests ended"))
            expected = other if when != "unchanged" else candidate if accepted else run.root
            assert run.active() == expected
        finally:
            run.close()
