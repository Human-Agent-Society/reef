"""Control's round loop runs a scenario's recipe run round by round (RFC #2370): it opens each round, queues its
trial, decides it from what the trial left, and tries a failed round again before the run fails."""

from __future__ import annotations

import asyncio
import errno
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from sqlalchemy import event

from reef.control.operations import recipe_actions
from reef.control.operations.recipe_rounds import run_deadline, stop_recipe_run
from reef.control.recipe.rounds import loop as round_loop_module
from reef.control.recipe.rounds import worker as round_worker_module
from reef.control.recipe.rounds.access import RoundClosedError, require_open_round
from reef.control.recipe.rounds.loop import (
    MAX_ATTEMPTS,
    TOKEN_GRACE_SECONDS,
    RoundActivation,
    RoundChoiceError,
    RoundLoop,
)
from reef.control.recipe.rounds.models import (
    KEPT_OUTPUT_ROUNDS,
    MAX_ATTEMPT_ERROR_CHARACTERS,
    RUNS_STORE_NAME,
    RecipeRun,
    RoundAttempt,
    RoundRecord,
    RoundResume,
    RoundStoreError,
)
from reef.control.recipe.rounds.store import (
    ScenarioRecipeRuns,
    ScenarioRounds,
    scenario_recipe_rounds,
    scenario_recipe_runs,
)
from reef.control.recipe.rounds.worker import RoundTrialWorker, pack_carry, unpack_carry
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.scenario import RunReports
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.http.web import service_application
from reef.core.recipe_rounds.round_task import RoundNetwork
from reef.core.recipe_rounds.round_values import RoundCheckResult, RoundSummary
from reef.core.records_types import RecordLoss
from reef.core.work.evaluation import round_result_of, round_work_of
from reef.core.work.recipe_rounds import (
    ISOLATED_RECIPE_ROUND_KIND,
    RECIPE_ROUND_KIND,
    RECIPE_ROUNDS_QUEUE,
    RoundOutput,
    RoundTrialResult,
    ScriptOutput,
    round_item_id,
)
from reef.data import queue_requests
from reef.data.routes import register_internal_routes
from reef.execution.sandbox.round_machine import HostTrials, RoundTrials
from reef.execution.sandbox.round_trial import RoundTrial
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase, SQLiteScenarioStorage
from reef.storage.sql.scenario.state_documents import SQLStateStore
from tests.support.polling import became_true
from tests.support.queue_transport import DEPLOYMENT, TOKENS, TestServer, remote
from tests.support.recipe_sources import tar_gz
from tests.support.records import inference, report
from tests.support.trajectory_uploads import dispatcher_for

SRC_ONLY = b"""\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.sh, timeout_sec: 600}
carry: [/work/notes]
"""
WITH_TESTS = SRC_ONLY + b"tests: {entry: tests/test.sh, timeout_sec: 300}\n"


class RecordedActivation(RoundActivation):
    """Keeps each artifact that the loop served."""

    def __init__(self) -> None:
        self.served: list[tuple[str, str, str | None]] = []

    def activate_round_artifact(
        self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
    ) -> None:
        self.served.append((scenario, artifact_id, component))


def recipe_source(tmp_path: Path, manifest: bytes) -> tuple[DirectorySources, str]:
    """A directory of recipe sources that holds one recipe with ``manifest``, and the source's digest."""
    files = {
        "recipe.yml": manifest,
        "environment/Dockerfile": b"FROM python:3.12-slim\n",
        "src/run.sh": b"#!/bin/bash\n",
    }
    if b"tests:" in manifest:
        files["tests/test.sh"] = b"#!/bin/bash\n"
    data = tar_gz(files)
    sources = DirectorySources(tmp_path / "sources")
    sources.put(source_digest(data), data)
    return sources, source_digest(data)


def open_loop(tmp_path: Path, manifest: bytes, *, isolated: bool = False):
    """A dispatcher with the scenario ``s``, a loop over it, and the started run of the recipe of ``manifest``."""
    dispatcher = dispatcher_for(tmp_path)
    # The dispatcher's own loop keeps no recipe sources: stop it, so only the test's loop steps the run.
    dispatcher.lifecycle.round_loop.stop()
    dispatcher.lifecycle.registry.get_or_create("s")
    sources, digest = recipe_source(tmp_path, manifest)
    activation = RecordedActivation()
    queue = dispatcher.coordination.work_queue
    loop = RoundLoop(dispatcher.lifecycle.registry, queue, sources, activation, isolated=isolated)
    with dispatcher.lifecycle.registry.lock_for("s"):
        run = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).start(digest, "weights", {"lr": 1e-5})
    return dispatcher, loop, activation, run


def finish_trial(dispatcher, result: RoundTrialResult, kind: str = RECIPE_ROUND_KIND):
    """Take the queued round item as the evaluation service would, and finish it with ``result``; return its
    payload."""
    item = dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [kind])
    assert item is not None
    dispatcher.coordination.work_queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
    return round_work_of(item)


def rounds_of(dispatcher, run):
    return scenario_recipe_rounds(dispatcher.lifecycle.registry.require("s"), run.run_id)


@pytest.mark.integration
def test_a_round_with_tests_serves_their_choice_and_the_next_round_reads_its_summary(tmp_path: Path) -> None:
    dispatcher, loop, activation, run = open_loop(tmp_path, WITH_TESTS)
    try:
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        record = rounds.current()
        assert record is not None and (record.round, record.attempt, record.stage) == (0, 1, "src")
        candidate = dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id()
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds.propose(record, candidate)
        # The trial still runs: the loop waits.
        loop.step_scenario("s")
        assert rounds.current().stage == "src" and activation.served == []

        notes = tmp_path / "notes"
        notes.write_text("round 0\n")
        check = RoundCheckResult(candidate, "better on the held-out tasks", None, 0.8, {"score": 0.8}, {"try": "x"})
        first = finish_trial(
            dispatcher, RoundTrialResult(None, check, pack_carry({PurePosixPath("/work/notes"): notes}))
        )
        assert first.round == 0 and first.config == {"lr": 1e-5} and first.history == ()
        assert not loop.woken.is_set()
        loop.step_scenario("s")
        assert activation.served == [("s", candidate, None)]
        assert rounds.current().stage == "decided"
        # The loop's thread opens the next round now, not after its interval.
        assert loop.woken.is_set()

        # The next round opens with the decided round's summary and its carried files.
        loop.step_scenario("s")
        second = finish_trial(dispatcher, RoundTrialResult("src failed: exit 1"))
        assert second.round == 1
        (summary,) = second.history
        assert (summary.outcome, summary.served_artifact, summary.feedback) == ("served", candidate, {"try": "x"})
        assert summary.metrics == {"score": 0.8}
        carried = unpack_carry(second.carry, (PurePosixPath("/work/notes"),), tmp_path / "carried")
        assert carried[PurePosixPath("/work/notes")].read_text() == "round 0\n"
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_round_that_needs_a_sandbox_of_its_own_says_so_in_the_queue(tmp_path: Path) -> None:
    from reef.control.operations.recipe_rounds import stop_recipe_run

    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY, isolated=True)
    queue = dispatcher.coordination.work_queue
    try:
        loop.step_scenario("s")
        # A worker that runs the rounds on its host, such as one of an earlier release, takes the other kind only.
        assert queue.take(RECIPE_ROUNDS_QUEUE, "host", HostTrials.kinds) is None
        work = finish_trial(dispatcher, RoundTrialResult(None), ISOLATED_RECIPE_ROUND_KIND)
        assert (work.run_id, work.round) == (run.run_id, 0)
        loop.step_scenario("s")
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 1
        stop_recipe_run(dispatcher.lifecycle.access, "s", run.run_id)
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().stage == "decided"
        assert queue.read(RECIPE_ROUNDS_QUEUE, round_item_id(run.run_id, 1, 1)).final
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_failed_round_runs_again_and_its_run_fails_after_the_last_attempt(tmp_path: Path) -> None:
    dispatcher, loop, activation, run = open_loop(tmp_path, WITH_TESTS)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            loop.step_scenario("s")
            assert rounds_of(dispatcher, run).current().attempt == attempt
            assert finish_trial(dispatcher, RoundTrialResult(f"src failed: try {attempt}")).attempt == attempt
        loop.step_scenario("s")
        ended = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)
        assert ended.state == "failed" and f"try {MAX_ATTEMPTS}" in ended.reason
        (summary,) = rounds_of(dispatcher, run).summaries()
        assert summary.outcome == "failed" and activation.served == []
        # An ended run takes no more steps.
        loop.step_scenario("s")
        assert dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND]) is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_run_whose_round_is_too_large_for_a_worker_fails_with_the_reason(tmp_path: Path) -> None:
    response_bytes = 8192
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    queue = dispatcher.coordination.work_queue

    def read_run():
        return scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)

    async def poll() -> None:
        app = service_application("public-secret")
        register_internal_routes(app, queue, deployment=DEPLOYMENT, tokens=TOKENS)
        async with TestServer(app) as server:
            client = remote(server, "evaluation")
            try:
                while read_run().state == "running":
                    await asyncio.to_thread(loop.step_scenario, "s")
                    assert await asyncio.to_thread(client.take, RECIPE_ROUNDS_QUEUE, "w", [RECIPE_ROUND_KIND]) is None
            finally:
                client.close()

    try:
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds = rounds_of(dispatcher, run)
            rounds.write_summary(RoundSummary(0, "kept", feedback={"log": "x" * response_bytes}))
            rounds.advance(rounds.open(0, 1, None, None), "decided")
        with patch.object(queue_requests, "MAX_REQUEST_BYTES", response_bytes):
            asyncio.run(asyncio.wait_for(poll(), 30))
        assert read_run().state == "failed"
        assert queue_requests.OVERSIZED_ITEM_ERROR in str(read_run().reason)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_only_the_item_of_the_open_attempt_keeps_the_history_and_the_carried_files(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, WITH_TESTS)
    queue = dispatcher.coordination.work_queue
    notes = tmp_path / "notes"
    notes.write_text("round 0\n")
    decided = RoundTrialResult(
        None, RoundCheckResult(None, "not better"), pack_carry({PurePosixPath("/work/notes"): notes})
    )

    def kept() -> set[str]:
        return {item.id for item in queue.items(RECIPE_ROUNDS_QUEUE, kind=RECIPE_ROUND_KIND) if item.payload}

    def stopped(*_args, **_kwargs):
        raise RuntimeError("control stopped")

    def step_stopped_before(write: str) -> None:
        """Control stops right before the write that says that the attempt is over, and the next step repeats it."""
        with monkeypatch.context() as patch:
            patch.setattr(ScenarioRounds, write, stopped)
            with pytest.raises(RuntimeError, match="control stopped"):
                loop.step_scenario("s")
        assert kept() == set()
        loop.step_scenario("s")

    try:
        loop.step_scenario("s")
        finish_trial(dispatcher, RoundTrialResult("src failed"))
        step_stopped_before("open")
        assert kept() == {round_item_id(run.run_id, 0, 2)}
        finish_trial(dispatcher, decided)
        step_stopped_before("advance")
        assert rounds_of(dispatcher, run).current().stage == "decided" and kept() == set()
        # The result stays, for a control instance that lost its lease and still reads the decided round.
        assert round_result_of(queue.read(RECIPE_ROUNDS_QUEUE, round_item_id(run.run_id, 0, 2))) == decided

        loop.step_scenario("s")
        assert kept() == {round_item_id(run.run_id, 1, 1)}
        received = finish_trial(dispatcher, decided)
        assert [summary.reason for summary in received.history] == ["not better"] and received.carry == decided.carry
        loop.step_scenario("s")
        loop.step_scenario("s")
        assert kept() == {round_item_id(run.run_id, 2, 1)}
        stop_recipe_run(dispatcher.lifecycle.access, "s", run.run_id)
        step_stopped_before("advance")
        assert rounds_of(dispatcher, run).current().stage == "decided" and kept() == set()
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_step_that_waits_for_a_trial_reads_none_of_its_payload(tmp_path: Path, monkeypatch) -> None:
    dispatcher, loop, _, _ = open_loop(tmp_path, SRC_ONLY)
    queue = dispatcher.coordination.work_queue
    read_items, read = queue.read_items, []

    def keep(*args, **kwargs):
        found = read_items(*args, **kwargs)
        read.extend(found)
        return found

    monkeypatch.setattr(queue, "read_items", keep)
    monkeypatch.setattr(queue, "read", lambda *_: pytest.fail("the step read the whole item"))
    try:
        loop.step_scenario("s")
        loop.step_scenario("s")
        assert [(item.state, dict(item.payload)) for item in read] == [("queued", {})]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_round_keeps_the_times_the_error_and_the_output_of_each_attempt(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, WITH_TESTS)
    try:
        began = time.time()
        assert run.started_at is not None and run.started_at <= began and run.ended_at is None
        failed = RoundOutput(ScriptOutput("Traceback\n"), None)
        passed = RoundOutput(ScriptOutput("trained\n"), ScriptOutput("scored\n", True))
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        assert rounds.current().history()["attempts"][0]["ended_at"] is None
        finish_trial(dispatcher, RoundTrialResult("src failed: exit 1", output=failed))
        loop.step_scenario("s")
        first, second = rounds.current().attempts
        assert first.error == "src failed: exit 1" and second.error is None and second.ended_at is None
        assert began <= first.started_at <= first.ended_at <= second.started_at
        finish_trial(dispatcher, RoundTrialResult(None, RoundCheckResult(None, "no better"), output=passed))
        loop.step_scenario("s")

        record = rounds.current()
        assert record.attempts[0] == first and record.attempts[1].error is None
        assert record.attempts[1].ended_at == record.decided_at
        assert record.history()["started_at"] == second.started_at
        assert rounds.output_attempts(0) == [1, 2]
        assert (rounds.output(0, 1), rounds.output(0, 2), rounds.output(0, 3)) == (failed, passed, None)
        # The scripts of a round learn none of it.
        assert not {"attempts", "started_at", "decided_at", "output"} & set(record.answer())
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize("kept", [True, False], ids=["deadline-of-the-run", "run-of-a-release-without-deadlines"])
def test_a_run_ends_at_its_deadline_and_its_open_round_closes(tmp_path: Path, monkeypatch, kept: bool) -> None:
    manifest = SRC_ONLY if kept else SRC_ONLY + b"budget: {deadline: 2100-01-01T00:00:00Z}\n"
    dispatcher, loop, _, run = open_loop(tmp_path, manifest)
    limit = time.time() + 3600 if kept else datetime(2100, 1, 1, tzinfo=UTC).timestamp()
    try:
        runs = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s"))
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs.write(replace(run, deadline=limit if kept else None))
        loop.step_scenario("s")
        assert runs.read(run.run_id).state == "running" and rounds_of(dispatcher, run).current().stage == "src"
        # A run without a kept deadline gets that of its manifest, which the check of a round token reads.
        assert runs.read(run.run_id).deadline == limit
        monkeypatch.setattr("reef.control.recipe.rounds.loop.time.time", lambda: limit + 1)
        loop.step_scenario("s")
        ended = runs.read(run.run_id)
        assert (ended.state, ended.reason) == ("finished", "the run's deadline passed")
        loop.step_scenario("s")
        record = rounds_of(dispatcher, run).current()
        assert record.stage == "decided" and record.attempts[-1].error == "the run's deadline passed"
    finally:
        dispatcher.close()


@pytest.mark.property
def test_the_earlier_deadline_of_the_start_and_the_manifest_ends_a_run() -> None:
    from itertools import product

    now = int(time.time())
    deadlines = (None, now + 60, now + 600, now + 86400)
    for start, manifest in product(deadlines, repeat=2):
        value = run_deadline(start, datetime.fromtimestamp(manifest, UTC) if manifest else None)
        assert value == min((d for d in (start, manifest) if d is not None), default=None)
    for value in (time.time() - 1, float("nan"), float("inf"), False, "soon"):
        with pytest.raises(ValueError, match="still to come"):
            run_deadline(value, None)


@pytest.mark.integration
def test_the_attempt_that_ends_a_run_keeps_its_own_error(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            loop.step_scenario("s")
            finish_trial(dispatcher, RoundTrialResult(f"src failed: try {attempt}" + "x" * 5000))
        loop.step_scenario("s")
        record = rounds_of(dispatcher, run).current()
        assert record.stage == "decided" and len(record.attempts) == MAX_ATTEMPTS
        for entry in record.attempts:
            assert entry.error.startswith(f"src failed: try {entry.attempt}x")
            assert len(entry.error) == MAX_ATTEMPT_ERROR_CHARACTERS and entry.ended_at is not None
        ended = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)
        assert ended.started_at == run.started_at and ended.ended_at >= record.attempts[-1].started_at
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_run_keeps_the_output_of_its_newest_rounds_and_the_first_output_of_an_attempt(tmp_path: Path) -> None:
    dispatcher, _, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        rounds = rounds_of(dispatcher, run)
        with dispatcher.lifecycle.registry.lock_for("s"):
            for number in range(KEPT_OUTPUT_ROUNDS + 2):
                record = rounds.open(number, 1, None, None)
                rounds.write_output(record, RoundOutput(ScriptOutput(f"round {number}")))
                rounds.write_output(record, RoundOutput(ScriptOutput("a repeat of the step")))
                rounds.advance(record, "decided")
            assert [rounds.output_attempts(number) for number in (0, 1, 2)] == [[], [], [1]]
            assert rounds.output(2, 1) == RoundOutput(ScriptOutput("round 2"))
            assert len(rounds.store.state_document_keys(prefix=f"{rounds.prefix}output/")) == KEPT_OUTPUT_ROUNDS
            # A round that prints nothing also makes an old output go.
            rounds.open(KEPT_OUTPUT_ROUNDS + 2, 1, None, None)
            assert [rounds.output_attempts(number) for number in (2, 3)] == [[], [1]]
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_round_of_a_release_that_kept_no_attempts_loads_and_goes_on(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        (key,) = rounds.store.state_document_keys(prefix=f"{rounds.prefix}round/")
        old = json.loads(rounds.store.state_document(key))
        del old["attempts"], old["decided_at"]
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds.store.write_state_document(key=key, document=json.dumps(old))
        assert rounds.current().history() == {"started_at": None, "decided_at": None, "attempts": None}
        finish_trial(dispatcher, RoundTrialResult("src failed"))
        loop.step_scenario("s")
        first, second = rounds.current().attempts
        assert first.started_at is None and first.error == "src failed" and second.started_at is not None
    finally:
        dispatcher.close()


@pytest.mark.property
@given(
    st.sets(st.sampled_from(("name", "version", "started_at", "ended_at", "ended_commit", "deadline", "labels"))),
    st.integers(2, 10),
)
@example(set(), 2)
@example({"name"}, 3)
@example({"name", "version", "started_at", "ended_at", "ended_commit", "deadline", "labels"}, 2)
def test_stored_rounds_survive_partial_upgrades_but_reject_invalid_attempt_histories(omitted, count):
    run = RecipeRun(
        "a" * 32,
        "0" * 64,
        "weights",
        {},
        name="demo",
        version="1",
        started_at=1.5,
        deadline=9.5,
        labels={"started_by": "u"},
    )
    old = {k: v for k, v in run.document().items() if k not in omitted}
    expected = replace(run, **{key: {} if key == "labels" else None for key in omitted})
    assert RecipeRun.from_document(json.loads(json.dumps(old))) == expected
    assert RecipeRun.from_document(expected.document()) == expected
    attempts = tuple(RoundAttempt(i) if i == 1 else RoundAttempt(i, i - 1.0, float(i)) for i in range(1, count + 1))
    record = RoundRecord(0, count, "decided", None, None, attempts=attempts)
    assert RoundRecord.from_document(json.loads(json.dumps(record.document()))) == record
    with pytest.raises(RoundStoreError, match="ended_at"):
        replace(expected, ended_at=2.0)
    with pytest.raises(RoundStoreError, match="finite Unix time"):
        replace(attempts[0], started_at=float("nan"))
    for i in range(count):
        with pytest.raises(RoundStoreError, match="1 to its attempt"):
            replace(record, attempts=attempts[:i] + attempts[i + 1 :])
    with pytest.raises(RoundStoreError, match="decided_at"):
        replace(record, stage="src", decided_at=1.0)


@pytest.mark.integration
def test_a_recipe_without_tests_serves_its_last_candidate(tmp_path: Path) -> None:
    dispatcher, loop, activation, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        record = rounds.current()
        candidate = dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id()
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds.propose(record, candidate)
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        assert activation.served == [("s", candidate, None)]
        (summary,) = rounds.summaries()
        assert summary.outcome == "served" and "no tests" in summary.reason
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_tests_serve_only_a_candidate_that_src_proposed(tmp_path: Path) -> None:
    dispatcher, loop, activation, run = open_loop(tmp_path, WITH_TESTS)
    try:
        loop.step_scenario("s")
        finish_trial(dispatcher, RoundTrialResult(None, RoundCheckResult("not-proposed", "looks good")))
        loop.step_scenario("s")
        (summary,) = rounds_of(dispatcher, run).summaries()
        assert activation.served == [] and summary.outcome == "kept"
        assert "src did not propose" in summary.reason
    finally:
        dispatcher.close()


@pytest.mark.property
def test_carried_files_restore_only_under_the_declared_roots(tmp_path: Path) -> None:
    from itertools import combinations

    roots = [PurePosixPath(f"/work/{name}") for name in ("notes", "notes-old", "other")]
    carried = {}
    for index, root in enumerate(roots):
        path = tmp_path / str(index)
        path.write_bytes(bytes(range(127 + index)))
        carried[root / "nested/data"] = path
    for size in range(len(roots) + 1):
        for allowed in combinations(roots, size):
            files = {path: copy for path, copy in carried.items() if path.parents[1] in allowed}
            target = tmp_path / "-".join(["restore", *(root.name for root in allowed)])
            if len(allowed) < len(roots):
                with pytest.raises(ValueError, match="outside the recipe's carry paths"):
                    unpack_carry(pack_carry(carried), allowed, target)
                assert not target.exists()
            restored = unpack_carry(pack_carry(files), allowed, target)
            assert set(restored) == set(allowed)
            for root in allowed:
                assert (restored[root] / "nested/data").read_bytes() == files[root / "nested/data"].read_bytes()
    assert pack_carry({}) is None and unpack_carry(None, (), tmp_path) == {}


@pytest.mark.integration
def test_a_run_that_ended_has_its_open_round_closed_and_its_trial_cancelled(tmp_path: Path) -> None:
    from reef.control.operations.recipe_rounds import stop_recipe_run

    dispatcher, loop, _, run = open_loop(tmp_path, WITH_TESTS)
    try:
        loop.step_scenario("s")
        # A stop writes the run alone; the next step cancels the trial and decides the round, also when control
        # stopped right after the stop.
        stop_recipe_run(dispatcher.lifecycle.access, "s", run.run_id)
        loop.step_scenario("s")
        item = dispatcher.coordination.work_queue.read(RECIPE_ROUNDS_QUEUE, f"{run.run_id}:0:1")
        assert item is not None and item.final and item.error is not None
        (summary,) = rounds_of(dispatcher, run).summaries()
        assert summary.outcome == "failed" and summary.reason == "a person stopped the run"
        record = rounds_of(dispatcher, run).current()
        assert record.stage == "decided" and record.attempts[0].error == "a person stopped the run"
        loop.step_scenario("s")
        assert dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND]) is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_trial_that_finished_before_the_run_stopped_keeps_its_output(tmp_path: Path) -> None:
    from reef.control.operations.recipe_rounds import read_round_output, stop_recipe_run

    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        finish_trial(dispatcher, RoundTrialResult(None, output=RoundOutput(ScriptOutput("trained"))))
        access = dispatcher.lifecycle.access
        stop_recipe_run(access, "s", run.run_id)
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().stage == "decided"
        assert read_round_output(access, "s", run.run_id, 0)["src"]["text"] == "trained"
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_run_that_failed_before_its_round_closed_opens_no_other_round(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, WITH_TESTS)
    try:
        loop.step_scenario("s")
        finish_trial(dispatcher, RoundTrialResult("src failed"))
        # Control stopped after the run's end and before its round was decided.
        with dispatcher.lifecycle.registry.lock_for("s"):
            scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).end(
                run, "failed", "round 0 failed 3 times"
            )
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        assert (rounds.current().round, rounds.current().stage) == (0, "decided")
        assert dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND]) is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_choice_that_cannot_serve_fails_the_attempt(tmp_path: Path) -> None:
    class RefusedActivation(RecordedActivation):
        def activate_round_artifact(
            self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
        ) -> None:
            raise RoundChoiceError(f"{artifact_id} is no weights artifact")

    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    loop.activation = RefusedActivation()
    try:
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        candidate = dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id()
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds.propose(rounds.current(), candidate)
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        # The round runs again as its next attempt, under the bounded retry.
        assert (rounds.current().round, rounds.current().attempt) == (0, 2)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_an_activation_that_fails_after_its_choice_leaves_the_round_to_the_next_step(tmp_path: Path) -> None:
    class LostLease(RecordedActivation):
        def activate_round_artifact(
            self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
        ) -> None:
            self.served.append((scenario, artifact_id, component))
            if len(self.served) == 1:
                # The choice is active; publishing it failed, such as when another instance took the lease.
                raise ReefError("control lease 3 is not the current one")

    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    loop.activation = LostLease()
    try:
        loop.step_scenario("s")
        rounds = rounds_of(dispatcher, run)
        candidate = dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id()
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds.propose(rounds.current(), candidate)
        finish_trial(dispatcher, RoundTrialResult(None))
        with pytest.raises(ReefError, match="control lease"):
            loop.step_scenario("s")
        # No attempt failed: the round stays open, and the next step serves the choice again and decides it.
        assert (rounds.current().attempt, rounds.current().stage) == (1, "src")
        loop.step_scenario("s")
        (summary,) = rounds.summaries()
        assert summary.outcome == "served" and summary.served_artifact == candidate
        assert rounds.current().stage == "decided"
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_dispatcher_refuses_a_choice_that_the_scenario_does_not_list(tmp_path: Path) -> None:
    dispatcher, _, _, _ = open_loop(tmp_path, SRC_ONLY)
    try:
        before = dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id()
        with pytest.raises(RoundChoiceError):
            dispatcher.serving.activate_round_artifact("s", "artifact:" + "0" * 32, None, before)
        assert dispatcher.lifecycle.registry.get_or_create("s").serving_artifact_id() == before
        dispatcher.serving.activate_round_artifact("s", before, None, before)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_loop_that_began_to_stop_never_starts_again(tmp_path: Path) -> None:
    dispatcher, loop, _, _ = open_loop(tmp_path, SRC_ONLY)
    try:
        # Control lost its lease: another instance runs the rounds now.
        loop.begin_stop()
        loop.start()
        assert loop.thread is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_run_whose_recipe_source_is_gone_fails(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.sources = DirectorySources(tmp_path / "empty")
        loop.step_scenario("s")
        ended = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)
        assert ended.state == "failed" and "no recipe source" in ended.reason
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_step_after_a_stop_changes_nothing(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.begin_stop()
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current() is None
    finally:
        dispatcher.close()


def src_credential(run) -> RoundCredential:
    return RoundCredential("s", run.run_id, 0, 1, "src", int(time.time()) + 600)


@pytest.mark.integration
def test_a_round_that_finished_the_run_ends_it_once_decided(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        recipe_actions.finish(dispatcher, src_credential(run), {"reason": "no gain in 3 rounds"})
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().stage == "decided"
        loop.step_scenario("s")
        ended = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)
        assert (ended.state, ended.reason) == ("finished", "no gain in 3 rounds")
        assert dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND]) is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_next_round_waits_for_new_records(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        dispatcher.records.accept_record(inference("before", scenario="s", messages=[]))
        loop.step_scenario("s")
        round_record = recipe_actions.resume_when(dispatcher, src_credential(run), {"new_records": 2})
        assert round_record["resume"]["new_records"] == 2
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        # The record from before the call counts for nothing.
        for name in ("after-1", None, "after-2"):
            loop.step_scenario("s")
            assert rounds_of(dispatcher, run).current().round == 0
            if name is not None:
                dispatcher.records.accept_record(inference(name, scenario="s", messages=[]))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 1
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_next_round_waits_for_its_time_or_the_training_it_names(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        recipe_actions.resume_when(dispatcher, src_credential(run), {"at": time.time() + 3600})
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 0
        # A training of which Reef keeps nothing ended: the round that waits on it opens.
        with dispatcher.lifecycle.registry.lock_for("s"):
            rounds = rounds_of(dispatcher, run)
            rounds.resume_when(rounds.current(), RoundResume(done="t"))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 1
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_records_that_retention_removed_after_the_call_count_as_new(tmp_path: Path, monkeypatch) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        dispatcher.records.accept_record(inference("before", scenario="s", messages=[]))
        loop.step_scenario("s")
        recipe_actions.resume_when(dispatcher, src_credential(run), {"new_records": 3})
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        dispatcher.records.accept_record(inference("after", scenario="s", messages=[]))
        records = dispatcher.lifecycle.registry.require("s").records
        # Retention removed two records: the one from before the call, and one that came after it.
        monkeypatch.setattr(records, "loss", lambda scenario: RecordLoss(record_count=2))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 0
        monkeypatch.setattr(records, "loss", lambda scenario: RecordLoss(record_count=3))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 1
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_the_next_round_waits_for_reports_after_the_cursor_of_the_script(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        dispatcher.records.accept_record(inference("i0", scenario="s", messages=[]))
        cursor = dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
        # A report came after the cursor and before the round asks: it counts.
        dispatcher.records.accept_record(report("r1", "i0", scenario="s"))
        loop.step_scenario("s")
        body = {"new_records": 2, "after_sequence": cursor, "request_type": "report"}
        condition = recipe_actions.resume_when(dispatcher, src_credential(run), body)["resume"]
        assert condition == {"new_records": 2, "after_sequence": cursor, "request_type": "report"}
        finish_trial(dispatcher, RoundTrialResult(None))
        loop.step_scenario("s")
        # Another call is no report: it does not count.
        dispatcher.records.accept_record(inference("i1", scenario="s", messages=[]))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 0
        dispatcher.records.accept_record(report("r2", "i1", scenario="s"))
        loop.step_scenario("s")
        assert rounds_of(dispatcher, run).current().round == 1
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_round_loop_skips_idle_scenarios_and_closed_runs_in_steady_state(tmp_path: Path, monkeypatch) -> None:
    from contextlib import contextmanager

    dispatcher, loop, _, first_run = open_loop(tmp_path, SRC_ONLY)
    try:
        runs = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s"))
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs.end(first_run, "stopped", "done")
            for _ in range(19):
                ended = runs.start(first_run.source, "weights", {})
                runs.end(ended, "stopped", "historical")
        for index in range(9):
            dispatcher.lifecycle.registry.get_or_create(f"idle-{index}")

        # First tick backfills the open-run index and closes ended runs.
        loop.run_round()

        locks = 0
        doc_keys = 0
        real_lock_for = dispatcher.lifecycle.registry.lock_for

        @contextmanager
        def counting_lock_for(name: str, *, blocking: bool = True):
            nonlocal locks
            locks += 1
            with real_lock_for(name, blocking=blocking) as acquired:
                yield acquired

        monkeypatch.setattr(dispatcher.lifecycle.registry, "lock_for", counting_lock_for)
        store = dispatcher.lifecycle.registry.require("s").store.states.open("recipe-runs")
        real_keys = store.state_document_keys

        def counting_keys(*, prefix: str = ""):
            nonlocal doc_keys
            doc_keys += 1
            return real_keys(prefix=prefix)

        monkeypatch.setattr(store, "state_document_keys", counting_keys)
        loop.run_round()
        assert locks == 0
        assert doc_keys == 0
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_start_stopped_between_its_writes_leaves_no_run_that_the_open_index_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher, _, _, first_run = open_loop(tmp_path, SRC_ONLY)
    try:
        runs = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s"))
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs.end(first_run, "stopped", "done")
            real_write = runs.store.write_state_document

            def stop_after_one_write(*, key: str, document: str) -> None:
                real_write(key=key, document=document)
                raise OSError("control stopped")

            monkeypatch.setattr(runs.store, "write_state_document", stop_after_one_write)
            with pytest.raises(OSError, match="control stopped"):
                runs.start(first_run.source, "weights", {})
            monkeypatch.undo()
        # Each stored run stays in the open index, so a run that ran is never invisible to the loop and to a start.
        assert {run.run_id for run in runs.runs()} <= {run.run_id for run in runs.open_runs()}
        assert runs.running() is None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_round_reads_stay_scoped_to_one_run_and_one_query_as_the_history_grows(tmp_path: Path) -> None:
    with closing(SQLiteScenarioStorage(tmp_path)) as storage, closing(storage.open("s")) as session:
        runs = ScenarioRecipeRuns(session.states.open(RUNS_STORE_NAME), RunReports(), scenario="s")
        ended = runs.end(runs.start("source", "weights", {}), "stopped", "done")
        run = runs.start("source", "weights", {})
        queries: list[str] = []

        def keep(_conn, _cursor, statement, _params, _context, _many):
            if statement.startswith("SELECT"):
                queries.append(statement)

        assert isinstance(runs.store, SQLStateStore) and isinstance(runs.store.database, SQLiteScenarioDatabase)
        event.listen(runs.store.database._engine, "before_cursor_execute", keep)
        for owner in (ended, run):
            rounds = ScenarioRounds(runs.store, owner.run_id)
            assert rounds.current() is None and rounds.newest(5) == () and rounds.summaries() == ()
            records, summaries = [], []
            for number in range(12):
                records.append(RoundRecord(number, 1, "decided", owner.run_id, None))
                summaries.append(RoundSummary(number, "kept", feedback={"owner": owner.run_id}))
                rounds.write(records[-1])
                rounds.write_summary(summaries[-1])
                rounds.write_state("state", f"key-{number}", number)
                queries.clear()
                assert rounds.current() == records[-1] and rounds.newest(5) == tuple(records[-5:])
                assert rounds.summaries() == tuple(summaries)
                assert runs.runs() == sorted([ended, run], key=lambda item: item.run_id)
                assert len(queries) == 4 and all("document_key >= ?" in q for q in queries)


@pytest.mark.integration
def test_concurrent_readers_follow_phase_retry_deadline_and_run_closure_without_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        closing(SQLiteScenarioStorage(tmp_path)) as control,
        closing(SQLiteScenarioStorage(tmp_path)) as storage,
        closing(control.open("s")) as session,
        ThreadPoolExecutor(16) as pool,
    ):
        store = session.states.open(RUNS_STORE_NAME)
        run = ScenarioRecipeRuns(store, RunReports(), scenario="s").start("source", "weights", {})
        rounds = ScenarioRounds(store, run.run_id)
        record = rounds.open(0, 1, None, None)
        credential = RoundCredential("s", run.run_id, 0, 1, "src", 4102444800)
        monkeypatch.setattr(storage, "open", lambda scenario: pytest.fail("the check opened a session"))

        def check(claim: RoundCredential) -> bool:
            try:
                require_open_round(storage, claim)
            except RoundClosedError:
                return False
            return True

        assert all(pool.map(check, [credential] * 80))
        # The deadline of the run closes the round, also while the round loop has not ended the run.
        kept = ScenarioRecipeRuns(store, RunReports(), scenario="s")
        kept.write(replace(run, deadline=time.time() - 1))
        with pytest.raises(RoundClosedError, match=r"the deadline of recipe run .* passed"):
            require_open_round(storage, credential)
        kept.write(replace(run, deadline=time.time() + 3600))
        assert check(credential)

        rounds.advance(record, "tests")
        verifier = replace(credential, phase="tests")
        retry = replace(credential, attempt=2)
        claims = [credential, verifier, retry] * 40
        assert list(pool.map(check, claims)) == [False, True, False] * 40
        rounds.open(0, 2, None, None, error="retry")
        assert list(pool.map(check, claims)) == [False, False, True] * 40
        kept.end(run, "stopped", "done")
        assert not any(pool.map(check, claims))


@pytest.mark.integration
def test_round_loop_unpacks_manifest_without_holding_scenario_lock(tmp_path: Path) -> None:
    import threading

    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        started = threading.Event()
        release = threading.Event()
        real_get = loop.sources.get

        def slow_get(digest: str) -> bytes:
            started.set()
            assert release.wait(timeout=5)
            return real_get(digest)

        def takes_the_lock() -> bool:
            with dispatcher.lifecycle.registry.lock_for("s", blocking=False) as acquired:
                return acquired

        loop.sources.get = slow_get
        worker = threading.Thread(target=loop.step_scenario, args=("s",))
        worker.start()
        try:
            assert started.wait(timeout=5)
            # A worker can hold the lock for a moment. It never becomes free in this time, which is shorter than the
            # wait of ``slow_get``, if the step holds it.
            assert became_true(takes_the_lock, timeout_seconds=3.0)
        finally:
            release.set()
            worker.join(timeout=5)
        assert rounds_of(dispatcher, run).current() is not None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_runs_stay_alive_when_their_rounds_wait_past_the_queued_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    names = ("a", "b", "c")
    round_seconds = 9000
    manifest = b'schema: reef.recipe/1\nname: demo\nversion: "1"\nsrc: {entry: src/run.sh, timeout_sec: 10800}\n'
    clock = [1_700_000_000.0]
    fake_time = SimpleNamespace(time=lambda: clock[0])
    monkeypatch.setattr(round_loop_module, "time", fake_time)
    monkeypatch.setattr(round_worker_module, "time", fake_time)

    dispatcher = dispatcher_for(tmp_path)
    dispatcher.lifecycle.round_loop.stop()
    try:
        sources, digest = recipe_source(tmp_path, manifest)
        registry, queue = dispatcher.lifecycle.registry, dispatcher.coordination.work_queue
        runs = {}
        for name in names:
            registry.get_or_create(name)
            with registry.lock_for(name):
                runs[name] = scenario_recipe_runs(registry.require(name)).start(digest, "weights", {})
        loop = RoundLoop(registry, queue, sources, RecordedActivation())
        ran: list[tuple[str, int, int]] = []
        observed_past_queued_expiry: list[str] = []

        class ClockTrials(RoundTrials):
            def script_network(self, reef: RoundNetwork) -> RoundNetwork:
                return reef

            def secrets(self, manifest):
                return {}

            def run(self, round_task, manifest, tokens, jobs_path, *, reef, secrets, timeout_seconds):
                control_steps()
                scenario = next(
                    name for name in names if f"/scenarios/{name}/" in (round_task.directory / "task.toml").read_text()
                )
                context = json.loads((round_task.directory / "solution" / "round.json").read_text())
                round_number, attempt = context["round"], context["attempt"]
                item = queue.read(RECIPE_ROUNDS_QUEUE, round_item_id(runs[scenario].run_id, round_number, attempt))
                work = round_work_of(item)
                if clock[0] > work.expires_at:
                    observed_past_queued_expiry.append(scenario)
                expected_expiry = int(clock[0] + manifest.src.timeout_seconds + TOKEN_GRACE_SECONDS)
                assert tokens.src == round_token_for(
                    "t", RoundCredential(scenario, work.run_id, round_number, attempt, "src", expected_expiry)
                )
                assert tokens.tests == round_token_for(
                    "t", RoundCredential(scenario, work.run_id, round_number, attempt, "tests", expected_expiry)
                )
                ran.append((scenario, round_number, attempt))
                clock[0] += round_seconds
                return RoundTrial(jobs_path, None, None, {})

        worker = RoundTrialWorker(
            queue,
            sources=sources,
            tokens=("t",),
            recipe_api_url="http://reef.test",
            served_url=None,
            serving=dispatcher.coordination.serving_requests,
            trials=ClockTrials(),
            work_directory=tmp_path / "work",
            worker_id="w",
        )

        def control_steps() -> None:
            loop.run_round()
            loop.run_round()

        control_steps()
        for _ in range(100):
            if len(ran) >= 9:
                break
            if not worker.run_once():
                control_steps()
            for name in names:
                with registry.lock_for(name):
                    current = scenario_recipe_runs(registry.require(name)).read(runs[name].run_id)
                assert current.state == "running", f"scenario {name} entered state {current.state}: {current.reason}"

        assert len(ran) == 9, f"expected 9 completed rounds, got {len(ran)}"
        assert observed_past_queued_expiry, "the test did not start any round past the queued token expiry"
        assert all(attempt == 1 for _, _, attempt in ran)
        assert {name: sum(1 for scenario, _, _ in ran if scenario == name) for name in names} == {
            "a": 3,
            "b": 3,
            "c": 3,
        }
        for name in names:
            with registry.lock_for(name):
                assert scenario_recipe_runs(registry.require(name)).read(runs[name].run_id).state == "running"
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "raw_error",
    [
        "src failed: RuntimeError: Docker compose command failed. Stderr: None. ",
        "src failed: bad\x00record",
    ],
)
def test_failed_round_with_unsanitized_error_closes_and_lets_next_run_start(tmp_path: Path, raw_error: str) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        for _ in range(MAX_ATTEMPTS):
            loop.step_scenario("s")
            finish_trial(dispatcher, RoundTrialResult(raw_error))
        loop.step_scenario("s")
        scenario = dispatcher.lifecycle.registry.require("s")
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs = scenario_recipe_runs(scenario)
            assert runs.read(run.run_id).state == "failed"
            assert rounds_of(dispatcher, run).current().stage == "decided"
            assert run.run_id not in {item.run_id for item in runs.open_runs()}
            following = runs.start(run.source, "weights", {"lr": 1e-5})
        loop.step_scenario("s")
        queued = dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert following.state == "running" and queued is not None
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "raw_reason",
    [
        "round 0 failed 3 times: Stderr: None. ",
        "",
        "   \t\n",
        "bad\x00record",
        "caf\udce9",
    ],
)
def test_close_unwedges_stored_ended_run_with_bad_reason_without_cancelling_final_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_reason: str
) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        loop.step_scenario("s")
        finish_trial(dispatcher, RoundTrialResult("src failed: Stderr: None. "))
        scenario = dispatcher.lifecycle.registry.require("s")
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs = scenario_recipe_runs(scenario)
            runs.end(run, "failed", raw_reason, commit_number=scenario.commit_number)
        monkeypatch.setattr(
            loop.queue,
            "cancel",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cancel called on final item")),
        )
        loop.step_scenario("s")
        with dispatcher.lifecycle.registry.lock_for("s"):
            runs = scenario_recipe_runs(scenario)
            assert rounds_of(dispatcher, run).current().stage == "decided"
            assert run.run_id not in {item.run_id for item in runs.open_runs()}
            following = runs.start(run.source, "weights", {"lr": 1e-5})
        loop.step_scenario("s")
        queued = dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert following.state == "running" and queued is not None
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_full_disk_while_a_source_unpacks_leaves_the_run_running(tmp_path: Path) -> None:
    dispatcher, loop, _, run = open_loop(tmp_path, SRC_ONLY)
    try:
        full = OSError(errno.ENOSPC, "No space left on device")
        with patch.object(tarfile.TarFile, "makefile", side_effect=full):
            loop.run_round()
        assert rounds_of(dispatcher, run).current() is None
        loop.run_round()
        kept = scenario_recipe_runs(dispatcher.lifecycle.registry.require("s")).read(run.run_id)
        assert kept is not None and kept.state == "running"
        record = rounds_of(dispatcher, run).current()
        assert record is not None and (record.round, record.attempt) == (0, 1)
    finally:
        dispatcher.close()
