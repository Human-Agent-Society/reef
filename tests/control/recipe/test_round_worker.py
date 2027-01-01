"""The evaluation service's round worker writes a round's Harbor task from the recipe source, mints the round's
tokens, runs the trial and answers what the scripts left (RFC #2370). Harbor itself is replaced here."""

from __future__ import annotations

import asyncio
import json
import threading
import tomllib
from contextlib import closing
from dataclasses import replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.recipe.rounds import worker as round_worker
from reef.control.recipe.rounds.loop import TOKEN_GRACE_SECONDS
from reef.control.recipe.rounds.worker import RoundTrialWorker, pack_carry, unpack_carry
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.round_task import RoundNetwork, copy_path
from reef.core.recipe_rounds.round_values import RoundCheckResult, RoundSummary
from reef.core.work.inference import WITHDRAWAL, ServePayload
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.recipe_rounds import (
    RECIPE_ROUND_KIND,
    RECIPE_ROUNDS_QUEUE,
    RoundOutput,
    RoundTrialResult,
    RoundWork,
    ScriptOutput,
)
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox import round_machine
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from reef.execution.sandbox.round_machine import HostTrials, MachineTrials, RoundTrials
from reef.execution.sandbox.round_output import SRC_OUTPUT_FILE, TESTS_OUTPUT_FILE, TOKEN_MARK
from reef.execution.sandbox.round_trial import RoundTrial, RoundTrialError
from reef.storage.coordination.work_queue import WorkLeaseLostError
from tests.support.coordination import memory_coordination
from tests.support.queue_transport import queue_server, remote
from tests.support.recipe_sources import tar_gz
from tests.support.round_machines import Machine, MachineExecutor
from tests.support.serving import serve_payload

TOKEN = "service-token"
MANIFEST = b"""\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.sh, timeout_sec: 600, secrets: [HF_TOKEN]}
tests: {entry: tests/test.sh, timeout_sec: 300}
carry: [/work/notes]
"""


def source(tmp_path: Path, manifest: bytes = MANIFEST) -> tuple[DirectorySources, str]:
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


def worker(
    tmp_path: Path,
    sources: DirectorySources | None,
    *,
    url: str | None = "https://reef.test",
    served_url: str | None = None,
    serves: ServePayload | None = None,
    trials: RoundTrials | None = None,
) -> RoundTrialWorker:
    """A round worker; ``serves`` is what control asked inference to serve for the scenario ``s``."""
    coordination = memory_coordination()
    if serves is not None:
        lease = coordination.control_lease.acquire("control")
        assert lease is not None
        coordination.serving_requests.request("s", serves, control_lease_number=lease.number)
    return RoundTrialWorker(
        coordination.work_queue,
        sources=sources,
        tokens=(TOKEN,),
        recipe_api_url=url,
        served_url=served_url,
        serving=coordination.serving_requests,
        trials=trials or HostTrials("harbor", environment="docker", environ={"HF_TOKEN": "secret"}),
        work_directory=tmp_path / "work",
        worker_id="w",
    )


def work_of(digest: str, carry: str | None = None) -> RoundWork:
    summary = RoundSummary(0, "kept", (), None, {"hint": "try lower lr"}, {"score": 0.5}, "not better")
    return RoundWork("a" * 32, 1, 2, digest, {"lr": 1e-5}, "M0", "M0", (summary,), carry, 2_000_000_000)


def queued(rounds, work, item_id="attempt"):
    """Exercise the queue contract in both directions, including final result validation."""
    queue = rounds.queue
    queue.append(NewWork(RECIPE_ROUNDS_QUEUE, item_id, "s", rounds.trials.kinds[0], work.to_json()))
    assert rounds.run_once()
    item = queue.read(RECIPE_ROUNDS_QUEUE, item_id)
    assert item.final and not rounds.run_once()
    return RoundTrialResult.from_json(item.result)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 2_000_000_000), st.integers(1, 1200), st.none() | st.integers(1, 600), st.binary(max_size=80))
@example(1, 600, 300, b"")
@example(1_700_000_060, 600, 300, b"from round 0\n")
@example(1, 600, None, b"x")
@example(2_000_000_000, 600, 300, b"from round 0\n")
def test_queued_round_binds_its_context_and_tokens_to_actual_trial_start(expiry, src, tests, data):
    manifest = MANIFEST.replace(b"600", str(src).encode())
    if tests is None:
        manifest = manifest.replace(b"tests: {entry: tests/test.sh, timeout_sec: 300}\n", b"")
    else:
        manifest = manifest.replace(b"300}", str(tests).encode() + b"}")
    now = 1_700_000_000
    notes = PurePosixPath("/work/notes")
    check = RoundCheckResult("M1", "better", reward=0.9, metrics={"score": 0.9}) if tests else None

    def trial(task, manifest, tokens, jobs_path, *, harbor, timeout_seconds, environment, secrets):
        solution = task.directory / "solution"
        carried = solution / "carry/work/notes"
        assert carried.read_bytes() == data
        context = json.loads((solution / "round.json").read_text())
        assert context["history"] == [
            {
                "round": 0,
                "outcome": "kept",
                "candidates": [],
                "served_artifact": None,
                "feedback": {"hint": "try lower lr"},
            }
        ]
        assert context["config"] == {"lr": 1e-5} and context["attempt"] == 2
        if tests:
            prior = json.loads((task.directory / "tests/round.json").read_text())["history"][0]
            assert prior["metrics"] == {"score": 0.5} and prior["reason"] == "not better"
        assert secrets == {"HF_TOKEN": "secret"} and environment == "docker"
        duration = src + (tests or 0)
        assert timeout_seconds == duration + round_worker.TRIAL_OVERHEAD_SECONDS
        for phase in ("src", "tests"):
            claim = RoundCredential("s", "a" * 32, 1, 2, phase, now + duration + TOKEN_GRACE_SECONDS)
            assert getattr(tokens, phase) == round_token_for(TOKEN, claim)
        carried.write_bytes(data + b"from round 1\n")
        return RoundTrial(jobs_path, None, check, {notes: carried})

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        sources, digest = source(root, manifest)
        patch.setattr(round_worker, "time", SimpleNamespace(time=lambda: now))
        patch.setattr(round_machine, "run_round_trial", trial)
        original = root / "notes"
        original.write_bytes(data)
        work = replace(work_of(digest, pack_carry({notes: original})), expires_at=expiry)
        result = queued(worker(root, sources), work)
        assert result.error is None and result.check == check
        left = unpack_carry(result.carry, [notes], root / "next")
        assert left[notes].read_bytes() == data + b"from round 1\n" and original.read_bytes() == data


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["live", "withdrawn", "absent"]), st.none() | st.integers(0, 4), st.booleans())
@example("live", None, False)
@example("live", 1, False)
@example("withdrawn", 0, False)
@example("absent", 0, False)
@example("absent", 0, True)
def test_worker_routes_models_only_to_source_across_direct_and_relayed_trials(state, slashes, relay):
    served_url = None if slashes is None else "https://models.test" + "/" * slashes
    serves = {"live": serve_payload("M0"), "withdrawn": WITHDRAWAL, "absent": None}[state]
    base = "https://reef.test" if slashes is None else "https://models.test"
    gateway = f"{base}/reef/scenarios/s/evaluation" if state == "live" else None
    expected = RoundNetwork("https://reef.test/reef/scenarios/s/rounds/v1", f"{base}/reef/scenarios/s/models", gateway)
    network = (
        RoundNetwork(
            "http://relay.test/rounds", "http://relay.test/models", "http://relay.test/active" if gateway else None
        )
        if relay
        else expected
    )

    class Trials(HostTrials):
        image = "built-before" if relay else None

        def script_network(self, reef):
            return network if relay else super().script_network(reef)

        def run(self, round_task, manifest, tokens, jobs_path, *, reef, secrets, timeout_seconds):
            assert reef == expected
            doc = tomllib.loads((round_task.directory / "task.toml").read_text())
            if relay:
                assert doc["environment"]["docker_image"] == "built-before"
            solution, verifier = doc["solution"]["env"], doc["verifier"]["env"]
            assert solution["REEF_RECIPE_API_URL"] == verifier["REEF_RECIPE_API_URL"] == network.recipe_api_url
            assert solution.get("REEF_MODEL_GATEWAY_URL") == network.model_gateway_url
            assert solution["REEF_MODELS_URL"] == network.models_url
            assert not {"REEF_MODEL_GATEWAY_URL", "REEF_MODELS_URL"} & verifier.keys()
            return RoundTrial(jobs_path, None, RoundCheckResult(None, "none"), {})

    with TemporaryDirectory() as directory:
        root = Path(directory)
        sources, digest = source(root)
        trials = Trials("harbor", environment="docker", environ={"HF_TOKEN": "secret"})
        rounds = worker(root, sources, served_url=served_url, serves=serves, trials=trials)
        assert queued(rounds, work_of(digest)).error is None


@pytest.mark.integration
def test_queue_preserves_each_refusal_until_the_deployment_can_run_a_round(tmp_path, monkeypatch):
    sources, digest = source(tmp_path)
    rounds = worker(tmp_path, None, url=None, trials=HostTrials("harbor", environment="docker", environ={}))
    work = work_of(digest)
    assert "reef.recipe-sources" in queued(rounds, work, "sources").error
    rounds.sources = sources
    assert "reef.recipe-api-url" in queued(rounds, work, "url").error
    rounds.recipe_api_url = "https://reef.test"
    assert "HF_TOKEN" in queued(rounds, work, "secret").error
    rounds.trials = HostTrials("harbor", environment="docker", environ={"HF_TOKEN": "secret"})

    def no_harbor(*args, **kwargs):
        raise RoundTrialError("Harbor did not start: no such file")

    monkeypatch.setattr(round_machine, "run_round_trial", no_harbor)
    assert "Harbor did not start" in queued(rounds, work, "no-harbor").error
    error = "exit 3: Traceback"

    def trial(task, manifest, tokens, jobs_path, **_):
        return RoundTrial(jobs_path, error, None, {})

    monkeypatch.setattr(round_machine, "run_round_trial", trial)
    assert queued(rounds, work, "script") == RoundTrialResult("src failed: exit 3: Traceback")
    error = None
    assert queued(rounds, work, "retry") == RoundTrialResult(None)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.text("0123456789abcdef", min_size=8, max_size=24))
@example("0123456789")
def test_a_retry_keeps_both_streams_redacted_and_clears_previous_errors(suffix):
    def printing_trial(task, manifest, tokens, jobs_path, *, secrets, **_):
        trial = jobs_path / "job" / "trial"
        for name, text in (
            (SRC_OUTPUT_FILE, f"src {tokens.src} {secrets['HF_TOKEN']}\n"),
            (TESTS_OUTPUT_FILE, f"tests {tokens.tests}\n"),
        ):
            (trial / name).parent.mkdir(parents=True)
            (trial / name).write_text(text)
        if attempt == 1:
            raise RoundTrialError(f"harbor run exited 1: {tokens.tests}")
        error = f"src exited 1: {tokens.src} {secrets['HF_TOKEN']}" if attempt == 2 else None
        return RoundTrial(trial, error, None if error else RoundCheckResult(None, "none"), {})

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        sources, digest = source(root)
        patch.setattr(round_machine, "run_round_trial", printing_trial)
        trials = HostTrials("harbor", environment="docker", environ={"HF_TOKEN": "hf_" + suffix})
        rounds = worker(root, sources, trials=trials)
        output = RoundOutput(
            ScriptOutput(f"src {TOKEN_MARK} [secret HF_TOKEN]\n"), ScriptOutput(f"tests {TOKEN_MARK}\n")
        )
        for attempt, error in enumerate(
            (f"harbor run exited 1: {TOKEN_MARK}", f"src failed: src exited 1: {TOKEN_MARK} [secret HF_TOKEN]", None),
            1,
        ):
            result = queued(rounds, replace(work_of(digest), attempt=attempt), str(attempt))
            assert result == RoundTrialResult(error, None if error else RoundCheckResult(None, "none"), output=output)


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["harbor failed", "too long", "copy failed", "stopped"])
def test_a_secret_refusal_leaves_the_sandbox_available_for_an_isolated_trial(
    tmp_path: Path, monkeypatch, ending: str
) -> None:
    sources, digest = source(tmp_path, MANIFEST.replace(b", secrets: [HF_TOKEN]", b""))
    work = work_of(digest)
    now = 1_700_000_000.0
    monkeypatch.setattr(round_worker, "time", SimpleNamespace(time=lambda: now))
    expires_at = int(now + 600 + 300 + TOKEN_GRACE_SECONDS)
    token = round_token_for(TOKEN, RoundCredential("s", work.run_id, work.round, work.attempt, "src", expires_at))
    assert token is not None
    machine = Machine(left={str(SRC_OUTPUT_FILE): f"step 1 {token}\n", str(TESTS_OUTPUT_FILE): "test 1\n"})
    machine.answers["harbor run"] = (
        ProgramTimeoutError("slow") if ending == "too long" else ProcessOutcome(1, "", f"Traceback {token}")
    )
    if ending == "copy failed":
        machine.answers["read"] = ProgramLaunchError("the sandbox is gone")
    trials = MachineTrials(MachineExecutor(machine=machine), tmp_path / "work")
    rounds = worker(tmp_path, sources, trials=trials)
    _, forbidden = source(tmp_path)
    assert (
        queued(rounds, work_of(forbidden), "refused").error
        == "a round in a sandbox of its own gets no secrets, and the recipe names ['HF_TOKEN']"
    )
    assert machine.steps == []
    scope = ProcessScope()
    if ending == "stopped":
        machine.pending = "harbor run"

        def stop_running_trial():
            if machine.waiting.wait(10):
                scope.request_stop()

        threading.Thread(target=stop_running_trial, daemon=True).start()
    binding = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        result = rounds.run_round("s", work) if ending == "stopped" else queued(rounds, work)
    finally:
        CURRENT_PROCESS_SCOPE.reset(binding)
        machine.released.set()

    assert (
        machine.steps[-1] == "close"
        and machine.steps.count("close") == 1
        and result.error is not None
        and token not in result.error
    )
    if ending in ("harbor failed", "too long"):
        assert result.output == RoundOutput(ScriptOutput(f"step 1 {TOKEN_MARK}\n"), ScriptOutput("test 1\n"))
    else:
        # No output came back, and the reason of the failure stays.
        assert result.output is None
    assert ("was stopped" if ending == "stopped" else "Harbor run failed") in result.error
    if ending == "stopped":
        # Lose the claim when the retry reaches Harbor. The watcher closes the machine
        # without publishing a failure for the next owner of the queue item.
        retry = Machine(pending="harbor run")
        rounds.trials = MachineTrials(MachineExecutor(machine=retry), tmp_path / "work")
        monkeypatch.setattr(round_worker, "STOP_CHECK_SECONDS", 0.01)
        item = round_item(rounds, work)
        try:
            with pytest.raises(WorkLeaseLostError, match="lost its lease"):
                rounds.run_item(item, retry.waiting)
        finally:
            retry.released.set()
        assert retry.closed and retry.steps.count("close") == 1
        stored = rounds.queue.read(RECIPE_ROUNDS_QUEUE, item.id)
        assert stored is not None and not stored.final and stored.result is None


def round_item(rounds: RoundTrialWorker, work: RoundWork | None = None) -> WorkItem:
    """A round item that ``rounds`` took from its queue."""
    payload = (work or work_of("0" * 64)).to_json()
    rounds.queue.append(NewWork(RECIPE_ROUNDS_QUEUE, "item", "s", RECIPE_ROUND_KIND, payload))
    item = rounds.queue.take(RECIPE_ROUNDS_QUEUE, "w", [RECIPE_ROUND_KIND])
    assert item is not None
    return item


PRINTED = RoundTrialResult("src failed", output=RoundOutput(ScriptOutput("Traceback\n")))


@pytest.mark.integration
@pytest.mark.parametrize("earlier_release", [False, True])
def test_a_round_finishes_on_a_data_service_of_an_earlier_release(
    tmp_path: Path, monkeypatch, earlier_release
) -> None:
    read = RoundTrialResult.from_json

    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            local.append(NewWork(RECIPE_ROUNDS_QUEUE, "item", "s", RECIPE_ROUND_KIND, work_of("0" * 64).to_json()))
            with closing(remote(server, "evaluation")) as queue:
                rounds = worker(tmp_path, None)
                rounds.queue = queue
                item = await asyncio.to_thread(queue.take, RECIPE_ROUNDS_QUEUE, "w", [RECIPE_ROUND_KIND])
                assert item is not None
                if earlier_release:
                    # An earlier release reads the keys that it knows, and refuses a result that has another.
                    known = ("error", "check", "carry")
                    monkeypatch.setattr(
                        RoundTrialResult, "from_json", lambda value: read({name: value[name] for name in known})
                    )
                await asyncio.to_thread(rounds.finish_item, item, PRINTED.to_json())
            monkeypatch.undo()
            stored = local.read(RECIPE_ROUNDS_QUEUE, "item")
            expected = RoundTrialResult("src failed") if earlier_release else PRINTED
            assert stored is not None and stored.final and stored.result is not None
            assert RoundTrialResult.from_json(stored.result) == expected

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.text(max_size=60), st.booleans())
@example("Traceback\n", True)
@example("Traceback\n", False)
def test_finish_preserves_output_across_a_failed_write_and_a_retry(text, lost):
    error = WorkLeaseLostError("lost") if lost else ValueError("a local error")
    with TemporaryDirectory() as root:
        rounds = worker(Path(root), None)
        item, results = round_item(rounds), []
        payload = RoundTrialResult("src failed", output=RoundOutput(ScriptOutput(text))).to_json()

        def fail(queue_name, item_id, worker_id, result, **_):
            results.append(result)
            raise error

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rounds.queue, "finish", fail)
            with pytest.raises(type(error), match=str(error)):
                rounds.finish_item(item, payload)
        assert results == [payload] and not rounds.queue.read(RECIPE_ROUNDS_QUEUE, item.id).final
        rounds.finish_item(item, payload)
        assert rounds.queue.read(RECIPE_ROUNDS_QUEUE, item.id).result == payload


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.booleans(), st.sampled_from(["alias", "z-alias"]), st.binary(max_size=80))
@example(True, "z-alias", b"previous")
@example(False, "alias", b"")
def test_two_carry_generations_preserve_aliases_and_drop_outside_links(absolute, name, content):
    with TemporaryDirectory() as root:
        source = Path(root) / "notes"
        (source / "real/sub").mkdir(parents=True)
        (source / "real/value").write_bytes(content)
        (source / "value").write_bytes(b"other:" + content)
        path = PurePosixPath("/work/notes")
        prefix = path if absolute else PurePosixPath()
        (source / name).symlink_to("real/sub")
        (source / "latest").symlink_to(prefix / name / ".." / "value")
        (source / "direct").symlink_to(prefix / "value")
        (source / "dangling").symlink_to("missing")
        (source / "outside").symlink_to("/other/path")
        for generation in range(2):
            unpacked = unpack_carry(pack_carry({path: source}), [path], Path(root) / f"round-{generation}")
            source = Path(root) / f"solution-{generation}"
            copy_path(unpacked[path], source)
            assert (source / "latest").is_symlink() and (source / "latest").read_bytes() == content
            assert (source / "direct").readlink() == Path("value") and (
                source / "value"
            ).read_bytes() == b"other:" + content
            assert (source / "dangling").readlink() == Path("missing")
            assert not (source / "outside").is_symlink()


@pytest.mark.integration
def test_only_the_outside_carry_root_is_omitted_and_reported(tmp_path, caplog):
    link = tmp_path / "latest"
    link.symlink_to("/other/path")
    notes = tmp_path / "notes"
    notes.write_text("kept")
    path = PurePosixPath("/work/latest")
    other = PurePosixPath("/work/notes")
    first = unpack_carry(pack_carry({path: link, other: notes}), [path, other], tmp_path / "unpacked")
    assert set(first) == {other} and first[other].read_text() == "kept"
    assert "work/latest: target outside carry paths" in caplog.text
    link.unlink()
    link.symlink_to(other)
    second = unpack_carry(pack_carry({path: link, other: notes}), [path, other], tmp_path / "retry")
    assert second[path].readlink() == Path("notes") and second[path].read_text() == "kept"
