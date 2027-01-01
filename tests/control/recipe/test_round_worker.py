"""The evaluation service's round worker writes a round's Harbor task from the recipe source, mints the round's
tokens, runs the trial and answers what the scripts left (RFC #2370). Harbor itself is replaced here."""

from __future__ import annotations

import asyncio
import json
import threading
import tomllib
from contextlib import closing
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given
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


@pytest.mark.unit
def test_a_round_runs_with_its_context_tokens_secrets_and_carried_files(tmp_path: Path, monkeypatch) -> None:
    sources, digest = source(tmp_path)
    notes = tmp_path / "notes"
    notes.write_text("from round 0\n")
    seen = {}

    def fake_trial(task, manifest, tokens, jobs_path, *, harbor, timeout_seconds, environment, secrets):
        seen["src_context"] = json.loads((task.directory / "solution" / "round.json").read_text())
        seen["tests_context"] = json.loads((task.directory / "tests" / "round.json").read_text())
        seen["carried"] = (task.directory / "solution" / "carry" / "work" / "notes").read_text()
        seen["task"] = tomllib.loads((task.directory / "task.toml").read_text())
        seen.update(tokens=tokens, secrets=secrets, environment=environment, timeout=timeout_seconds)
        left = tmp_path / "left"
        left.write_text("from round 1\n")
        check = RoundCheckResult("M1", "better", reward=0.9, metrics={"score": 0.9})
        return RoundTrial(jobs_path, None, check, {PurePosixPath("/work/notes"): left})

    now = 1_700_000_000.0
    monkeypatch.setattr(round_worker, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(round_machine, "run_round_trial", fake_trial)
    work = work_of(digest, pack_carry({PurePosixPath("/work/notes"): notes}))
    result = worker(tmp_path, sources).run_round("s", work)

    assert result.error is None and result.check is not None and result.check.activate == "M1"
    left = unpack_carry(result.carry, (PurePosixPath("/work/notes"),), tmp_path / "next")
    assert left[PurePosixPath("/work/notes")].read_text() == "from round 1\n"
    assert seen["carried"] == "from round 0\n"
    # Each script reaches the round routes of its own scenario.
    for phase in ("solution", "verifier"):
        assert seen["task"][phase]["env"]["REEF_RECIPE_API_URL"] == "https://reef.test/reef/scenarios/s/rounds/v1"
    # src sees the feedback of earlier rounds; only the tests see their metrics and reasons.
    assert seen["src_context"]["history"] == [
        {
            "round": 0,
            "outcome": "kept",
            "candidates": [],
            "served_artifact": None,
            "feedback": {"hint": "try lower lr"},
        }
    ]
    assert seen["tests_context"]["history"][0]["metrics"] == {"score": 0.5}
    assert seen["src_context"]["config"] == {"lr": 1e-5} and seen["src_context"]["attempt"] == 2
    expires_at = int(now + 600 + 300 + TOKEN_GRACE_SECONDS)
    expected = {
        phase: round_token_for(TOKEN, RoundCredential("s", "a" * 32, 1, 2, phase, expires_at))
        for phase in ("src", "tests")
    }
    assert (seen["tokens"].src, seen["tokens"].tests) == (expected["src"], expected["tests"])
    assert seen["secrets"] == {"HF_TOKEN": "secret"} and seen["environment"] == "docker"
    assert seen["timeout"] == 600 + 300 + round_worker.TRIAL_OVERHEAD_SECONDS


@pytest.mark.unit
@pytest.mark.parametrize(
    ("serves", "served_url", "expected"),
    [
        (serve_payload("M0"), None, "https://reef.test/reef/scenarios/s/evaluation"),
        (serve_payload("M0"), "https://models.test/", "https://models.test/reef/scenarios/s/evaluation"),
        (WITHDRAWAL, "https://models.test", None),
        (None, "https://models.test", None),
    ],
    ids=["control address", "own address", "serves nothing", "never served"],
)
def test_src_gets_the_address_of_the_model_that_its_scenario_serves(
    tmp_path: Path, monkeypatch, serves: ServePayload | None, served_url: str | None, expected: str | None
) -> None:
    sources, digest = source(tmp_path)
    seen = {}

    def fake_trial(task, manifest, tokens, jobs_path, **_):
        seen.update(tomllib.loads((task.directory / "task.toml").read_text()))
        return RoundTrial(jobs_path, None, RoundCheckResult(None, "none"), {})

    monkeypatch.setattr(round_machine, "run_round_trial", fake_trial)
    result = worker(tmp_path, sources, serves=serves, served_url=served_url).run_round("s", work_of(digest))

    assert result.error is None
    assert seen["solution"]["env"].get("REEF_MODEL_GATEWAY_URL") == expected
    assert "REEF_MODEL_GATEWAY_URL" not in seen["verifier"]["env"]
    # The models of the deployment need no model of the scenario.
    base = "https://reef.test" if served_url is None else "https://models.test"
    assert seen["solution"]["env"]["REEF_MODELS_URL"] == f"{base}/reef/scenarios/s/models"
    assert "REEF_MODELS_URL" not in seen["verifier"]["env"]


@pytest.mark.unit
def test_a_round_that_cannot_run_answers_why(tmp_path: Path, monkeypatch) -> None:
    sources, digest = source(tmp_path)
    assert "reef.recipe-sources" in worker(tmp_path, None).run_round("s", work_of(digest)).error
    assert "reef.recipe-api-url" in worker(tmp_path, sources, url=None).run_round("s", work_of(digest)).error
    no_secret = HostTrials("harbor", environment="docker", environ={})
    assert "HF_TOKEN" in worker(tmp_path, sources, trials=no_secret).run_round("s", work_of(digest)).error

    def failed_src(task, manifest, tokens, jobs_path, **_):
        return RoundTrial(jobs_path, "exit 3: Traceback", None, {})

    monkeypatch.setattr(round_machine, "run_round_trial", failed_src)
    assert worker(tmp_path, sources).run_round("s", work_of(digest)).error == "src failed: exit 3: Traceback"

    def no_harbor(task, manifest, tokens, jobs_path, **_):
        raise RoundTrialError("Harbor did not start: no such file")

    monkeypatch.setattr(round_machine, "run_round_trial", no_harbor)
    assert "Harbor did not start" in worker(tmp_path, sources).run_round("s", work_of(digest)).error


@pytest.mark.unit
def test_the_trials_get_the_addresses_of_reef_and_give_the_scripts_their_own(tmp_path: Path) -> None:
    """Rounds in a sandbox of their own: the worker writes the task with the network and the image that they name."""
    sources, digest = source(tmp_path)
    seen: dict[str, Any] = {}

    class RelayedTrials(HostTrials):
        image = "built-before"

        def script_network(self, reef: RoundNetwork) -> RoundNetwork:
            return RoundNetwork("http://relay.test/rounds", "http://relay.test/models")

        def run(self, round_task, manifest, tokens, jobs_path, *, reef, secrets, timeout_seconds):
            seen.update(tomllib.loads((round_task.directory / "task.toml").read_text()), reef=reef)
            return RoundTrial(jobs_path, None, RoundCheckResult(None, "none"), {})

    trials = RelayedTrials("harbor", environment="docker", environ={"HF_TOKEN": "secret"})
    result = worker(tmp_path, sources, served_url="https://models.test", trials=trials).run_round("s", work_of(digest))
    assert result.error is None
    assert seen["environment"]["docker_image"] == "built-before"
    assert seen["solution"]["env"]["REEF_RECIPE_API_URL"] == "http://relay.test/rounds"
    assert seen["reef"] == RoundNetwork(
        "https://reef.test/reef/scenarios/s/rounds/v1", "https://models.test/reef/scenarios/s/models"
    )


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["decided", "src failed", "harbor failed"])
def test_a_round_answers_what_its_scripts_printed_without_tokens_and_secrets(
    tmp_path: Path, monkeypatch, ending
) -> None:
    sources, digest = source(tmp_path)

    def printing_trial(task, manifest, tokens, jobs_path, *, secrets, **_):
        trial = jobs_path / "job" / "trial"
        for name, text in (
            (SRC_OUTPUT_FILE, f"src {tokens.src} {secrets['HF_TOKEN']}\n"),
            (TESTS_OUTPUT_FILE, f"tests {tokens.tests}\n"),
        ):
            (trial / name).parent.mkdir(parents=True)
            (trial / name).write_text(text)
        if ending == "harbor failed":
            raise RoundTrialError(f"harbor run exited 1: {tokens.tests}")
        error = f"src exited 1: {tokens.src} {secrets['HF_TOKEN']}" if ending == "src failed" else None
        return RoundTrial(trial, error, None if error else RoundCheckResult(None, "none"), {})

    monkeypatch.setattr(round_machine, "run_round_trial", printing_trial)
    trials = HostTrials("harbor", environment="docker", environ={"HF_TOKEN": "hf_0123456789"})
    result = worker(tmp_path, sources, trials=trials).run_round("s", work_of(digest))

    assert result.output == RoundOutput(
        ScriptOutput(f"src {TOKEN_MARK} [secret HF_TOKEN]\n"), ScriptOutput(f"tests {TOKEN_MARK}\n")
    )
    assert (
        result.error
        == {
            "decided": None,
            "src failed": f"src failed: src exited 1: {TOKEN_MARK} [secret HF_TOKEN]",
            "harbor failed": f"harbor run exited 1: {TOKEN_MARK}",
        }[ending]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("queued_expires_at", "has_tests"),
    [(1, True), (1_700_000_060, True), (1, False)],
    ids=["already-expired-with-tests", "near-expiry-with-tests", "already-expired-src-only"],
)
def test_a_round_that_waited_past_its_queued_expiry_runs_with_fresh_tokens(
    tmp_path: Path, monkeypatch, queued_expires_at: int, has_tests: bool
) -> None:
    manifest = MANIFEST if has_tests else MANIFEST.replace(b"tests: {entry: tests/test.sh, timeout_sec: 300}\n", b"")
    sources, digest = source(tmp_path, manifest)
    now = 1_700_000_000.0
    monkeypatch.setattr(round_worker, "time", SimpleNamespace(time=lambda: now))
    seen: dict[str, Any] = {}

    def fake_trial(task, manifest, tokens, jobs_path, **_):
        seen["tokens"] = tokens
        return RoundTrial(jobs_path, None, RoundCheckResult(None, "none") if has_tests else None, {})

    monkeypatch.setattr(round_machine, "run_round_trial", fake_trial)
    waited = RoundWork("a" * 32, 1, 2, digest, {}, None, None, (), None, queued_expires_at)
    result = worker(tmp_path, sources).run_round("s", waited)

    assert result.error is None
    expected_expiry = int(now + 600 + (300 if has_tests else 0) + TOKEN_GRACE_SECONDS)
    expected = {
        phase: round_token_for(
            TOKEN, RoundCredential("s", waited.run_id, waited.round, waited.attempt, phase, expected_expiry)
        )
        for phase in ("src", "tests")
    }
    assert (seen["tokens"].src, seen["tokens"].tests) == (expected["src"], expected["tests"])


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["harbor failed", "too long", "copy failed", "stopped"])
def test_a_failed_harbor_run_in_a_sandbox_of_its_own_answers_what_its_scripts_printed(
    tmp_path: Path, monkeypatch, ending: str
) -> None:
    sources, digest = source(tmp_path, MANIFEST.replace(b", secrets: [HF_TOKEN]", b""))
    work = work_of(digest)
    now = 1_700_000_000.0
    monkeypatch.setattr(round_worker, "time", SimpleNamespace(time=lambda: now))
    expires_at = int(now + 600 + 300 + TOKEN_GRACE_SECONDS)
    token = round_token_for(TOKEN, RoundCredential("s", work.run_id, work.round, work.attempt, "src", expires_at))
    machine = Machine(left={str(SRC_OUTPUT_FILE): f"step 1 {token}\n", str(TESTS_OUTPUT_FILE): "test 1\n"})
    machine.answers["harbor run"] = (
        ProgramTimeoutError("slow") if ending == "too long" else ProcessOutcome(1, "", f"Traceback {token}")
    )
    if ending == "copy failed":
        machine.answers["read"] = ProgramLaunchError("the sandbox is gone")
    scope = ProcessScope()
    if ending == "stopped":
        machine.pending = "harbor run"
        threading.Thread(target=lambda: machine.waiting.wait(10) and scope.request_stop(), daemon=True).start()
    binding = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        trials = MachineTrials(MachineExecutor(machine=machine), tmp_path / "work")
        result = worker(tmp_path, sources, trials=trials).run_round("s", work)
    finally:
        CURRENT_PROCESS_SCOPE.reset(binding)
        machine.released.set()

    assert machine.steps[-1] == "close" and result.error is not None and token not in result.error
    if ending in ("harbor failed", "too long"):
        assert result.output == RoundOutput(ScriptOutput(f"step 1 {TOKEN_MARK}\n"), ScriptOutput("test 1\n"))
    else:
        # No output came back, and the reason of the failure stays.
        assert result.output is None
    assert ("was stopped" if ending == "stopped" else "Harbor run failed") in result.error


@pytest.mark.unit
def test_a_recipe_with_secrets_does_not_run_in_a_sandbox_of_its_own(tmp_path: Path) -> None:
    sources, digest = source(tmp_path)
    machine = Machine()
    trials = MachineTrials(MachineExecutor(machine=machine), tmp_path / "work")
    error = worker(tmp_path, sources, trials=trials).run_round("s", work_of(digest)).error
    assert error == "a round in a sandbox of its own gets no secrets, and the recipe names ['HF_TOKEN']"
    assert machine.steps == []


def round_item(rounds: RoundTrialWorker) -> WorkItem:
    """A round item that ``rounds`` took from its queue."""
    payload = work_of("0" * 64).to_json()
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
            assert stored.final and RoundTrialResult.from_json(stored.result) == expected

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("error", [WorkLeaseLostError("lost"), ValueError("a local error")])
def test_another_error_of_the_finish_is_not_a_refusal_of_the_output(tmp_path: Path, monkeypatch, error) -> None:
    rounds = worker(tmp_path, None)
    item, results = round_item(rounds), []

    def finish(queue_name, item_id, worker_id, result, **_):
        results.append(result)
        raise error

    monkeypatch.setattr(rounds.queue, "finish", finish)
    with pytest.raises(type(error), match=str(error)):
        rounds.finish_item(item, PRINTED.to_json())
    assert results == [PRINTED.to_json()]


@pytest.mark.unit
@given(target=st.sampled_from(["/work/notes/value", "missing", "value", "/other/path"]))
@example(target="/work/notes/value")
def test_carry_restores_links_without_following_them_on_the_host(target):
    with TemporaryDirectory() as root:
        source = Path(root) / "notes"
        source.mkdir()
        (source / "value").write_text("previous")
        (source / "latest").symlink_to(target)
        path = PurePosixPath("/work/notes")
        data = pack_carry({path: source})
        unpacked = unpack_carry(data, [path], Path(root) / "unpacked")
        destination = Path(root) / "solution"
        copy_path(unpacked[path], destination)
        link = destination / "latest"
        assert (destination / "value").read_text() == "previous"
        if target == "/other/path":
            assert not link.is_symlink()
        else:
            assert link.is_symlink()
            assert str(link.readlink()) == ("missing" if target == "missing" else "value")


@pytest.mark.unit
@given(absolute=st.booleans(), name=st.sampled_from(["alias", "z-alias"]), content=st.text(max_size=12))
def test_carry_interprets_parent_after_the_archived_symlink(absolute, name, content):
    with TemporaryDirectory() as root:
        source = Path(root) / "notes"
        (source / "real/sub").mkdir(parents=True)
        (source / "real/value").write_text(content)
        (source / "value").write_text("other:" + content)
        (source / name).symlink_to("real/sub")
        path = PurePosixPath("/work/notes")
        (source / "latest").symlink_to((path if absolute else PurePosixPath()) / name / ".." / "value")
        unpacked = unpack_carry(pack_carry({path: source}), [path], Path(root) / "unpacked")
        destination = Path(root) / "solution"
        copy_path(unpacked[path], destination)
        assert (destination / "latest").is_symlink()
        assert (destination / "latest").read_bytes() == content.encode()


@pytest.mark.unit
def test_omitted_carry_link_reports_its_member_and_reason(tmp_path, caplog):
    link = tmp_path / "latest"
    link.symlink_to("/other/path")
    path = PurePosixPath("/work/latest")
    assert not unpack_carry(pack_carry({path: link}), [path], tmp_path / "unpacked")
    assert "work/latest: target outside carry paths" in caplog.text
