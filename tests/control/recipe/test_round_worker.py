"""The evaluation service's round worker writes a round's Harbor task from the recipe source, mints the round's
tokens, runs the trial and answers what the scripts left (RFC #2370). Harbor itself is replaced here."""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path, PurePosixPath

import pytest
from tests.support.coordination import memory_coordination
from tests.support.recipe_sources import tar_gz
from tests.support.serving import serve_payload

from reef.control.recipe.rounds import worker as round_worker
from reef.control.recipe.rounds.worker import RoundTrialWorker, pack_carry, unpack_carry
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.round_values import RoundCheckResult, RoundSummary
from reef.core.work.inference import WITHDRAWAL, ServePayload
from reef.core.work.queue import NewWork
from reef.core.work.recipe_rounds import (
    RECIPE_ROUND_KIND,
    RECIPE_ROUNDS_QUEUE,
    RoundOutput,
    RoundTrialResult,
    RoundWork,
    ScriptOutput,
)
from reef.execution.sandbox.round_output import SRC_OUTPUT_FILE, TESTS_OUTPUT_FILE, TOKEN_MARK
from reef.execution.sandbox.round_trial import RoundTrial, RoundTrialError

TOKEN = "service-token"
MANIFEST = b"""\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.sh, timeout_sec: 600, secrets: [HF_TOKEN]}
tests: {entry: tests/test.sh, timeout_sec: 300}
carry: [/work/notes]
"""


def source(tmp_path: Path) -> tuple[DirectorySources, str]:
    data = tar_gz(
        {
            "recipe.yml": MANIFEST,
            "environment/Dockerfile": b"FROM python:3.12-slim\n",
            "src/run.sh": b"#!/bin/bash\n",
            "tests/test.sh": b"#!/bin/bash\n",
        }
    )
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
        harbor="harbor",
        environment="docker",
        work_directory=tmp_path / "work",
        worker_id="w",
        environ={"HF_TOKEN": "secret"},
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

    monkeypatch.setattr(round_worker, "run_round_trial", fake_trial)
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
    expected = {
        phase: round_token_for(TOKEN, RoundCredential("s", "a" * 32, 1, 2, phase, 2_000_000_000))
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

    monkeypatch.setattr(round_worker, "run_round_trial", fake_trial)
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
    missing = worker(tmp_path, sources)
    missing.environ = {}
    assert "HF_TOKEN" in missing.run_round("s", work_of(digest)).error

    expired = RoundWork("a" * 32, 1, 2, digest, {}, None, None, (), None, int(time.time()) + 60)
    assert "tokens expire" in worker(tmp_path, sources).run_round("s", expired).error

    def failed_src(task, manifest, tokens, jobs_path, **_):
        return RoundTrial(jobs_path, "exit 3: Traceback", None, {})

    monkeypatch.setattr(round_worker, "run_round_trial", failed_src)
    assert worker(tmp_path, sources).run_round("s", work_of(digest)).error == "src failed: exit 3: Traceback"

    def no_harbor(task, manifest, tokens, jobs_path, **_):
        raise RoundTrialError("Harbor did not start: no such file")

    monkeypatch.setattr(round_worker, "run_round_trial", no_harbor)
    assert "Harbor did not start" in worker(tmp_path, sources).run_round("s", work_of(digest)).error


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["decided", "src failed", "harbor failed"])
def test_a_round_answers_what_its_scripts_printed_without_the_tokens(tmp_path: Path, monkeypatch, ending) -> None:
    sources, digest = source(tmp_path)

    def printing_trial(task, manifest, tokens, jobs_path, **_):
        trial = jobs_path / "job" / "trial"
        for name, text in ((SRC_OUTPUT_FILE, f"src {tokens.src}\n"), (TESTS_OUTPUT_FILE, f"tests {tokens.tests}\n")):
            (trial / name).parent.mkdir(parents=True)
            (trial / name).write_text(text)
        if ending == "harbor failed":
            raise RoundTrialError(f"harbor run exited 1: {tokens.tests}")
        error = f"src exited 1: {tokens.src}" if ending == "src failed" else None
        return RoundTrial(trial, error, None if error else RoundCheckResult(None, "none"), {})

    monkeypatch.setattr(round_worker, "run_round_trial", printing_trial)
    result = worker(tmp_path, sources).run_round("s", work_of(digest))

    assert result.output == RoundOutput(ScriptOutput(f"src {TOKEN_MARK}\n"), ScriptOutput(f"tests {TOKEN_MARK}\n"))
    assert (
        result.error
        == {
            "decided": None,
            "src failed": f"src failed: src exited 1: {TOKEN_MARK}",
            "harbor failed": f"harbor run exited 1: {TOKEN_MARK}",
        }[ending]
    )


@pytest.mark.unit
def test_a_data_service_that_refuses_the_output_gets_the_result_without_it(tmp_path: Path, monkeypatch) -> None:
    rounds = worker(tmp_path, None)
    queue = rounds.queue
    payload = work_of("0" * 64).to_json()
    queue.append(NewWork(RECIPE_ROUNDS_QUEUE, "item", "s", RECIPE_ROUND_KIND, payload))
    item = queue.take(RECIPE_ROUNDS_QUEUE, "w", [RECIPE_ROUND_KIND])
    finish = queue.finish

    def earlier_release(queue_name, item_id, worker_id, result, **options):
        if "output" in result:
            raise ValueError("result must use this operation's canonical format")
        return finish(queue_name, item_id, worker_id, result, **options)

    monkeypatch.setattr(queue, "finish", earlier_release)
    result = RoundTrialResult("src failed", output=RoundOutput(ScriptOutput("Traceback\n")))
    rounds.finish_item(item, result.to_json())
    stored = queue.read(RECIPE_ROUNDS_QUEUE, "item")
    assert stored.final and RoundTrialResult.from_json(stored.result) == RoundTrialResult("src failed")
