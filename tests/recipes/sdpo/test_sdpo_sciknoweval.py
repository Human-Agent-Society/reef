"""The SciKnowEval example: the training order, the reference's scorer, and the requests the stage builds.

The stage's wait for a new artifact runs against a Reef app with a stub trainer.

Torch/ray free and offline: the container-side module is loaded directly and
its dataset directory is pointed at a fixture, the way
``tests/recipes/sdft/test_sdft_skill_stream.py`` loads the skill stream's.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import logging
import sys
import time
import urllib.error
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client import ReefClientError

from reef.core.http.auth import ClientCredential, client_token_for
from tests.support.example_entrypoints import install_harbor_protocol
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, TOKEN, ServedReef
from tests.support.running_rounds import RunningRounds

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "recipes" / "sdpo" / "examples" / "sciknoweval"
#: One row of the reference's split, with its fixed system prompt.
SYSTEM_PROMPT = "Given a question and four options, please select the right answer.\n<answer>\nA\n</answer>\n"
ROW = {
    "idx": 1522,
    "kind": "mcq",
    "dataset": "sciknoweval",
    "answer": "B",
    "prompt": "Which molecule?\n\nA: one\nB: two\nC: three\nD: four\nPlease reason step by step.",
    "system": SYSTEM_PROMPT,
}


@pytest.fixture(scope="module")
def chemistry(tmp_path_factory: pytest.TempPathFactory):
    """``chemistry.py`` as the task container runs it, with a two-row split beside it."""
    data = tmp_path_factory.mktemp("chemistry")
    for split, rows in (("train", [ROW, {**ROW, "idx": 2, "answer": "C"}]), ("test", [ROW])):
        (data / f"{split}.json").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    path = EXAMPLE / "harbor" / "chemistry" / "environment" / "chemistry.py"
    spec = importlib.util.spec_from_file_location("sdpo_chemistry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["sdpo_chemistry"] = module
    spec.loader.exec_module(module)
    module.DATA_DIR = data
    return module


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(answers=st.lists(st.sampled_from(list("ABCD")), min_size=1, max_size=15))
def test_reference_splits_keep_row_order_and_do_not_mix_after_replacement(chemistry, answers) -> None:
    train = chemistry.load_split("train")
    assert [row["answer"] for row in train] == ["B", "C"]
    assert len(chemistry.load_split("test")) == 1
    with pytest.raises(FileNotFoundError, match="clones the reference"):
        chemistry.load_split("validation")

    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as changes:
        path = Path(folder)
        changes.setattr(chemistry, "DATA_DIR", path)
        rows = [{**ROW, "idx": i, "answer": answer, "prompt": f"α {i}\n?"} for i, answer in enumerate(answers)]
        (path / "test.json").write_text(json.dumps(ROW))
        for ordered in (rows, rows[::-1]):
            (path / "train.json").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered))
            assert chemistry.load_split("train") == ordered
            assert chemistry.load_split("test") == [ROW]


@pytest.mark.property
def test_the_answer_rule_follows_the_reference_scorer(chemistry) -> None:
    for answer in "ABCD":
        for candidate in "ABCD":
            response = f"<answer>X</answer> correction <answer> {candidate} </answer>"
            assert chemistry.extract_answer(response) == candidate
            assert chemistry.is_correct(response, answer) == (candidate == answer)
    text = "<reasoning>\nsome steps\n</reasoning>\n<answer>\nB\n</answer>"
    assert chemistry.extract_answer(text) == "B"
    # The last tag wins, and a response without one is scored as it stands.
    assert chemistry.extract_answer("<answer>A</answer> then <answer> C </answer>") == "C"
    assert chemistry.extract_answer("D") == "D"
    assert chemistry.is_correct(text, "B")
    assert not chemistry.is_correct(text, "A")
    # The reference compares the letter alone, so a restated answer is wrong.
    assert not chemistry.is_correct("<answer>\nB: two\n</answer>", "B")


@pytest.mark.property
def test_the_question_schedule_shuffles_each_epoch_and_drops_only_the_tail(chemistry) -> None:
    schedule = chemistry.question_schedule(1890, 30, 32, 42)

    assert all(len(step) == 32 for step in schedule)
    assert len(schedule) == 1890 * 30 // 32
    flat = [index for step in schedule for index in step]
    # Steps run across the epoch boundary; the first epoch is one shuffle of the split.
    for start in range(0, len(flat), 1890):
        epoch = flat[start : start + 1890]
        assert len(set(epoch)) == len(epoch)
        assert set(epoch) <= set(range(1890))
    # The order is fixed by the seed, and differs between epochs and seeds.
    assert schedule == chemistry.question_schedule(1890, 30, 32, 42)
    assert flat[:32] != flat[1890 : 1890 + 32]
    assert chemistry.question_schedule(1890, 30, 32, 7) != schedule


@pytest.mark.integration
def test_the_grid_is_sampled_in_one_pool_and_kept_in_group_and_rollout_order(chemistry) -> None:
    served = []

    def inference_with_record(scenario, path, payload):
        prompt = payload["messages"][1]["content"]
        assert payload["messages"] == [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        served.append(prompt)
        receipt = f"receipt-{len(served)}"
        return {"choices": [{"message": {"content": f"<answer>\nA\n</answer> {receipt}"}}]}, receipt

    client = SimpleNamespace(inference=None, inference_with_record=inference_with_record)
    other = {**ROW, "prompt": "Another question?", "answer": "A"}
    grid = chemistry.sample_grid(client, [ROW, other], 3, concurrency=4)

    # One request per (question, rollout), every request recorded at temperature 1.
    assert sorted(served) == sorted([ROW["prompt"]] * 3 + ["Another question?"] * 3)
    assert [len(rollouts) for rollouts in grid] == [3, 3]
    assert all(text.endswith(receipt) for rollouts in grid for text, receipt in rollouts)


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    pairs=st.lists(st.tuples(st.sampled_from(list("ABCD")), st.sampled_from(list("ABCD"))), min_size=1, max_size=8),
    workers=st.integers(1, 4),
)
@example(pairs=list(zip("BBAD", "AAAA", strict=True)), workers=2)
def test_parallel_evaluation_counts_every_single_choice_and_no_training_requests(chemistry, pairs, workers) -> None:
    """avg@n asks n unreported single-choice requests per question and scores the fraction correct."""
    asked = []
    letters = {ROW["prompt"]: iter(p[0] for p in pairs), "Another question?": iter(p[1] for p in pairs)}

    def inference(scenario, path, payload):
        asked.append(payload)
        letter = next(letters[payload["messages"][1]["content"]])
        return {"choices": [{"message": {"content": f"<answer>\n{letter}\n</answer>"}}]}

    client = SimpleNamespace(inference=inference, inference_with_record=None)
    other = {**ROW, "prompt": "Another question?", "answer": "A"}
    result = chemistry.evaluate(client, [ROW, other], n=len(pairs), concurrency=workers)

    # The first question scores 2 of 4, the second 4 of 4.
    expected = sum((left == "B") + (right == "A") for left, right in pairs) / (len(pairs) * 2)
    assert result["avg_at_n"] == pytest.approx(expected)
    assert Counter(payload["messages"][1]["content"] for payload in asked) == {
        prompt: len(pairs) for prompt in letters
    }
    assert (result["n"], result["questions"]) == (len(pairs), 2)
    # Reef's chat capture serves one choice per request, so no request asks for more.
    assert len(asked) == len(pairs) * 2
    assert all("n" not in payload for payload in asked)
    assert all(payload["temperature"] == 0.6 and payload["top_p"] == 0.95 for payload in asked)


@pytest.mark.integration
def test_the_stage_samples_the_next_grid_only_after_the_new_artifact_serves(
    chemistry, reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chemistry, "SERVICE_URL", f"http://127.0.0.1:{reef.served.port}")
    # The stage holds a client token, which opens every route that it calls.
    monkeypatch.setattr(chemistry, "TOKEN", client_token_for(TOKEN, ClientCredential("s", int(time.time()) + 600)))
    monkeypatch.setattr(chemistry, "SCENARIO", "s")
    monkeypatch.setattr(chemistry, "time", SimpleNamespace(time=time.time, sleep=lambda _: time.sleep(0.05)))
    config = {"groups_per_step": 1, "rollouts_per_group": 2}
    with RunningRounds(tmp_path, reef, "sdpo", config):
        first = chemistry.wait_for_artifact(None, 60)
        for rollout in range(2):
            messages = [{"role": "user", "content": "Which molecule?"}]
            called = inference(f"i{rollout}", scenario="s", messages=messages, response=REPLY)
            reef.dispatcher.records.accept_record(replace(called, artifact_id=first))
            metadata = {"step": 1, "group": 0, "rollout": rollout, "teacher_context": ""}
            graded = report(f"r{rollout}", f"i{rollout}", scenario="s", score=float(rollout), metadata=metadata)
            reef.dispatcher.records.accept_record(graded)
        trained = chemistry.wait_for_artifact(first, 60)
    assert len(reef.batches) == 1
    rows = reef.dispatcher.lifecycle.registry.require("s").artifact_catalog.artifacts()
    assert [(row["artifact_id"], row["active"]) for row in rows] == [(trained, True), (first, False)]


@pytest.mark.integration
def test_artifact_wait_retries_only_until_the_new_version_serves(chemistry, exercise_artifact_wait) -> None:
    exercise_artifact_wait(chemistry)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    """The example's ``agent`` and ``recipe_run`` modules."""
    install_harbor_protocol(monkeypatch)
    package = EXAMPLE / "harness"
    spec = importlib.util.spec_from_file_location(
        "_sciknoweval_harness", package / "__init__.py", submodule_search_locations=[str(package)]
    )
    monkeypatch.setitem(sys.modules, "_sciknoweval_harness", importlib.util.module_from_spec(spec))
    for name, value in {
        "REEF_SCENARIO": "s",
        "REEF_PORT": "1",
        "REEF_SERVICE_URL": "http://host.docker.internal:1",
        "REEF_TOKEN": "service-token",
        "REEF_CLIENT_TOKEN": "client-token",
        "SDPO_STEPS": "2",
    }.items():
        monkeypatch.setenv(name, value)
    return (
        importlib.import_module("_sciknoweval_harness.agent"),
        importlib.import_module("_sciknoweval_harness.recipe_run"),
    )


def reef_answering(state: str, training: dict | None) -> SimpleNamespace:
    """A client of a Reef whose scenario ``s`` has one recipe run in ``state``, with ``training`` in its last round."""
    runs = "/reef/scenarios/s/recipe-runs"
    answers = {
        runs: {"runs": [{"run_id": "r", "state": state}]},
        f"{runs}/r": {"rounds": [{"training": None}, {"training": training}]},
    }
    return SimpleNamespace(get=answers.__getitem__)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("state", "training", "message"),
    [
        ("stopped", None, "no recipe run trains"),
        ("running", {"state": "failed", "error": "the disk is full"}, "training failed: the disk is full"),
    ],
)
def test_failed_training_cancels_one_stage_and_a_retry_uses_only_the_client_token(
    harness, state: str, training: dict | None, message: str
) -> None:
    agent, _ = harness
    ended = []

    async def endless_stage(command: str, env: dict[str, str], timeout_sec: int) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(command)

    trial = agent.HarborAgent()
    trial.logger = logging.getLogger("test")
    trial.reef = reef_answering(state, training)
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(trial.run("", SimpleNamespace(exec=endless_stage), None))
    assert len(ended) == 1

    seen = {}

    async def stage(command: str, env: dict[str, str], timeout_sec: int) -> SimpleNamespace:
        seen.update(env)
        await asyncio.sleep(0.05)
        return SimpleNamespace(return_code=0)

    trial.reef = reef_answering("running", None)
    asyncio.run(trial.run("", SimpleNamespace(exec=stage), None))
    assert (seen["REEF_TOKEN"], seen["REEF_SCENARIO"], seen["SDPO_STEPS"]) == ("client-token", "s", "2")
    assert "service-token" not in seen.values()
    assert len(ended) == 1


@pytest.mark.property
def test_the_watch_survives_a_transient_error_on_either_read_until_training_fails(harness, monkeypatch) -> None:
    _, recipe_run = harness
    monkeypatch.setattr(recipe_run, "WATCH_INTERVAL_S", 0)
    base = "/reef/scenarios/chem%20one/recipe-runs"
    listed = {"runs": [{"state": "running", "run_id": "run"}]}
    failed = {"rounds": [{"training": {"state": "failed", "error": "out of memory"}}]}
    for path in (base, base + "/run"):
        for error in (
            ReefClientError(503, "busy"),
            TimeoutError(),
            urllib.error.URLError("refused"),
            *(ReefClientError(status, "refused") for status in (401, 403, 404)),
        ):
            calls = []

            def get(route, *, error=error, path=path, calls=calls):
                if len(calls) > 4:
                    raise AssertionError("the monitor continued after a failed run")
                first = route not in calls
                calls.append(route)
                if first and route == path:
                    raise error
                return listed if route == base else failed

            watch = recipe_run.watch_recipe_run(SimpleNamespace(get=get), "chem one")
            initial = [base] if path == base else [base, base + "/run"]
            if isinstance(error, ReefClientError) and error.status in (401, 403, 404):
                with pytest.raises(ReefClientError) as raised:
                    asyncio.run(watch)
                assert raised.value is error and calls == initial
            else:
                with pytest.raises(RuntimeError, match="training failed: out of memory"):
                    asyncio.run(watch)
                assert calls == [*initial, base, base + "/run"]
