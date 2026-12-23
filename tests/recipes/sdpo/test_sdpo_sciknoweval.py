"""The SciKnowEval example: the training order, the reference's scorer, and the requests the stage builds.

The stage's wait for a new artifact runs against a Reef app with a stub trainer.

Torch/ray free and offline: the container-side module is loaded directly and
its dataset directory is pointed at a fixture, the way
``tests/recipes/sdft/test_sdft_skill_stream.py`` loads the skill stream's.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import replace
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest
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


@pytest.mark.unit
def test_the_split_loads_as_the_reference_writes_it(chemistry) -> None:
    train = chemistry.load_split("train")
    assert [row["answer"] for row in train] == ["B", "C"]
    assert len(chemistry.load_split("test")) == 1
    with pytest.raises(FileNotFoundError, match="clones the reference"):
        chemistry.load_split("validation")


@pytest.mark.unit
def test_the_request_is_the_reference_system_prompt_then_the_question(chemistry) -> None:
    assert chemistry.messages(ROW) == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ROW["prompt"]},
    ]


@pytest.mark.unit
def test_the_answer_rule_follows_the_reference_scorer(chemistry) -> None:
    text = "<reasoning>\nsome steps\n</reasoning>\n<answer>\nB\n</answer>"
    assert chemistry.extract_answer(text) == "B"
    # The last tag wins, and a response without one is scored as it stands.
    assert chemistry.extract_answer("<answer>A</answer> then <answer> C </answer>") == "C"
    assert chemistry.extract_answer("D") == "D"
    assert chemistry.is_correct(text, "B")
    assert not chemistry.is_correct(text, "A")
    # The reference compares the letter alone, so a restated answer is wrong.
    assert not chemistry.is_correct("<answer>\nB: two\n</answer>", "B")


@pytest.mark.unit
def test_the_question_schedule_shuffles_each_epoch_and_drops_only_the_tail(chemistry) -> None:
    schedule = chemistry.question_schedule(1890, 30, 32, 42)

    assert all(len(step) == 32 for step in schedule)
    assert len(schedule) == 1890 * 30 // 32
    flat = [index for step in schedule for index in step]
    # Steps run across the epoch boundary; the first epoch is one shuffle of the split.
    assert sorted(flat[:1890]) == list(range(1890))
    assert sorted(flat[1890:3780]) == list(range(1890))
    # The order is fixed by the seed, and differs between epochs and seeds.
    assert schedule == chemistry.question_schedule(1890, 30, 32, 42)
    assert flat[:32] != flat[1890 : 1890 + 32]
    assert chemistry.question_schedule(1890, 30, 32, 7) != schedule


@pytest.mark.unit
def test_the_grid_is_sampled_in_one_pool_and_kept_in_group_and_rollout_order(chemistry) -> None:
    served = []

    def inference_with_record(scenario, path, payload):
        served.append(payload["messages"][1]["content"])
        receipt = f"receipt-{len(served)}"
        return {"choices": [{"message": {"content": f"<answer>\nA\n</answer> {receipt}"}}]}, receipt

    client = SimpleNamespace(inference=None, inference_with_record=inference_with_record)
    other = {**ROW, "prompt": "Another question?", "answer": "A"}
    grid = chemistry.sample_grid(client, [ROW, other], 3, concurrency=4)

    # One request per (question, rollout), every request recorded at temperature 1.
    assert sorted(served) == sorted([ROW["prompt"]] * 3 + ["Another question?"] * 3)
    assert [len(rollouts) for rollouts in grid] == [3, 3]
    assert all(text.endswith(receipt) for rollouts in grid for text, receipt in rollouts)


@pytest.mark.unit
def test_evaluation_is_unreported_and_asks_one_choice_per_request(chemistry) -> None:
    """avg@n asks n unreported single-choice requests per question and scores the fraction correct."""
    asked = []
    letters = {ROW["prompt"]: iter(["B", "B", "A", "D"]), "Another question?": iter(["A"] * 4)}

    def inference(scenario, path, payload):
        asked.append(payload)
        letter = next(letters[payload["messages"][1]["content"]])
        return {"choices": [{"message": {"content": f"<answer>\n{letter}\n</answer>"}}]}

    client = SimpleNamespace(inference=inference, inference_with_record=None)
    other = {**ROW, "prompt": "Another question?", "answer": "A"}
    result = chemistry.evaluate(client, [ROW, other], n=4, concurrency=2)

    # The first question scores 2 of 4, the second 4 of 4.
    assert result["avg_at_n"] == pytest.approx(0.75)
    assert (result["n"], result["questions"]) == (4, 2)
    # Reef's chat capture serves one choice per request, so no request asks for more.
    assert len(asked) == 8
    assert all("n" not in payload for payload in asked)
    assert all(payload["temperature"] == 0.6 and payload["top_p"] == 0.95 for payload in asked)


@pytest.mark.integration
def test_the_stage_samples_the_next_grid_only_after_the_new_artifact_serves(
    chemistry, reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chemistry, "SERVICE_URL", f"http://127.0.0.1:{reef.served.port}")
    monkeypatch.setattr(chemistry, "TOKEN", TOKEN)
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


@pytest.mark.unit
def test_waiting_ends_when_the_service_is_gone_or_nothing_new_serves(
    chemistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chemistry, "SERVICE_URL", "http://127.0.0.1:1")
    with pytest.raises(RuntimeError, match="is gone or rejects"):
        chemistry.wait_for_artifact(None, 60)
    monkeypatch.setattr(chemistry, "serving_status", lambda: {"state": "ready", "artifact_id": "v1"})
    with pytest.raises(TimeoutError, match="no artifact after v1"):
        chemistry.wait_for_artifact("v1", -1)


@pytest.mark.unit
def test_a_status_that_reef_cannot_read_is_asked_again(chemistry, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(code: int) -> None:
        def answer(request: urllib.request.Request, timeout: float) -> None:
            raise urllib.error.HTTPError(request.full_url, code, "refused", Message(), None)

        monkeypatch.setattr(urllib.request, "urlopen", answer)

    refuse(503)
    assert chemistry.serving_status() is None
    refuse(401)
    with pytest.raises(RuntimeError, match="is gone or rejects"):
        chemistry.serving_status()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("state", "training", "message"),
    [
        ("stopped", None, "no recipe run trains"),
        ("running", {"state": "failed", "error": "the disk is full"}, "training failed: the disk is full"),
    ],
)
def test_waiting_ends_when_the_step_cannot_train(
    chemistry, monkeypatch: pytest.MonkeyPatch, state: str, training: dict | None, message: str
) -> None:
    answers = {
        "inference/status": {"state": "ready", "artifact_id": "v1"},
        "recipe-runs": {"runs": [{"run_id": "r", "state": state}]},
        "recipe-runs/r": {"rounds": [{"training": None}, {"training": training}]},
    }
    monkeypatch.setattr(chemistry, "read_scenario", answers.__getitem__)
    with pytest.raises(RuntimeError, match=message):
        chemistry.wait_for_artifact("v1", 60)
