"""The SciKnowEval and tool-use example: the reference's prompts and scorers, the training order, and the requests
the stage builds.

Torch/ray free and offline: the container-side modules are loaded directly
from the task's environment directory, the way
``tests/recipes/sdft/test_sdft_skill_stream.py`` loads the skill stream's. The
rows are the reference's, cut to their scored fields.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVIRONMENT = REPO_ROOT / "recipes" / "sdpo" / "examples" / "sciknoweval" / "harbor" / "environment"
#: One row of the reference's Chemistry split, with its fixed system prompt, shortened.
SYSTEM_PROMPT = "Given a question and four options, please select the right answer.\n<answer>\nA\n</answer>\n"
ROW = {
    "idx": 1522,
    "kind": "mcq",
    "dataset": "sciknoweval",
    "answer": "B",
    "prompt": "Which molecule?\n\nA: one\nB: two\nC: three\nD: four\nPlease reason step by step.",
    "system": SYSTEM_PROMPT,
}
#: Tool-use targets of the reference's training split: one call, two calls, a nested input and a hyphenated name.
ONE_CALL = '[{"Action": "getRandomAxolotlImage", "Action_Input": "{}"}]'
TWO_CALLS = json.dumps(
    [
        {"Action": "getQuestionById", "Action_Input": '{"question_id": 14220321}'},
        {"Action": "searchQuestions", "Action_Input": '{"q": "JavaScript promises", "sort": "relevance"}'},
    ]
)
NESTED_INPUT = json.dumps(
    [{"Action": "sendHttpRequest", "Action_Input": '{"method": "GET", "headers": {"X-Real-IP": "10.0.0.1"}}'}]
)
HYPHENATED_NAME = json.dumps([{"Action": "get-user", "Action_Input": '{"user_id": 12345, "site": "StackOverflow"}'}])
#: One row of the reference's tool-use split, which has no system prompt.
TOOLUSE_ROW = {
    "idx": 4046,
    "kind": "tooluse",
    "dataset": "tooluse",
    "answer": ONE_CALL,
    "prompt": "Your task is to answer the user's question using available tools. \nBegin!\nQuestion: An axolotl?",
    "system": None,
}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tasks() -> ModuleType:
    """``tasks.py`` as the task container runs it."""
    return load_module("sdpo_sciknoweval_tasks", ENVIRONMENT / "tasks.py")


@pytest.fixture(scope="module")
def sampling(tasks: ModuleType) -> ModuleType:
    """``sampling.py`` as the task container runs it, with ``tasks.py`` as its ``tasks`` import."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "tasks", tasks)
        return load_module("sdpo_sciknoweval_sampling", ENVIRONMENT / "sampling.py")


def question(tasks: ModuleType, row: dict):
    """``row`` as the ``tasks.Question`` that ``tasks.load_split`` makes of it."""
    return tasks.Question(row["dataset"], row["system"], row["prompt"], row["answer"])


def calls_text(answer: str) -> str:
    """A ReAct response that makes the calls of ``answer`` exactly as the dataset writes them."""
    return "\n".join(
        f"Thought: I call the tool.\nAction: {call['Action']}\nAction Input: {call['Action_Input']}"
        for call in json.loads(answer)
    )


@pytest.mark.unit
def test_the_split_loads_as_the_reference_writes_it(tasks, tmp_path: Path) -> None:
    (tmp_path / "train.json").write_text("\n".join(json.dumps(row) for row in (ROW, TOOLUSE_ROW)) + "\n")

    assert tasks.load_split(tmp_path, "train") == [question(tasks, ROW), question(tasks, TOOLUSE_ROW)]
    with pytest.raises(FileNotFoundError, match="clones the reference"):
        tasks.load_split(tmp_path, "test")


@pytest.mark.unit
def test_the_request_is_the_rows_system_prompt_then_the_question(tasks) -> None:
    assert question(tasks, ROW).messages() == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ROW["prompt"]},
    ]
    # A tool-use row has no system prompt.
    assert question(tasks, TOOLUSE_ROW).messages() == [{"role": "user", "content": TOOLUSE_ROW["prompt"]}]


@pytest.mark.unit
def test_a_question_has_a_dataset_and_an_answer_that_the_reference_scores(tasks) -> None:
    with pytest.raises(ValueError, match="no scorer"):
        tasks.Question("gsm8k", None, "1 + 1?", "2")
    # A tool-use answer that the scorer cannot read is refused when the question is made.
    for answer in ("B", '{"Action": "getUser"}', '[{"Action": "getUser", "Action_Input": "user_id=1"}]'):
        with pytest.raises(ValueError, match="JSON text of a list of calls"):
            tasks.Question("tooluse", None, TOOLUSE_ROW["prompt"], answer)


@pytest.mark.unit
def test_each_task_names_its_reference_split(tasks) -> None:
    assert tasks.split_directory("biology") == Path("/opt/sdpo-reference/datasets/sciknoweval/biology")
    assert tasks.split_directory("tooluse") == Path("/opt/sdpo-reference/datasets/tooluse")
    with pytest.raises(ValueError, match="chemistry, physics, biology, material, tooluse"):
        tasks.split_directory("materials")


@pytest.mark.unit
def test_the_answer_rule_follows_the_reference_scorer(tasks) -> None:
    text = "<reasoning>\nsome steps\n</reasoning>\n<answer>\nB\n</answer>"
    assert tasks.mcq_answer(text) == "B"
    # The last tag wins, and a response without one is scored as it stands.
    assert tasks.mcq_answer("<answer>A</answer> then <answer> C </answer>") == "C"
    assert tasks.mcq_answer("D") == "D"
    assert question(tasks, ROW).score(text) == 1.0
    assert question(tasks, {**ROW, "answer": "A"}).score(text) == 0.0
    # The reference compares the letter alone, so a restated answer is wrong.
    assert question(tasks, ROW).score("<answer>\nB: two\n</answer>") == 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "response", "score"),
    [
        pytest.param(ONE_CALL, calls_text(ONE_CALL), 1.0, id="one-call"),
        pytest.param(TWO_CALLS, calls_text(TWO_CALLS), 1.0, id="two-calls"),
        # The names are a multiset and the inputs one merged object: the order of the calls and keys is free.
        pytest.param(
            TWO_CALLS,
            'Action: searchQuestions\nAction Input: {"sort": "relevance", "q": "JavaScript promises"}\n'
            'Action: getQuestionById\nAction Input: {"question_id": 14220321}',
            1.0,
            id="reordered",
        ),
        # An input that does not parse is skipped; an input of the wrong type or a missing call is wrong.
        pytest.param(ONE_CALL, calls_text(ONE_CALL) + "\nAction Input: {not json}", 1.0, id="unparsed-input"),
        pytest.param(TWO_CALLS, calls_text(TWO_CALLS).replace("14220321", '"14220321"'), 0.0, id="wrong-type"),
        pytest.param(TWO_CALLS, calls_text(TWO_CALLS).split("\nThought")[0], 0.0, id="missing-call"),
        pytest.param(ONE_CALL, calls_text(ONE_CALL) * 2, 0.0, id="extra-call"),
        # The reference's patterns cannot read a nested input or a hyphenated name, so these never score.
        pytest.param(NESTED_INPUT, calls_text(NESTED_INPUT), 0.0, id="nested-input"),
        pytest.param(HYPHENATED_NAME, calls_text(HYPHENATED_NAME), 0.0, id="hyphenated-name"),
    ],
)
def test_the_tooluse_scorer_follows_the_reference(tasks, answer: str, response: str, score: float) -> None:
    assert question(tasks, {**TOOLUSE_ROW, "answer": answer}).score(response) == score


@pytest.mark.unit
def test_the_question_schedule_shuffles_each_epoch_and_drops_each_epochs_tail(sampling) -> None:
    schedule = sampling.question_schedule(1890, 30, 32, 42)

    # 1890 questions make 59 full steps an epoch: the last 2 questions of each epoch's shuffle do not train.
    assert all(len(step) == 32 for step in schedule)
    assert len(schedule) == 30 * 59
    assert len({index for step in schedule[:59] for index in step}) == 59 * 32  # no question twice in an epoch
    assert len({index for step in schedule[59:118] for index in step}) == 59 * 32
    # The order is fixed by the seed, and differs between epochs and seeds.
    assert schedule == sampling.question_schedule(1890, 30, 32, 42)
    assert schedule[0] != schedule[59]
    assert sampling.question_schedule(1890, 30, 32, 7) != schedule


@pytest.mark.unit
def test_the_grid_is_sampled_in_one_pool_and_kept_in_group_and_rollout_order(sampling, tasks) -> None:
    served, payloads = [], []

    def inference_with_record(scenario, path, payload):
        payloads.append(payload)
        served.append(payload["messages"][-1]["content"])
        receipt = f"receipt-{len(served)}"
        return {"choices": [{"message": {"content": f"<answer>\nA\n</answer> {receipt}"}}]}, receipt

    client = SimpleNamespace(inference=None, inference_with_record=inference_with_record)
    grid = sampling.sample_grid(client, [question(tasks, ROW), question(tasks, TOOLUSE_ROW)], 3, concurrency=4)

    # One request per (question, rollout), every request recorded at temperature 1.
    assert sorted(served) == sorted([ROW["prompt"]] * 3 + [TOOLUSE_ROW["prompt"]] * 3)
    assert all(payload["temperature"] == 1.0 for payload in payloads)
    assert [len(rollouts) for rollouts in grid] == [3, 3]
    assert all(text.endswith(receipt) for rollouts in grid for text, receipt in rollouts)
    # The samples stage trains the sampled token IDs: every training call asks for them and their log-probs.
    assert all(payload["logprobs"] is True and payload["return_token_ids"] is True for payload in payloads)


@pytest.mark.unit
def test_evaluation_is_unreported_and_asks_one_choice_per_request(sampling, tasks) -> None:
    """avg@n asks n unreported single-choice requests per question and averages their scores."""
    asked = []
    responses = {
        ROW["prompt"]: iter(["<answer>B</answer>", "<answer>B</answer>", "<answer>A</answer>", "D"]),
        TOOLUSE_ROW["prompt"]: iter([calls_text(ONE_CALL)] * 4),
    }

    def inference(scenario, path, payload):
        asked.append(payload)
        return {"choices": [{"message": {"content": next(responses[payload["messages"][-1]["content"]])}}]}

    client = SimpleNamespace(inference=inference, inference_with_record=None)
    result = sampling.evaluate(client, [question(tasks, ROW), question(tasks, TOOLUSE_ROW)], n=4, concurrency=2)

    # The first question scores 2 of 4, the second 4 of 4.
    assert result["avg_at_n"] == pytest.approx(0.75)
    assert (result["n"], result["questions"]) == (4, 2)
    # Reef's chat capture serves one choice per request, so no request asks for more.
    assert len(asked) == 8
    assert all("n" not in payload for payload in asked)
    assert all(payload["temperature"] == 0.6 and payload["top_p"] == 0.95 for payload in asked)


@pytest.mark.unit
def test_a_step_ends_when_its_job_ended_and_the_engines_serve_its_snapshot(sampling, monkeypatch) -> None:
    """A job commits its submission, its checkpoint and its end, and the engines load the checkpoint after that.

    The next grid must wait for the load: before it, Reef answers 503, and the grid would not be on-policy.
    """

    def status(commit_number: int, finished_jobs: int, served: str, active: str) -> bytes:
        block = {
            "commit_number": commit_number,
            "finished_jobs": finished_jobs,
            "served_artifact_id": served,
            "artifacts": {"weights": {"active": active, "training_start": active}},
        }
        return json.dumps({"scenarios": {sampling.SCENARIO: block}}).encode()

    bodies = iter(
        [
            status(1, 0, "base", "base"),  # the job is submitted
            status(2, 0, "base", "step-1"),  # its checkpoint is committed and activated
            status(3, 1, "base", "step-1"),  # the job ended; the engines still load the checkpoint
            status(3, 1, "step-1", "step-1"),  # the engines serve it
        ]
    )
    reads = []

    def urlopen(request, timeout):
        reads.append(request.full_url)
        return io.BytesIO(next(bodies))

    monkeypatch.setattr(sampling.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sampling.time, "sleep", lambda seconds: None)

    assert sampling.wait_for_training(1, timeout_s=60) == 1
    assert reads == [f"{sampling.SERVICE_URL}/reef/status"] * 4


@pytest.mark.unit
def test_a_step_whose_job_failed_stops_the_stage(sampling, monkeypatch) -> None:
    """A failed job also counts as finished, but it publishes no weights: the step did not train."""
    block = {
        "commit_number": 3,
        "finished_jobs": 1,
        "served_artifact_id": "base",
        "artifacts": {"weights": {"active": "base", "training_start": "base"}},
        "last_training_commit": {
            "commit_number": 3,
            "metrics": {"training_job": {"job_id": "job-1", "event": "failed", "error": "checkpoint storage is full"}},
        },
    }
    body = json.dumps({"scenarios": {sampling.SCENARIO: block}}).encode()
    monkeypatch.setattr(sampling.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(body))

    # The run starts on such a scenario; its first step stops.
    assert sampling.wait_for_training(0, timeout_s=60) == 1
    with pytest.raises(RuntimeError, match=r"training job 1 of scenario .* failed: checkpoint storage is full"):
        sampling.wait_for_training(1, timeout_s=60)
