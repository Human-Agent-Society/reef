"""The AIME tasks and feedback of the GEPA recipe directory, on made-up problems: nothing is downloaded, no model runs."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

from reef.control.operations.data_tasks import check_task_directories
from reef.harness.harbor.rollouts import COMMAND_FILE

AIME = Path(__file__).resolve().parents[3] / "recipes" / "gepa" / "examples" / "aime"
RECIPE_SOURCE = AIME.parents[1] / "recipe" / "src"
#: Two problems, one of them twice, as the test split repeats its problems.
PROBLEMS = [
    {"input": "What is 6 * 7?", "answer": "### 42", "additional_context": {"solution": "Multiply."}},
    {"input": "What is 1 + 1?", "answer": "### 2"},
    {"input": "What is 6 * 7?", "answer": "### 42", "additional_context": {"solution": "Multiply."}},
]


def load(name: str, path: Path) -> ModuleType:
    """The program at ``path`` as the module ``name``, which no import path holds."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tasks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory with the task directories of ``PROBLEMS``, from the archive that the converter writes. The tests
    only read it."""
    directory = tmp_path_factory.mktemp("aime")
    load("aime_tasks", AIME / "tasks.py").write_split("train", PROBLEMS, directory / "out")
    with tarfile.open(directory / "out" / "train.tar.gz") as tar:
        tar.extractall(directory / "unpacked", filter="data")
    return directory / "unpacked"


@pytest.fixture(scope="module")
def verifier(tasks: Path) -> ModuleType:
    """The verifier that the converter copied into a task."""
    return load("aime_verify", tasks / "aime-train-000" / "tests" / "verify.py")


def test_each_problem_becomes_one_task_that_harbor_loads(tasks: Path) -> None:
    assert sorted(path.name for path in tasks.iterdir()) == ["aime-train-000", "aime-train-001"]
    check_task_directories(tasks.iterdir())
    first, second = tasks / "aime-train-000", tasks / "aime-train-001"
    assert (first / "instruction.md").read_text() == "What is 6 * 7?"
    assert (second / "tests" / "answer.txt").read_text() == "### 2"
    assert (first / "solution" / "solution.md").read_text() == "Multiply." and not (second / "solution").exists()


@pytest.mark.parametrize(
    ("documents", "reply"),
    [
        (
            [{"steps": [{"source": "user", "message": "### 42"}, {"source": "agent", "message": "It is ### 42."}]}],
            True,
        ),
        ([{"steps": [{"source": "agent", "message": [{"type": "text", "text": "### 42"}]}]}], True),
        ([{"steps": [{"source": "agent", "message": "### 42"}, {"source": "agent", "message": "### 41"}]}], False),
        ([{"steps": [{"source": "agent", "message": "### 42"}, {"source": "agent", "message": ""}]}], True),
        (
            [
                {"steps": [{"source": "agent", "message": "..."}]},
                {"steps": [{"source": "agent", "message": "### 42"}]},
            ],
            True,
        ),
        ([], False),
    ],
)
def test_the_verifier_reads_the_answer_from_the_last_reply(
    verifier: ModuleType, tmp_path: Path, documents: list[dict], reply: bool
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    names = ["trajectory.json", "trajectory.cont-1.json"]
    for index, document in enumerate(documents):
        more = {"continued_trajectory_ref": names[index + 1]} if index + 1 < len(documents) else {}
        (logs / names[index]).write_text(json.dumps({**document, **more}))
    assert ("### 42" in verifier.last_reply(logs)) == reply


@pytest.mark.parametrize(
    ("command", "reward"), [(None, 0), ({"exit_code": None}, 0), ({"exit_code": 0}, 1), ({"exit_code": 1}, 0)]
)
def test_only_a_run_whose_command_ended_without_an_error_scores(
    verifier: ModuleType, tmp_path: Path, command: dict[str, int | None] | None, reward: int
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": "### 42"}]}))
    if command is not None:
        (logs / COMMAND_FILE).write_text(json.dumps({**command, "stdout": "", "stderr": ""}))
    assert verifier.reward_of(logs, "### 42") == reward


@pytest.mark.parametrize(
    ("answer", "reply", "reward"),
    [
        ("### 072", "work\n### 72", 1),
        ("### 72", "### 072", 1),
        ("### 000", "### 0", 1),
        ("### 033", "### 0335", 0),
        ("### 42", "### 420", 0),
        ("### 42", "The answer is 42", 0),
        ("### 42", "### 16\nrethinking...\n### 42", 1),
        ("### 42", "### 42\nrethinking...\n### 16", 0),
        ("### 42", "### 42\n### done", 0),
        ("### 42", "###\n### 42", 1),
        ("### 42", "### 42\n###", 1),
        ("### 42", "#### 42", 1),
        ("### 033", "### 33### 17", 0),
        ("### 17", "### 33### 17", 1),
        ("### 033", "### 33 ### 17", 0),
        ("### 17", "It is ### 17.", 1),
        ("### 17", "**### 17**", 1),
        ("### 17", "### 17 is the answer", 1),
        ("### 17", "### 17.5", 0),
        ("### 1", "### 1/20", 0),
    ],
)
def test_the_verifier_compares_the_integer_after_the_last_marker(
    verifier: ModuleType, tmp_path: Path, answer: str, reply: str, reward: int
) -> None:
    (tmp_path / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": reply}]}))
    (tmp_path / COMMAND_FILE).write_text(json.dumps({"exit_code": 0, "stdout": "", "stderr": ""}))
    assert verifier.reward_of(tmp_path, answer) == reward


def test_the_verifier_refuses_an_expected_answer_that_is_no_integer(verifier: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is no integer"):
        verifier.reward_of(tmp_path, "### 1/2")


def test_the_feedback_has_the_words_of_upstreams_evaluator(tasks: Path) -> None:
    code = """
import json, pathlib, sys
sys.path[:0] = sys.argv[1:3]
from example import Example
from feedback import feedback

print(json.dumps([
    feedback(Example(task.name, task.name, (task / "instruction.md").read_text(), task, "a reply", score))
    for score in (0.0, 1.0)
    for task in sorted(pathlib.Path(sys.argv[3]).iterdir())
]))
"""
    read = subprocess.run(
        [sys.executable, "-B", "-c", code, str(AIME), str(RECIPE_SOURCE), str(tasks)],
        capture_output=True,
        text=True,
    )
    assert read.returncode == 0, read.stderr
    correct = "The generated response is correct. The response include the correct answer '{}'"
    incorrect = (
        "The generated response is incorrect. The correct answer is '{}'. "
        "Ensure that the correct answer is included in the response exactly as it is."
    )
    solution = " Here is some additional context that might be helpful:\nsolution: Multiply."
    assert json.loads(read.stdout) == [
        incorrect.format("### 42") + solution,
        incorrect.format("### 2"),
        correct.format("### 42"),
        correct.format("### 2"),
    ]


def test_the_loader_refuses_splits_whose_content_or_size_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = load("aime_tasks", AIME / "tasks.py")
    rows = {
        "AI-MO/aimo-validation-aime": [{"problem": f"p{n}", "solution": "s", "answer": n} for n in range(90)],
        "MathArena/aime_2025": [{"problem": f"t{n}", "answer": n} for n in range(30)],
    }
    revisions = {}

    def load_dataset(name: str, config: str, split: str, revision: str) -> list[dict]:
        revisions[name] = revision
        return rows[name]

    datasets = ModuleType("datasets")
    datasets.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    with pytest.raises(RuntimeError, match="the content of the AIME splits changed"):
        loader.load_aime_splits()
    assert revisions == {
        "AI-MO/aimo-validation-aime": loader.TRAIN_REVISION,
        "MathArena/aime_2025": loader.TEST_REVISION,
    }
    rows["MathArena/aime_2025"].pop()
    with pytest.raises(RuntimeError, match="the sizes of the AIME splits changed"):
        loader.load_aime_splits()
