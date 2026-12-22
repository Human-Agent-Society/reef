"""A synthetic GEPA search, whose scores and reflections follow from the texts alone, and its run by the built-in method.

A harness with the rules ``text`` answers a problem with a token that encodes both (``output_for``), about two in five
tokens are right (``score_of``), and the reflection model rewrites the rules from a digest of its prompt
(``reflect``). So every draw of a search shows in its texts: two searches with the same texts drew the same parents and
minibatches. ``run_method`` runs the built-in method ``gepa`` on it, job by job on the real backend with a fake pi
binary. ``test_gepa_fidelity`` compares that run with upstream GEPA, and ``test_gepa_rounds`` with the recipe directory.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

from tests.support.harness_jobs import COMPONENT, TreeArtifacts, build_harness_backend, harness_recipe, rebuilt_recipe
from tests.support.harness_service import backend_step
from tests.support.trajectories import recorded_trajectory

from reef.evaluation.harness.policy import ComparePolicy
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import HarnessTree
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.methods.gepa.algorithm import ARCHIVE_FILE, GEPA, GEPASettings, archive_for_job
from reef.train.harness_backend.methods.gepa.archive import Archive
from reef.train.harness_backend.methods.gepa.feedback import Feedback
from reef.train.harness_backend.state import HarnessState

TRAIN = [{"input": f"train problem {i}", "answer": "### 1"} for i in range(45)]
VAL = [{"input": f"validation problem {i}", "answer": "### 1"} for i in range(45)]
SEED_TEXT = "Answer the question."

#: A fake pi that answers a problem as ``output_for`` does, from the rules the tree holds. Rendering ends the rules
#: file with a newline, which the tree's text does not have.
PI_FAKE = (
    f"#!{sys.executable}\n"
    """\
import hashlib, json, os, sys
from pathlib import Path

prompt = sys.argv[sys.argv.index("-p") + 1]
rules = (Path(sys.argv[sys.argv.index("-e") + 1]) / "rules.md").read_text().removesuffix("\\n")
token = hashlib.sha256(f"{rules}|{prompt}".encode()).hexdigest()[:8]
sessions = Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
sessions.mkdir(parents=True, exist_ok=True)
event = {"type": "message", "role": "assistant", "content": f"work... ### {token}"}
(sessions / "session.jsonl").write_text(json.dumps(event) + "\\n")
"""
)


def output_for(text: str, task: str) -> str:
    """What a composition answers: a token that encodes (text, task)."""
    return f"work... ### {hashlib.sha256(f'{text}|{task}'.encode()).hexdigest()[:8]}"


def score_of(output: str) -> float:
    """About two in five answers are right, decided by the token alone."""
    token = output.rsplit("### ", 1)[-1]
    return 1.0 if int(token, 16) % 5 < 2 else 0.0


def feedback(task: str, output: str, score: float) -> str:
    return "correct" if score >= 1.0 else f"wrong for {task}"


class ReefFeedback(Feedback):
    def feedback(self, task: str, output: str, score: float) -> str:
        return feedback(task, output, score)


def reflect(prompt: str) -> str:
    """A reflection model that rewrites deterministically from what it was shown."""
    return f"```\nrules v{hashlib.sha256(prompt.encode()).hexdigest()[:10]}\n```"


class Reflector(ModelBinding):
    def chat(self, messages, **params):
        return reflect(messages[0]["content"])


def run_method(tmp_path: Path, iterations: int) -> tuple[Archive, dict[int, dict[str, Any]]]:
    """``iterations`` steps on the backend, and the plan the driver drew for each iteration.

    Before each step the driver draws the iteration's plan from the committed
    archive and the history, as the AIME driver does, and sends the planned
    training problems as the served tree's traffic; the method draws the same
    plan in the step.
    """
    binary = tmp_path / "token-pi"
    binary.write_text(PI_FAKE)
    binary.chmod(0o755)
    settings = GEPASettings(
        minibatch_size=3,
        seed=0,
        skip_perfect_score=True,
        perfect_score=1.0,
        components=("rules",),
        trainset_size=len(TRAIN),
    )
    validation = tuple(example["input"] for example in VAL)
    recipe, live = harness_recipe(
        tmp_path,
        GEPA(settings, ReefFeedback()),
        seed=HarnessTree({"rules.md": SEED_TEXT}),
        score=lambda task, result: score_of(result.trajectory[-1]["content"]),
        tasks=validation,
        binary=str(binary),
    )
    recipe, live = rebuilt_recipe(recipe, live, models={"reflection": Reflector("http://model.test", "reflection")})
    artifacts = TreeArtifacts(recipe.seed)
    backend = build_harness_backend(recipe, live, "fidelity", artifacts)
    policy = ComparePolicy(backend, statistic="mean")

    def committed_archive(state: dict[str, Any], text: str) -> Archive:
        archive = HarnessState.from_json(state).method_files.get(ARCHIVE_FILE)
        return archive_for_job(
            archive, backend.history, validation, {"rules.md": text}, repeats=recipe.evaluation_settings.repeats
        )

    state = dict(HarnessState().to_json())
    plans: dict[int, dict[str, Any]] = {}
    try:
        for step in range(1, iterations + 1):
            text = artifacts.head(COMPONENT).files["rules.md"]
            plan = committed_archive(state, text).plan(len(TRAIN), len(VAL), 3)
            plans[plan["iteration"]] = plan
            samples = tuple(
                recorded_trajectory(
                    f"r{step}-{index}",
                    {
                        "messages": [{"role": "user", "content": TRAIN[index]["input"]}],
                        "response": {
                            "message": {"role": "assistant", "content": output_for(text, TRAIN[index]["input"])}
                        },
                    },
                    score_of(output_for(text, TRAIN[index]["input"])),
                )
                for index in plan["minibatch"]
            )
            result = backend_step(backend, JobData(f"fidelity:{step}", samples), state, policy)
            if result.artifact is not None:
                # What the committer does with a selected candidate: it becomes the head snapshot.
                artifacts.publish(f"r{step}", HarnessTree.read(result.artifact.local_path))
                backend.discard_kept_tree()
            state = dict(result.state)
        # The last step's validation folds in as the next step would fold it.
        return committed_archive(state, artifacts.head(COMPONENT).files["rules.md"]), plans
    finally:
        backend.close()
