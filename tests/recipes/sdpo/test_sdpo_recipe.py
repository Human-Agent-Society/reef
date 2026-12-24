"""The SDPO recipe directory: what a round trains of one step's grid of reports, without a GPU.

The recipe's script picks a complete step and writes each attempt's teacher request itself. These tests run the script
as Reef runs a round, and check the teacher requests and weights of its job. They also check that the recipe's config
fits the one of the SciKnowEval example (``recipes/sdpo/examples/sciknoweval/config.json``).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import ServedReef, current_resume, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
SDPO = REPO_ROOT / "recipes" / "sdpo"
RECIPE = SDPO / "recipe"
EXAMPLE = SDPO / "examples" / "sciknoweval"


def attempt(
    reef: ServedReef, group: int, rollout: int, reply: str, score: float, *, feedback: str = "", question: str = ""
) -> None:
    """One attempt of step 0 with its report. ``question`` is the text of the group's question by default."""
    name = f"{group}-{rollout}-{reply}"
    messages = [
        {"role": "system", "content": "Answer."},
        {"role": "user", "content": question or f"Question {group}?"},
    ]
    response = {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
    called = inference(f"i{name}", scenario="s", messages=messages, response=response)
    reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    metadata = {"step": 0, "group": group, "rollout": rollout, "teacher_context": feedback}
    reef.dispatcher.records.accept_record(report(f"r{name}", f"i{name}", scenario="s", score=score, metadata=metadata))


def trained(reef: ServedReef) -> dict[str, tuple[str, float]]:
    """The last message that the teacher of each sample of the job reads, and the sample's weight, by its reply."""
    return {
        sample.trajectory["steps"][-1]["message"]: (
            sample.metadata["teacher"]["messages"][-1]["content"],
            sample.training["distill_sample_weight"],
        )
        for sample in reef.wait_for_job().samples
    }


@pytest.mark.integration
def test_the_teacher_of_an_attempt_reads_the_first_correct_sibling(reef: ServedReef, tmp_path: Path) -> None:
    # Question 0: the second attempt is correct, and its <think> block is not part of the demonstration. Question 1:
    # no attempt is.
    for rollout, (reply, score) in enumerate((("A", 0.0), ("<think>so B</think>\nB", 1.0), ("C", 0.0))):
        attempt(reef, 0, rollout, reply, score)
    for rollout, reply in enumerate(("D", "E", "F")):
        attempt(reef, 1, rollout, reply, 0.0)
    config = {"groups_per_step": 2, "rollouts_per_group": 3, "max_teacher_prompt_tokens": 64, "max_teacher_tokens": 96}
    run_round(tmp_path, reef, "sdpo", config)

    demonstrated = "Question 0?\nCorrect solution:\n\nB\n\nCorrectly solve the original question."
    # An attempt whose teacher reads nothing more than the student stays in the step, with the weight 0.
    assert trained(reef) == {
        "A": (demonstrated, 1.0),
        "<think>so B</think>\nB": ("Question 0?", 0.0),
        "C": (demonstrated, 1.0),
        "D": ("Question 1?", 0.0),
        "E": ("Question 1?", 0.0),
        "F": ("Question 1?", 0.0),
    }
    for sample in reef.wait_for_job().samples:
        teacher = sample.metadata["teacher"]
        assert (teacher["max_prompt_tokens"], teacher["max_tokens"]) == (64, 96)
        assert teacher["messages"][0] == {"role": "system", "content": "Answer."}


@pytest.mark.integration
def test_an_attempt_reads_its_own_success_only_when_allowed(reef: ServedReef, tmp_path: Path) -> None:
    attempt(reef, 0, 0, "A", 1.0)
    attempt(reef, 0, 1, "B", 0.0)
    config = {"groups_per_step": 1, "rollouts_per_group": 2, "allow_own_success_as_demonstration": True}
    run_round(tmp_path, reef, "sdpo", config)
    made = trained(reef)
    assert [weight for _, weight in made.values()] == [1.0, 1.0]
    assert "Correct solution:\n\nA" in made["A"][0]


@pytest.mark.integration
def test_the_first_report_of_a_place_counts(reef: ServedReef, tmp_path: Path) -> None:
    attempt(reef, 0, 0, "A", 0.0)
    attempt(reef, 0, 0, "retry", 1.0)
    attempt(reef, 0, 1, "B", 0.0)
    run_round(tmp_path, reef, "sdpo", {"groups_per_step": 1, "rollouts_per_group": 2})
    assert {reply: weight for reply, (_, weight) in trained(reef).items()} == {"A": 0.0, "B": 0.0}


@pytest.mark.integration
def test_attempts_at_different_questions_in_one_group_never_train(reef: ServedReef, tmp_path: Path) -> None:
    attempt(reef, 0, 0, "A", 1.0)
    attempt(reef, 0, 1, "B", 0.0, question="Another question?")
    run_id = run_round(tmp_path, reef, "sdpo", {"groups_per_step": 1, "rollouts_per_group": 2})
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 2
    assert not reef.batches


@pytest.mark.integration
@pytest.mark.parametrize("include_feedback", [False, True])
def test_the_teacher_reads_the_environment_s_feedback_only_when_enabled(
    reef: ServedReef, tmp_path: Path, include_feedback: bool
) -> None:
    # Question 0 has no correct attempt. In question 1, the correct sibling comes before the feedback.
    attempt(reef, 0, 0, "A", 0.0, feedback="An argument is missing.")
    attempt(reef, 0, 1, "B", 0.0)
    attempt(reef, 1, 0, "C", 1.0)
    attempt(reef, 1, 1, "D", 0.0, feedback="An argument is missing.")
    config = {"groups_per_step": 2, "rollouts_per_group": 2, "include_environment_feedback": include_feedback}
    run_round(tmp_path, reef, "sdpo", config)
    made = trained(reef)
    assert {reply: weight for reply, (_, weight) in made.items()} == {
        "A": float(include_feedback),
        "B": 0.0,
        "C": 0.0,
        "D": 1.0,
    }
    assert ("An argument is missing." in made["A"][0]) == include_feedback
    assert "An argument is missing." not in made["D"][0]


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_takes_the_config_of_the_example() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "sdpo",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("sdpo",)
    assert 'reef-client>=0.16"' in (RECIPE / "environment" / "Dockerfile").read_text()
    config = manifest.config
    # The example keeps the recipe's grid and windows, which are those of the paper's run.
    assert (config["groups_per_step"], config["rollouts_per_group"]) == (32, 8)
    assert (config["max_teacher_prompt_tokens"], config["max_teacher_tokens"]) == (10240, 18944)
    assert (config["success_reward_threshold"], config["include_environment_feedback"]) == (0.5, False)
    example = json.loads((EXAMPLE / "config.json").read_text())
    assert set(example) == {"job_parameters"} and set(example["job_parameters"]) == {"options"}
    # One job is one optimizer step of the example's batch.
    assert example["job_parameters"]["options"]["global-batch-size"] == 32 * 8
    # Without algorithm_options, a job gets the sdpo algorithm's defaults: the options of the paper's run.
    assert config["job_parameters"] == {}
    settings = SdpoSettings()
    assert (settings.teacher, settings.divergence, settings.jsd_beta) == ("self", "jsd", 0.5)
    assert (settings.top_k, settings.top_k_source, settings.top_k_distribution) == (100, "student", "tail")
    assert (settings.importance_sampling_level, settings.importance_sampling_cap) == ("token", 2.0)
    assert settings.teacher_update_rate == 0.05
