"""The round script of the SAO recipe directory, run as Reef runs it, against a Reef app with a stub trainer.

The script takes the next scored rollouts that are not stale and registers the last call of each. The first test
checks that its job holds the samples of the job that Reef's built-in SAO classes make
(``tests/control/recipe/data/sao.recipe.yaml``) on the same records.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import offline_pipeline
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward

REPO_ROOT = Path(__file__).resolve().parents[3]
SAO = REPO_ROOT / "recipes" / "sao"
RECIPE = SAO / "recipe"
EXAMPLE = SAO / "examples" / "imo_answerbench"
BUILT_IN = REPO_ROOT / "tests" / "control" / "recipe" / "data" / "sao.recipe.yaml"


def rollouts(samples) -> list[tuple[str, float]]:
    """The reply and the reward of each sample, sorted."""
    return sorted((sample.trajectory["steps"][-1]["message"], trajectory_reward(sample)) for sample in samples)


def accept_rollout(reef: ServedReef, name: str, score: object, version: str, response: dict = REPLY) -> None:
    """One rollout ``name`` that ``version`` served with ``response``, reported with ``score``."""
    messages = [{"role": "user", "content": f"Problem {name}?"}]
    called = inference(f"i-{name}", scenario="s", messages=messages, response=response)
    reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
    reef.dispatcher.records.accept_record(report(f"r-{name}", f"i-{name}", scenario="s", score=score))


@pytest.mark.integration
def test_a_round_trains_the_samples_that_the_built_in_classes_train(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REEF_TOKEN", "token")
    monkeypatch.setenv("SAO_RECIPE_API_URL", "http://172.17.0.1:8900")
    recipe = yaml.safe_load(BUILT_IN.read_text())
    recipe["recipe"]["jobs"]["job-samples"] = 3
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    reference = offline_pipeline(EXAMPLE / "serve.yaml", path)
    for index, score in enumerate((1.0, 0.0, 0.5)):
        receipt = reference.call(
            [{"role": "user", "content": f"Problem {index}?"}], f"Answer {index}.", artifact_id="v1"
        )
        reference.report([receipt], score=score)
    job = reference.next_job()
    assert job is not None

    for record in reference.records.values():
        reef.dispatcher.records.accept_record(replace(record, scenario="s"))
    run_round(tmp_path, reef, "sao", {"job_samples": 3}, serving_artifact="v1")
    made = reef.wait_for_job()
    assert rollouts(made.samples) == rollouts(job.data.samples)
    # The time of each rollout's call, from which sao reports how long a rollout waited.
    times = [{sample.training["rollout_created_at"] for sample in data} for data in (made.samples, job.data.samples)]
    assert times[0] == times[1] and None not in times[0]
    assert len(made.samples) == 3


@pytest.mark.integration
def test_a_stale_rollout_or_one_without_a_score_does_not_train(reef: ServedReef, tmp_path: Path) -> None:
    accept_rollout(reef, "old", 1.0, "v0")
    accept_rollout(reef, "unscored", None, "v1")
    accept_rollout(reef, "a", 1.0, "v1")
    accept_rollout(reef, "b", 0.0, "v1")
    run_round(tmp_path, reef, "sao", {"job_samples": 2, "max_artifact_lag": 0}, serving_artifact="v1")

    # v0 is not among the versions that served: its rollout is stale.
    job = reef.wait_for_job()
    assert sorted(trajectory_reward(sample) for sample in job.samples) == [0.0, 1.0]


@pytest.mark.integration
def test_a_rollout_at_its_token_limit_takes_no_place_in_a_job(reef: ServedReef, tmp_path: Path) -> None:
    truncated = {"choices": [{**REPLY["choices"][0], "finish_reason": "length"}]}
    accept_rollout(reef, "cut", 0.0, "v1", truncated)
    accept_rollout(reef, "whole", 1.0, "v1")
    # A job of the truncated rollout alone has nothing to train, and fails.
    run_round(tmp_path, reef, "sao", {"job_samples": 1}, serving_artifact="v1")

    assert [trajectory_reward(sample) for sample in reef.wait_for_job().samples] == [1.0]


@pytest.mark.integration
def test_each_scored_turn_of_one_conversation_trains_its_own_reply(reef: ServedReef, tmp_path: Path) -> None:
    messages: list[dict] = []
    for turn, score in enumerate((0.5, -1.0)):
        messages = [*messages, {"role": "user", "content": f"Week {turn}?"}]
        reply = {"role": "assistant", "content": f"Decision {turn}."}
        response = {"choices": [{"message": reply, "finish_reason": "stop"}]}
        called = inference(f"i{turn}", scenario="s", messages=messages, response=response)
        reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
        reef.dispatcher.records.accept_record(report(f"r{turn}", f"i{turn}", scenario="s", score=score))
        messages = [*messages, reply]
    accept_rollout(reef, "a", 1.0, "v1")
    # One score of two conversations is not a rollout's.
    reef.dispatcher.records.accept_record(report("r-both", "i1", "i-a", scenario="s", score=1.0))
    accept_rollout(reef, "b", 0.0, "v1")
    run_round(tmp_path, reef, "sao", {"job_samples": 4}, serving_artifact="v1")

    job = reef.wait_for_job()
    trained = [
        (step["message"], trajectory_reward(sample))
        for sample in job.samples
        for step in sample.trajectory["steps"]
        if step["source"] == "agent" and not step.get("is_copied_context")
    ]
    assert sorted(trained) == [("Decision 0.", 0.5), ("Decision 1.", -1.0), ("It is 4.", 0.0), ("It is 4.", 1.0)]


@pytest.mark.integration
def test_a_round_without_enough_rollouts_waits_for_the_missing_ones(reef: ServedReef, tmp_path: Path) -> None:
    accept_rollout(reef, "a", 1.0, "v1")
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "sao", {"job_samples": 3}, serving_artifact="v1")

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (2, last, "report")
    assert not reef.batches


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "sao",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.objectives == ("sao",)
    assert manifest.config == {
        "job_samples": 8,
        "max_artifact_lag": 64,
        "job_parameters": {"algorithm_options": {"length-adaptive-lambda": True}},
    }
