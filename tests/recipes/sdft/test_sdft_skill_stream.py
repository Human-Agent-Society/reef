"""The skill-stream example: the stages' shared rules (training order, the two scorers) and the stream plan."""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.config_helpers import offline_pipeline
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, TOKEN, ServedReef
from tests.support.running_rounds import RunningRounds

from reef.core.http.auth import ClientCredential, client_token_for
from reef.core.reports.teacher_context import TeacherContextReport
from reef.samples.distill import DemonstrationSamples
from reef.train.jobs.distill import DistillJobData

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "recipes" / "sdft" / "examples" / "skill_stream"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def skills():
    """``skills.py`` as the stage container runs it; both stage tasks ship the same file."""
    tooluse = EXAMPLE / "harbor" / "tooluse" / "environment" / "skills.py"
    science = EXAMPLE / "harbor" / "science" / "environment" / "skills.py"
    assert tooluse.read_bytes() == science.read_bytes()
    return _load("skills", tooluse)


def test_wave_schedule_covers_each_epoch_once_and_drops_only_the_tail(skills) -> None:
    schedule = skills.wave_schedule(2674, 2, 32, 42)

    assert len(schedule) == 167
    assert all(len(step) == 32 for step in schedule)
    flat = [index for step in schedule for index in step]
    # Steps run across the epoch boundary; the first 2674 prompts are one shuffle of the epoch.
    assert sorted(flat[:2674]) == list(range(2674))
    assert len(set(flat[2674:])) == 167 * 32 - 2674
    # The order is fixed by the seed and differs between epochs and seeds.
    assert schedule == skills.wave_schedule(2674, 2, 32, 42)
    assert flat[:32] != flat[2674 : 2674 + 32]
    assert skills.wave_schedule(2674, 2, 32, 7) != schedule
    # Tool Use: 4046 prompts, 252 steps at 32 per step over two epochs (28 prompts dropped).
    assert len(skills.wave_schedule(4046, 2, 32, 42)) == 252


def test_science_answer_rule_follows_the_reference_scorer(skills) -> None:
    text = "<reasoning>\nsome steps\n</reasoning>\n<answer>\nB\n</answer>"
    assert skills.extract_answer(text) == "B"
    # The last tag wins, and text without a tag is scored as is.
    assert skills.extract_answer("<answer>A</answer> ... <answer> C </answer>") == "C"
    assert skills.extract_answer("D") == "D"
    assert skills.is_correct("science", text, "B")
    assert not skills.is_correct("science", text, "A")


def test_tooluse_rule_follows_the_reference_scorer(skills) -> None:
    gold = [{"Action": "getWeather", "Action_Input": '{"city": "Boston", "unit": "F"}'}]
    response = (
        "Thought: I need the weather.\nAction: getWeather\n"
        'Action Input: {"city": "Boston"}\nObservation: ...\nAction Input: {"unit": "F"}'
    )
    assert skills.tool_call(response) == ({"getWeather": 1}, {"city": "Boston", "unit": "F"})
    assert skills.is_correct("tooluse", response, gold)
    # The action multiset and the merged inputs must both match; a malformed
    # JSON block is skipped rather than failing the whole response.
    assert not skills.is_correct("tooluse", response + "\nAction: getWeather", gold)
    assert not skills.is_correct("tooluse", 'Action: getWeather\nAction Input: {"city": "Boston"}', gold)
    assert skills.is_correct("tooluse", response + "\nAction Input: {not json}", gold)


def test_training_examples_and_evaluation_windows_follow_the_reference(skills) -> None:
    assert skills.TASKS == ("tooluse", "science")
    assert skills.EVAL_MAX_TOKENS == {"tooluse": 1024, "science": 2048}
    with pytest.raises(ValueError, match="unknown task"):
        skills.load_split("medical", "train")


@pytest.mark.unit
def test_the_recipe_file_names_the_sdft_algorithm_and_its_stages(monkeypatch) -> None:
    monkeypatch.setenv("SDFT_MODEL_PATH", "/models/qwen2.5-7b-instruct")
    monkeypatch.setenv("SDFT_LR_DECAY_ITERS", "252")
    # The stack binds every address, so it needs a token to start.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    pipeline = offline_pipeline(EXAMPLE / "serve.yaml")

    assert pipeline.recipe.report_type is TeacherContextReport
    classic = pipeline.pipeline.classic_recipe
    assert isinstance(classic.samples, DemonstrationSamples)
    assert isinstance(classic.jobs, DistillJobData)
    assert classic.samples.max_teacher_tokens == 8192
    # On-policy: a sample of an artifact that no longer serves does not train.
    assert pipeline.recipe.max_artifact_lag == 0
    # Every sample kind gets the job parameters: Slime's built-in sdft algorithm with its options.
    parameters = pipeline.pipeline.context.job_parameters
    assert set(parameters) == {"trajectory", "task"}
    assert parameters["trajectory"]["objective"] == "sdft"
    assert parameters["trajectory"]["algorithm_options"] == {
        "teacher": "self",
        "divergence": "forward",
        "importance-sampling-cap": "2.0",
        "skip-response-tokens": "3",
        "teacher-update-rate": "0",
    }


@pytest.mark.integration
def test_the_stage_counts_the_training_steps_with_a_client_token(
    skills, reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage waits for a commit of the scenario. The commit comes here from a round of the ``sdpo`` recipe."""
    monkeypatch.setattr(skills, "SERVICE_URL", f"http://127.0.0.1:{reef.served.port}")
    monkeypatch.setattr(skills, "SCENARIO", "s")
    monkeypatch.setattr(skills, "TOKEN", client_token_for(TOKEN, ClientCredential("s", int(time.time()) + 600)))
    monkeypatch.setattr(skills, "time", SimpleNamespace(time=time.time, sleep=lambda _: time.sleep(0.05)))
    with RunningRounds(tmp_path, reef, "sdpo", {"groups_per_step": 1, "rollouts_per_group": 2}):
        before = skills.wait_for_training(0, 60)
        serving = reef.dispatcher.lifecycle.registry.require("s").artifact_catalog.artifacts()[0]["artifact_id"]
        for rollout in range(2):
            called = inference(
                f"i{rollout}", scenario="s", messages=[{"role": "user", "content": "?"}], response=REPLY
            )
            reef.dispatcher.records.accept_record(replace(called, artifact_id=serving))
            metadata = {"step": 1, "group": 0, "rollout": rollout, "teacher_context": ""}
            graded = report(f"r{rollout}", f"i{rollout}", scenario="s", score=float(rollout), metadata=metadata)
            reef.dispatcher.records.accept_record(graded)
        after = skills.wait_for_training(before + 1, 60)
    assert after >= before + 1
    # The scenario can commit between two reads, and the count never falls.
    counts = [skills.training_step_count(), skills.training_step_count(after), skills.training_step_count()]
    assert after <= counts[0] <= counts[1] <= counts[2]
    monkeypatch.setattr(skills, "SCENARIO", "other")
    assert skills.training_step_count() == skills.SERVICE_GONE
