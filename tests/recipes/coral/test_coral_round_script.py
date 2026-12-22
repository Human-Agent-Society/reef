"""The round script of the CORAL recipe directory, run as Reef runs it, against a Reef app with a stub trainer.

The script groups the graded attempts by their parent commit and registers complete groups, each attempt with all its
calls. The first test checks that its job holds the comparison sets of the job that the example's
recipe file makes (``recipes/beta/coral/examples/coral_demo/recipe.yaml``, ``CoralRecipe``) on the same records.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import offline_pipeline
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round

from reef.control.operations.recipe_rounds import scenario_rounds
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward

REPO_ROOT = Path(__file__).resolve().parents[3]
CORAL = REPO_ROOT / "recipes" / "beta" / "coral"
RECIPE = CORAL / "recipe"
EXAMPLE = CORAL / "examples" / "coral_demo"


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


def comparison_sets(samples) -> set[frozenset[tuple[str, float]]]:
    """The comparison sets of ``samples``: each the last replies and rewards of the samples of one group. Each reply
    names its attempt."""
    groups: dict[str | None, set[tuple[str, float]]] = {}
    for sample in samples:
        reply = sample.trajectory["steps"][-1]["message"]
        groups.setdefault(sample.group_id, set()).add((reply, trajectory_reward(sample)))
    return {frozenset(members) for members in groups.values()}


def accept_attempt(reef: ServedReef, commit: str, parent: str | None, score: float, version: str = "v1") -> None:
    """One graded attempt of ``commit`` from ``parent`` of two calls that ``version`` served."""
    for turn in range(2):
        messages = [{"role": "user", "content": f"Work on {commit}, turn {turn}."}]
        called = inference(f"i-{commit}-{turn}", scenario="s", messages=messages, response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
    coral = {"commit_hash": commit, **({} if parent is None else {"parent_hash": parent})}
    reef.dispatcher.records.accept_record(
        report(f"r-{commit}", f"i-{commit}-0", f"i-{commit}-1", scenario="s", score=score, metadata={"coral": coral})
    )


@pytest.mark.integration
def test_a_round_trains_the_comparison_sets_that_the_recipe_file_of_the_example_trains(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CORAL_TTT_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    reference = offline_pipeline(EXAMPLE / "serve.yaml", EXAMPLE / "recipe.yaml")
    # Two root attempts, then two attempts from the first; one attempt of another parent stays alone.
    for commit, parent, score in (
        ("a", None, 0.2),
        ("b", None, 0.8),
        ("c", "a", 0.5),
        ("x", "q", 0.1),
        ("d", "a", 0.6),
    ):
        receipt = reference.call(
            [{"role": "user", "content": f"Work on {commit}."}], f"Done {commit}.", artifact_id="v1"
        )
        coral = {"commit_hash": commit, **({} if parent is None else {"parent_hash": parent})}
        reference.report([receipt], score=score, metadata={"coral": coral})
    job = reference.next_job()
    assert job is not None

    for record in reference.records.values():
        reef.dispatcher.records.accept_record(replace(record, scenario="s"))
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 4})
    made = reef.wait_for_job()
    assert comparison_sets(made.samples) == comparison_sets(job.data.samples)
    assert len(comparison_sets(made.samples)) == 2


@pytest.mark.integration
def test_a_group_of_two_versions_never_trains_and_the_round_waits(reef: ServedReef, tmp_path: Path) -> None:
    accept_attempt(reef, "a", None, 0.1)
    accept_attempt(reef, "b", None, 0.9, version="v2")
    accept_attempt(reef, "c", "a", 0.3)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 2})

    # The root group spans v1 and v2; the group of a has one attempt, and one more completes it: no job, and the round
    # waits for 1 report.
    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches


@pytest.mark.integration
def test_a_round_waits_for_the_fewest_reports_that_can_complete_the_job(reef: ServedReef, tmp_path: Path) -> None:
    for commit, score in (("a", 0.1), ("b", 0.9), ("c", 0.5)):
        accept_attempt(reef, commit, None, score)
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 4})

    # One complete root group of 2, and an open one of 1: one more root attempt completes it, and the job.
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 1
    assert not reef.batches


@pytest.mark.integration
def test_a_group_whose_earlier_call_ran_on_another_version_never_trains(reef: ServedReef, tmp_path: Path) -> None:
    # Attempt a references only its last call, which follows a call of v0: its multi-turn sample would hold both.
    first = [{"role": "user", "content": "Work on a."}]
    reef.dispatcher.records.accept_record(
        replace(inference("i-a0", scenario="s", messages=first, response=REPLY), artifact_id="v0")
    )
    second = [*first, {"role": "assistant", "content": "4"}, {"role": "user", "content": "Go on."}]
    reef.dispatcher.records.accept_record(
        replace(inference("i-a1", scenario="s", messages=second, response=REPLY), artifact_id="v1")
    )
    reef.dispatcher.records.accept_record(
        report("r-a", "i-a1", scenario="s", score=0.1, metadata={"coral": {"commit_hash": "a"}})
    )
    accept_attempt(reef, "b", None, 0.9)
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 2})

    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 2
    assert not reef.batches


@pytest.mark.integration
def test_sizes_that_one_set_cannot_hold_fail_before_a_report_is_read(reef: ServedReef, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="at most 1000"):
        run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 999})


@pytest.mark.integration
@pytest.mark.parametrize(("most_calls", "trained"), [(4, [0.1, 0.9]), (7, [0.1, 0.9]), (8, [0.1, 0.2, 0.8, 0.9])])
def test_a_job_ends_before_the_group_whose_calls_one_set_cannot_hold(
    reef: ServedReef, tmp_path: Path, most_calls: int, trained: list[float]
) -> None:
    # Each group has four calls. The recipe with a smaller limit stands for groups of thousands of calls.
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe)
    script = recipe / "src" / "run.py"
    script.write_text(script.read_text().replace("SET_CALLS = 10_000", f"SET_CALLS = {most_calls}"))
    for commit, parent, score in (("a", "p", 0.1), ("b", "p", 0.9), ("c", "q", 0.2), ("d", "q", 0.8)):
        accept_attempt(reef, commit, parent, score)
    run_id = run_round(tmp_path, reef, recipe, {"group_size": 2, "job_samples": 4})

    assert sorted(trajectory_reward(sample) for sample in reef.wait_for_job().samples) == trained
    # The next round reads the group that is left.
    last = reef.dispatcher.lifecycle.registry.require("s").records.read_for_audit(
        "s", "r-b" if len(trained) == 2 else "r-d"
    )
    with reef.dispatcher.lifecycle.registry.lock_for("s"):
        through = scenario_rounds(reef.dispatcher, "s", run_id).read_state("state", "through")
    assert last is not None and through == last.sequence


@pytest.mark.integration
def test_a_group_whose_calls_no_set_can_hold_never_trains(reef: ServedReef, tmp_path: Path) -> None:
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe)
    script = recipe / "src" / "run.py"
    script.write_text(script.read_text().replace("SET_CALLS = 10_000", "SET_CALLS = 3"))
    accept_attempt(reef, "a", None, 0.1)
    accept_attempt(reef, "b", None, 0.9)
    run_id = run_round(tmp_path, reef, recipe, {"group_size": 2, "job_samples": 2})
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 2
    assert not reef.batches


@pytest.mark.integration
def test_an_attempt_of_several_calls_is_one_sample(reef: ServedReef, tmp_path: Path) -> None:
    accept_attempt(reef, "a", None, 0.1)
    accept_attempt(reef, "b", None, 0.9)
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 2})

    job = reef.wait_for_job()
    assert len(job.samples) == 2 and len({sample.group_id for sample in job.samples}) == 1
    assert sorted(trajectory_reward(sample) for sample in job.samples) == [0.1, 0.9]
    # Each reply of an attempt trains.
    for sample in job.samples:
        replies = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
        assert [step.get("is_copied_context", False) for step in replies] == [False, False]


@pytest.mark.integration
def test_an_attempt_trains_each_call_of_its_conversations_once(reef: ServedReef, tmp_path: Path) -> None:
    first = [{"role": "user", "content": "Work on a."}]
    answered = [*first, {"role": "assistant", "content": "It is 4."}]
    # Two calls continue the first one: a branch of the conversation each.
    second, third = ([*answered, {"role": "user", "content": text}] for text in ("Go on.", "Try again."))
    for name, messages in (("i-a0", first), ("i-a1", second), ("i-a2", third)):
        called = inference(name, scenario="s", messages=messages, response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    for commit, references in (("a", ("i-a1",)), ("b", ("i-a1", "i-a2"))):
        metadata = {"coral": {"commit_hash": commit}}
        reef.dispatcher.records.accept_record(
            report(f"r-{commit}", *references, scenario="s", score=0.5, metadata=metadata)
        )
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 2})

    calls = {
        tuple(record["agent_record_id"] for record in sample.metadata["records"])
        for sample in reef.wait_for_job().samples
    }
    assert calls == {("i-a0", "i-a1"), ("i-a0", "i-a1", "i-a2")}


@pytest.mark.integration
@pytest.mark.parametrize(
    "parameters",
    [
        ({"type": "object"}, {"type": "object", "required": ["path"]}),
        # Equal in Python, and not as JSON text, as register_set compares them.
        ({"type": "boolean", "default": True}, {"type": "boolean", "default": 1}),
    ],
)
def test_an_attempt_whose_calls_have_different_tools_is_left_and_its_group_takes_the_next_sibling(
    reef: ServedReef, tmp_path: Path, parameters: tuple[dict, dict]
) -> None:
    accept_attempt(reef, "a", None, 0.1)
    for name, schema in zip(("i-x0", "i-x1"), parameters, strict=True):
        messages = [{"role": "user", "content": f"Work on x in {name}."}]
        tools = [{"type": "function", "function": {"name": "read", "parameters": schema}}]
        called = inference(name, scenario="s", messages=messages, tools=tools, response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    reef.dispatcher.records.accept_record(
        report("r-x", "i-x0", "i-x1", scenario="s", score=0.5, metadata={"coral": {"commit_hash": "x"}})
    )
    accept_attempt(reef, "b", None, 0.9)
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 2})

    job = reef.wait_for_job()
    assert sorted(trajectory_reward(sample) for sample in job.samples) == [0.1, 0.9]


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_sizes_are_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "coral",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("tttd",)
    recipe = yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())["recipe"]
    assert manifest.config["group_size"] == recipe["samples"]["group-size"]
    assert manifest.config["job_samples"] == recipe["jobs"]["job-samples"]
