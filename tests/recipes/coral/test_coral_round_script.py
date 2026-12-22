"""The round script of the CORAL recipe directory, run as Reef runs it, against a Reef app with a stub trainer.

The script groups the graded attempts by their parent commit and registers complete groups, each attempt with all its
calls.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round, set_plan_sizes

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "beta" / "coral" / "recipe"


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


def trained(samples) -> list[tuple[str | None, float | None, list[str], str]]:
    """What a job trains, in its order: the group, the reward, the calls and the last reply of each of ``samples``."""
    return [
        (
            sample.group_id,
            trajectory_reward(sample),
            [record["agent_record_id"] for record in sample.metadata["records"]],
            sample.trajectory["steps"][-1]["message"],
        )
        for sample in samples
    ]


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


def accept_graded_call(reef: ServedReef, name: str, score: float, coral: dict[str, str] | None) -> None:
    """The call ``i-<name>``, which ``v1`` answered with ``Done <name>.``, and its report ``r-<name>`` with ``coral``
    as ``metadata.coral``, or without metadata."""
    messages = [{"role": "user", "content": f"Work on {name}."}]
    message = {"role": "assistant", "content": f"Done {name}."}
    response = {"choices": [{"message": message, "finish_reason": "stop"}]}
    called = inference(f"i-{name}", scenario="s", messages=messages, response=response)
    reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    metadata = {} if coral is None else {"metadata": {"coral": coral}}
    reef.dispatcher.records.accept_record(report(f"r-{name}", f"i-{name}", scenario="s", score=score, **metadata))


@pytest.mark.integration
def test_a_round_trains_the_complete_sibling_groups_in_their_order(reef: ServedReef, tmp_path: Path) -> None:
    # Two root attempts, then two attempts from the first; one attempt of another parent stays alone.
    for commit, parent, score in (
        ("a", None, 0.2),
        ("b", None, 0.8),
        ("c", "a", 0.5),
        ("x", "q", 0.1),
        ("d", "a", 0.6),
    ):
        accept_graded_call(
            reef, commit, score, {"commit_hash": commit, **({} if parent is None else {"parent_hash": parent})}
        )
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 4})

    assert trained(reef.wait_for_job().samples) == [
        ("__coral_root__#0", 0.2, ["i-a"], "Done a."),
        ("__coral_root__#0", 0.8, ["i-b"], "Done b."),
        ("a#0", 0.5, ["i-c"], "Done c."),
        ("a#0", 0.6, ["i-d"], "Done d."),
    ]


@pytest.mark.integration
def test_the_first_report_of_a_commit_counts_and_later_siblings_form_a_new_group(
    reef: ServedReef, tmp_path: Path
) -> None:
    # The grader ran again on commit a, a client reported a run that is no CORAL attempt, and the parent p has four
    # scored attempts.
    for name, commit, score in (
        ("a", "a", 0.3),
        ("a-again", "a", 0.1),
        ("other", None, 1.0),
        ("b", "b", 0.9),
        ("c", "c", 0.5),
        ("d", "d", 0.6),
    ):
        accept_graded_call(reef, name, score, None if commit is None else {"commit_hash": commit, "parent_hash": "p"})
    run_round(tmp_path, reef, "beta/coral", {"group_size": 2, "job_samples": 4})

    assert trained(reef.wait_for_job().samples) == [
        ("p#0", 0.3, ["i-a"], "Done a."),
        ("p#0", 0.9, ["i-b"], "Done b."),
        ("p#1", 0.5, ["i-c"], "Done c."),
        ("p#1", 0.6, ["i-d"], "Done d."),
    ]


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
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"group_size": 3, "job_samples": 999}, "at most 1000"),
        ({"group_size": 1}, "group_size is at least 2"),
    ],
)
def test_sizes_that_no_job_can_have_fail_before_a_report_is_read(
    reef: ServedReef, tmp_path: Path, config: dict[str, int], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        run_round(tmp_path, reef, "beta/coral", config)


@pytest.mark.integration
@pytest.mark.parametrize(("most_calls", "set_sizes"), [(4, [2, 2]), (7, [2, 2]), (8, [4])])
def test_a_job_whose_calls_one_set_cannot_hold_registers_several(
    reef: ServedReef, tmp_path: Path, most_calls: int, set_sizes: list[int]
) -> None:
    # Each group has four calls. The recipe with a smaller limit stands for groups of thousands of calls.
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe)
    script = recipe / "src" / "run.py"
    script.write_text(script.read_text().replace("SET_CALLS = 10_000", f"SET_CALLS = {most_calls}"))
    for commit, parent, score in (("a", "p", 0.1), ("c", "q", 0.2), ("b", "p", 0.9), ("d", "q", 0.8)):
        accept_attempt(reef, commit, parent, score)
    run_id = run_round(tmp_path, reef, recipe, {"group_size": 2, "job_samples": 4})

    samples = reef.wait_for_job().samples
    groups: dict[str | None, list[float | None]] = {}
    for sample in samples:
        groups.setdefault(sample.group_id, []).append(trajectory_reward(sample))
    assert sorted(sorted(rewards) for rewards in groups.values()) == [[0.1, 0.9], [0.2, 0.8]]
    assert set_plan_sizes(reef, run_id, "round-0-groups", 3) == [*set_sizes, *[None] * (3 - len(set_sizes))]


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
def test_the_recipe_directory_reads_as_reef_reads_it() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "coral",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("tttd",)
    assert (manifest.config["group_size"], manifest.config["job_samples"]) == (2, 4)
