"""The round script of the CORAL recipe directory, run as Reef runs it, against a Reef app with a stub trainer.

The script groups the graded attempts by their parent commit and registers complete groups, each attempt with all its
calls.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.trajectory.atif import trajectory_reward
from reef.core.trajectory.rendering import trained_turns
from reef.protocol.training.job_data import JobData, trajectory_groups
from reef.train.entropic_advantages import comparison_set_advantages
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round, set_plan_sizes
from tests.support.stale_samples import StaleSampleTests

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "beta" / "coral" / "recipe"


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
    # Three root attempts and three attempts from the first, mixed; one attempt of another parent stays alone.
    for commit, parent, score in (
        ("a", None, 0.2),
        ("b", None, 0.8),
        ("c", "a", 0.5),
        ("x", "q", 0.1),
        ("d", "a", 0.6),
        ("e", None, 0.4),
        ("f", "a", 0.7),
    ):
        accept_graded_call(
            reef, commit, score, {"commit_hash": commit, **({} if parent is None else {"parent_hash": parent})}
        )
    run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 6})

    assert trained(reef.wait_for_job().samples) == [
        ("__coral_root__#0", 0.2, ["i-a"], "Done a."),
        ("__coral_root__#0", 0.8, ["i-b"], "Done b."),
        ("__coral_root__#0", 0.4, ["i-e"], "Done e."),
        ("a#0", 0.5, ["i-c"], "Done c."),
        ("a#0", 0.6, ["i-d"], "Done d."),
        ("a#0", 0.7, ["i-f"], "Done f."),
    ]


@pytest.mark.integration
def test_the_first_report_of_a_commit_counts_and_later_siblings_form_a_new_group(
    reef: ServedReef, tmp_path: Path
) -> None:
    # The grader ran again on commit a, a client reported a run that is no CORAL attempt, and the parent p has six
    # scored attempts.
    for name, commit, score in (
        ("a", "a", 0.3),
        ("a-again", "a", 0.1),
        ("other", None, 1.0),
        ("b", "b", 0.9),
        ("c", "c", 0.5),
        ("d", "d", 0.6),
        ("e", "e", 0.2),
        ("f", "f", 0.7),
    ):
        accept_graded_call(reef, name, score, None if commit is None else {"commit_hash": commit, "parent_hash": "p"})
    run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 6})

    assert trained(reef.wait_for_job().samples) == [
        ("p#0", 0.3, ["i-a"], "Done a."),
        ("p#0", 0.9, ["i-b"], "Done b."),
        ("p#0", 0.5, ["i-c"], "Done c."),
        ("p#1", 0.6, ["i-d"], "Done d."),
        ("p#1", 0.2, ["i-e"], "Done e."),
        ("p#1", 0.7, ["i-f"], "Done f."),
    ]


@pytest.mark.integration
def test_a_group_of_two_versions_never_trains_and_the_round_waits(reef: ServedReef, tmp_path: Path) -> None:
    accept_attempt(reef, "a", None, 0.1)
    accept_attempt(reef, "b", None, 0.9, version="v2")
    accept_attempt(reef, "c", None, 0.5)
    accept_attempt(reef, "d", "a", 0.3)
    accept_attempt(reef, "e", "a", 0.4)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 3})

    # The root group spans v1 and v2; the group of a has two attempts, and one more completes it: no job, and the
    # round waits for 1 report.
    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches


@pytest.mark.integration
def test_a_round_waits_for_the_fewest_reports_that_can_complete_the_job(reef: ServedReef, tmp_path: Path) -> None:
    for commit, score in (("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.3)):
        accept_attempt(reef, commit, None, score)
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 6})

    # One complete root group of 3, and an open one of 1: two more root attempts complete it, and the job.
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 2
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
    accept_attempt(reef, "c", None, 0.5)
    run_id = run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 3})

    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 3
    assert not reef.batches


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"group_size": 3, "job_samples": 999}, "at most 1000"),
        ({"group_size": 2}, "group_size is at least 3"),
    ],
)
def test_sizes_that_no_job_can_have_fail_before_a_report_is_read(
    reef: ServedReef, tmp_path: Path, config: dict[str, int], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        run_round(tmp_path, reef, "beta/coral", config)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "group_sizes"),
    [
        # The defaults of recipe.yml, and the smallest group that the script accepts.
        ({}, [4]),
        ({"group_size": 3, "job_samples": 6}, [3, 3]),
    ],
)
def test_tttd_has_advantages_for_the_groups_that_a_round_trains(
    reef: ServedReef, tmp_path: Path, config: dict[str, int], group_sizes: list[int]
) -> None:
    scores = [0.1, 0.9, 0.5, 0.4, 0.4, 0.8]
    for commit, score in zip("abcdef", scores, strict=True):
        accept_attempt(reef, commit, None, score)
    run_round(tmp_path, reef, "beta/coral", config)

    # The function with which the tttd algorithm of each backend weighs a job. It refuses a group of two.
    data = JobData("job", tuple(reef.wait_for_job().samples))
    assert [len(group) for group in trajectory_groups(data)] == group_sizes
    advantages, _ = comparison_set_advantages(data)
    assert len(advantages) == sum(group_sizes) and all(math.isfinite(advantage) for advantage in advantages)
    assert min(advantages) < 0 < max(advantages)
    # Each attempt is one sample with its score, and each of its two replies trains.
    assert sorted(trajectory_reward(sample) for sample in data.samples) == sorted(scores[: sum(group_sizes)])
    for sample in data.samples:
        replies = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
        assert [step.get("is_copied_context", False) for step in replies] == [False, False]


@pytest.mark.integration
@pytest.mark.parametrize(("most_calls", "set_sizes"), [(6, [3, 3]), (11, [3, 3]), (12, [6])])
def test_a_job_whose_calls_one_set_cannot_hold_registers_several(
    reef: ServedReef, tmp_path: Path, most_calls: int, set_sizes: list[int]
) -> None:
    # Each group has six calls. The recipe with a smaller limit stands for groups of thousands of calls.
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe)
    script = recipe / "src" / "run.py"
    script.write_text(script.read_text().replace("SET_CALLS = 10_000", f"SET_CALLS = {most_calls}"))
    for commit, parent, score in (
        ("a", "p", 0.1),
        ("c", "q", 0.2),
        ("b", "p", 0.9),
        ("d", "q", 0.8),
        ("e", "p", 0.4),
        ("f", "q", 0.6),
    ):
        accept_attempt(reef, commit, parent, score)
    run_id = run_round(tmp_path, reef, recipe, {"group_size": 3, "job_samples": 6})

    samples = reef.wait_for_job().samples
    groups: dict[str | None, list[float | None]] = {}
    for sample in samples:
        groups.setdefault(sample.group_id, []).append(trajectory_reward(sample))
    assert sorted(sorted(rewards) for rewards in groups.values()) == [[0.1, 0.4, 0.9], [0.2, 0.6, 0.8]]
    assert set_plan_sizes(reef, run_id, "round-0-groups", 3) == [*set_sizes, *[None] * (3 - len(set_sizes))]


@pytest.mark.integration
def test_a_group_whose_calls_no_set_can_hold_never_trains(reef: ServedReef, tmp_path: Path) -> None:
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe)
    script = recipe / "src" / "run.py"
    script.write_text(script.read_text().replace("SET_CALLS = 10_000", "SET_CALLS = 5"))
    accept_attempt(reef, "a", None, 0.1)
    accept_attempt(reef, "b", None, 0.9)
    accept_attempt(reef, "c", None, 0.5)
    run_id = run_round(tmp_path, reef, recipe, {"group_size": 3, "job_samples": 3})
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records == 3
    assert not reef.batches


@pytest.mark.integration
def test_an_attempt_trains_each_call_of_its_conversations_once(reef: ServedReef, tmp_path: Path) -> None:
    first = [{"role": "user", "content": "Work on a."}]
    answered = [*first, {"role": "assistant", "content": "It is 4."}]
    # Two calls continue the first one: a branch of the conversation each.
    second, third = ([*answered, {"role": "user", "content": text}] for text in ("Go on.", "Try again."))
    for name, messages in (("i-a0", first), ("i-a1", second), ("i-a2", third)):
        called = inference(name, scenario="s", messages=messages, response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    for commit, references in (("a", ("i-a1",)), ("b", ("i-a1", "i-a2")), ("c", ("i-a2",))):
        metadata = {"coral": {"commit_hash": commit}}
        reef.dispatcher.records.accept_record(
            report(f"r-{commit}", *references, scenario="s", score=0.5, metadata=metadata)
        )
    run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 3})

    calls = {
        tuple(record["agent_record_id"] for record in sample.metadata["records"])
        for sample in reef.wait_for_job().samples
    }
    assert calls == {("i-a0", "i-a1"), ("i-a0", "i-a1", "i-a2"), ("i-a0", "i-a2")}


@pytest.mark.property
@settings(deadline=None, max_examples=5)
@given(
    st.lists(st.lists(st.sampled_from(["v1", "v2"]), min_size=1, max_size=3), min_size=1, max_size=3),
    st.integers(1, 2),
)
@example([["v1", "v1"], ["v1"]], 2)
def test_an_attempt_trains_its_own_calls_of_the_conversation_that_its_agent_keeps(
    earlier: list[list[str]], own: int
) -> None:
    """Three agents each keep one conversation over their attempts. The calls of the ``earlier`` attempts ran on other
    versions or on this one; those of the last attempt, ``own`` calls, ran on ``v2``, and only their replies train."""
    with TemporaryDirectory() as directory:
        reef = ServedReef(Path(directory) / "reef")
        try:
            last = {}
            for agent in "abc":
                messages = [{"role": "user", "content": f"You are {agent}."}]
                for number, versions in enumerate([*earlier, ["v2"] * own]):
                    calls = [f"{agent}-{number}-{turn}" for turn in range(len(versions))]
                    for name, version in zip(calls, versions, strict=True):
                        message = {"role": "assistant", "content": f"Reply of {name}."}
                        response = {"choices": [{"message": message, "finish_reason": "stop"}]}
                        called = inference(name, scenario="s", messages=list(messages), response=response)
                        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
                        messages += [message, {"role": "user", "content": f"After {name}."}]
                    last[agent] = calls
                coral = {"commit_hash": agent, "parent_hash": "p", "calls": last[agent]}
                reef.dispatcher.records.accept_record(
                    report(f"r-{agent}", last[agent][-1], scenario="s", score=0.5, metadata={"coral": coral})
                )
            run_round(Path(directory), reef, "beta/coral", {"group_size": 3, "job_samples": 3}, serving_artifact="v2")
            samples = reef.wait_for_job(30).samples
            assert [calls for _, _, calls, _ in trained(samples)] == list(last.values())
            for sample, calls in zip(samples, last.values(), strict=True):
                conversation, positions = trained_turns(sample.trajectory)
                assert [conversation[at]["content"] for at in positions] == [f"Reply of {name}." for name in calls]
        finally:
            reef.close()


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
    accept_attempt(reef, "c", None, 0.4)
    run_round(tmp_path, reef, "beta/coral", {"group_size": 3, "job_samples": 3})

    job = reef.wait_for_job()
    assert sorted(trajectory_reward(sample) for sample in job.samples) == [0.1, 0.4, 0.9]


class TestStaleSamples(StaleSampleTests):
    recipe = "beta/coral"
    config = {"group_size": 3, "job_samples": 3}
    size = 3
    # The group of a parent is left as a whole: the job needs a new group.
    missing_after_a_stale_one = 3

    def metadata(self, batch: int, place: int) -> dict:
        return {"coral": {"commit_hash": f"{batch}-{place}", "parent_hash": f"parent-{batch}"}}
