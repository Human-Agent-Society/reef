"""The round script of the sdft recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.polling import wait_until
from tests.support.records import inference, report
from tests.support.round_scripts import (
    REPLY,
    ServedReef,
    accept_reports,
    current_resume,
    finish_reason,
    recipe_with_small_sets,
    registered_trajectories,
    run_round,
    set_plan_sizes,
)
from tests.support.running_rounds import RunningRounds
from tests.support.serving import wait_for_serving
from tests.support.stale_samples import StaleSampleTests, trained_calls

from reef.control.recipe.round_store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs

DEMONSTRATION = {"teacher_context": "Answer: 4"}
#: The metadata of reports without a demonstration.
UNDEMONSTRATED = [None, {}, {"teacher_context": ""}, {"teacher_context": " \n"}, {"teacher_context": ["not", "text"]}]


def accept(reef: ServedReef, name: str, metadata: dict | None) -> None:
    """One call ``i-<name>`` and its report ``r-<name>`` with ``metadata``."""
    records = reef.dispatcher.records
    messages = [{"role": "user", "content": f"Question {name}?"}]
    records.accept_record(inference(f"i-{name}", scenario="s", messages=messages, response=REPLY))
    records.accept_record(
        report(f"r-{name}", f"i-{name}", scenario="s", **({} if metadata is None else {"metadata": metadata}))
    )


def last_sequence(reef: ServedReef) -> int:
    return reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")


def script_state(reef: ServedReef, run_id: str, key: str) -> object:
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        return scenario_recipe_rounds(current, run_id).read_state("state", key)


def running_run(reef: ServedReef) -> str:
    """The ID of the run that the scenario runs."""
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).running()
    if run is None:
        raise LookupError("no run")
    return run.run_id


def remove(reef: ServedReef, monkeypatch: pytest.MonkeyPatch, *record_ids: str) -> None:
    """Remove the records ``record_ids`` of the scenario, as retention does."""
    records = reef.dispatcher.lifecycle.registry.require("s").records
    kept = records.read_for_audit
    monkeypatch.setattr(records, "read_for_audit", lambda s, r: None if r in record_ids else kept(s, r))


@pytest.mark.integration
def test_a_job_of_more_records_than_one_set_takes_registers_several_sets(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 5, metadata={"teacher_context": "Answer: 4"})
    recipe = recipe_with_small_sets(tmp_path, "sdft", 4)
    run_id = run_round(tmp_path, reef, recipe, {"job_samples": 5})

    # A set of the copy takes at most 4 records: the round registers two sets, and one job trains both.
    assert set_plan_sizes(reef, run_id, "round-0-reports", 3) == [4, 1, None]
    assert len(reef.wait_for_job().samples) == 5


@pytest.mark.integration
def test_a_round_with_too_few_reports_waits_for_the_missing_ones_after_the_last_it_read(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 3, metadata={"teacher_context": "Answer: 4"})
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 4})

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches


@pytest.mark.integration
def test_the_demonstration_ends_the_teacher_s_request_and_the_student_s_last_call_alone_trains(
    reef: ServedReef, tmp_path: Path
) -> None:
    question = [{"role": "user", "content": "2+2?"}]
    answered = [*question, {"role": "assistant", "content": "It is 4."}]
    requests = {
        "question": question,
        # The call follows the first one.
        "later": [*answered, {"role": "user", "content": "Sure?"}],
        "tool": [
            {"role": "user", "content": "3+3?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "add", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c", "content": "6"},
        ],
        "empty": [{"role": "user", "content": ""}],
    }
    tools = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]
    for name, messages in requests.items():
        body = {"messages": messages, "response": REPLY, **({"tools": tools} if name == "tool" else {})}
        reef.dispatcher.records.accept_record(inference(f"i-{name}", scenario="s", **body))
        score = 0.5 if name == "question" else None
        reef.dispatcher.records.accept_record(
            report(f"r-{name}", f"i-{name}", scenario="s", score=score, metadata={"teacher_context": "Use {a}."})
        )
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 4, "max_teacher_tokens": 64})

    made = {
        trajectory["trajectory_id"]: trajectory
        for trajectory in registered_trajectories(reef, run_id, "round-0-reports-0")
    }
    teachers = {name: made[f"i-{name}"]["extra"]["reef"]["teacher"] for name in requests}
    block = (
        "This is an example for a response to the question:\nUse {a}.\n\n"
        "Now answer with a response of your own, including the thinking process."
    )
    assert teachers["question"] == {
        "messages": [{"role": "user", "content": f"2+2?\n\n{block}"}],
        "tools": None,
        "max_prompt_tokens": 0,
        "max_tokens": 64,
    }
    assert teachers["later"]["messages"] == [*answered, {"role": "user", "content": f"Sure?\n\n{block}"}]
    # A request that ends with a tool result gets the demonstration as a new user message.
    assert [message["role"] for message in teachers["tool"]["messages"]] == ["user", "assistant", "tool", "user"]
    assert teachers["tool"]["messages"][-1]["content"] == teachers["empty"]["messages"][-1]["content"] == block
    assert teachers["tool"]["tools"] == tools
    # Only the reply of the reported call trains, not that of the call before it.
    replies = [step for step in made["i-later"]["steps"] if step["source"] == "agent"]
    assert [step.get("is_copied_context", False) for step in replies] == [True, False]
    # The sample names its report, as the sample of a rollout that is trained without a script does.
    sampled = made["i-question"]["extra"]["reef"]
    assert (sampled["report_agent_record_id"], sampled["references"]) == ("r-question", ["i-question"])
    # A report needs no score.
    rewards = {name: made[f"i-{name}"]["extra"]["reef"]["reward"] for name in requests}
    assert rewards == {"question": 0.5, "later": 0.0, "tool": 0.0, "empty": 0.0}


@pytest.mark.integration
def test_a_report_that_cannot_train_is_left_out_of_the_job(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 2, metadata=DEMONSTRATION)
    reef.dispatcher.records.accept_record(report("r-two-calls", "i0", "i1", scenario="s", metadata=DEMONSTRATION))
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 3})

    assert set_plan_sizes(reef, run_id, "round-0-reports", 1) == [2]
    assert len(reef.wait_for_job().samples) == 2


@pytest.mark.integration
def test_a_report_without_a_demonstration_takes_no_place_and_the_set_s_title_counts_it(
    reef: ServedReef, tmp_path: Path
) -> None:
    for number, metadata in enumerate(UNDEMONSTRATED):
        accept(reef, f"bad{number}", metadata)
        accept(reef, f"good{number}", DEMONSTRATION)
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 5})

    # The job is full: it holds each report with a demonstration, and no other one.
    assert trained_calls(reef.wait_for_job()) == [f"i-good{number}" for number in range(5)]
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        plan = scenario_recipe_rounds(current, run_id).set_plan("round-0-reports-0")
    assert plan is not None and plan.title == (
        "round-0-reports-0; reports left out: 5 without a demonstration in metadata.teacher_context, the first r-bad0"
    )


@pytest.mark.integration
def test_a_round_waits_past_the_reports_without_a_demonstration_and_reads_them_once(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept(reef, "bad0", None)
    accept(reef, "bad1", {})
    passed = last_sequence(reef)
    accept(reef, "good0", DEMONSTRATION)
    accept(reef, "bad2", {})
    last = last_sequence(reef)
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 2})

    # One report is missing, and the next round starts after the reports that no job can take.
    resume = current_resume(reef, run_id)
    assert resume is not None and (resume.new_records, resume.after_sequence) == (1, last)
    assert script_state(reef, run_id, "through") == passed
    assert script_state(reef, run_id, "passed") == [2, "r-bad0"]
    assert finish_reason(reef, run_id) is None and not reef.batches


@pytest.mark.integration
def test_a_run_whose_reports_all_lack_a_demonstration_ends_with_the_reason(reef: ServedReef, tmp_path: Path) -> None:
    for number in range(2):
        accept(reef, f"bad{number}", {})
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 2})

    reason = finish_reason(reef, run_id)
    assert reason is not None and "nothing trains" in reason
    assert "2 without a demonstration in metadata.teacher_context, the first r-bad0" in reason
    assert not reef.batches

    # The person sends reports with a demonstration and starts the recipe again: the old reports do not block it.
    for number in range(2):
        accept(reef, f"good{number}", DEMONSTRATION)
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        runs = scenario_recipe_runs(current)
        ended = runs.running()
        assert ended is not None
        runs.end(ended, "finished", reason)
    assert finish_reason(reef, run_round(tmp_path, reef, "sdft", {"job_samples": 2})) is None
    assert trained_calls(reef.wait_for_job()) == ["i-good0", "i-good1"]


@pytest.mark.integration
def test_a_run_counts_the_reports_that_its_rounds_passed_and_goes_on_after_its_first_job(
    reef: ServedReef, tmp_path: Path
) -> None:
    reef.dispatcher.lifecycle.create_scenario("s")
    wait_for_serving(reef.dispatcher, "s")
    scenario = reef.dispatcher.lifecycle.registry.require("s")

    def send(name: str, metadata: dict) -> None:
        version = scenario.serving_artifact_id()
        called = inference(f"i-{name}", scenario="s", response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
        reef.dispatcher.records.accept_record(report(f"r-{name}", f"i-{name}", scenario="s", metadata=metadata))

    first = scenario.serving_artifact_id()
    send("good0", DEMONSTRATION)
    with RunningRounds(tmp_path, reef, "sdft", {"job_samples": 1}):
        wait_until(lambda: scenario.serving_artifact_id() != first, timeout_seconds=60)
        second = scenario.serving_artifact_id()
        # A job's number of reports without a demonstration came, and a job trained before: the run goes on.
        for number in range(3):
            send(f"bad{number}", {})
        send("good1", DEMONSTRATION)
        wait_until(lambda: scenario.serving_artifact_id() != second, timeout_seconds=60)

    assert [trained_calls(job) for job in reef.batches] == [["i-good0"], ["i-good1"]]


@pytest.mark.integration
def test_a_round_whose_reports_all_lost_their_calls_starts_no_job_and_moves_on(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_reports(reef.dispatcher, 2, metadata=DEMONSTRATION)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    remove(reef, monkeypatch, "i0", "i1")
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 2})

    resume = current_resume(reef, run_id)
    assert resume is not None and (resume.new_records, resume.after_sequence) == (2, last)
    assert not reef.batches


@pytest.mark.integration
def test_an_attempt_after_retention_removed_a_call_trains_the_registered_set(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_reports(reef.dispatcher, 3, metadata=DEMONSTRATION)
    write_state = ScenarioRounds.write_state

    def stopped(rounds, namespace, key, value) -> None:
        if isinstance(value, dict) and "sets" in value:
            raise ConnectionError("control stopped")
        write_state(rounds, namespace, key, value)

    # The first attempt registers the set of three reports, and stops before it keeps the set's name.
    with monkeypatch.context() as patched:
        patched.setattr(ScenarioRounds, "write_state", stopped)
        with pytest.raises(RuntimeError):
            run_round(tmp_path, reef, "sdft", {"job_samples": 3})
    run_id = running_run(reef)
    assert set_plan_sizes(reef, run_id, "round-0-reports", 1) == [3]

    remove(reef, monkeypatch, "i0")
    run_round(tmp_path, reef, "sdft", {"job_samples": 3}, run_id=run_id)
    # The second attempt finds the set by its key.
    assert len(reef.wait_for_job().samples) == 3

    # A later attempt trains the same sets, whatever retention removed since.
    remove(reef, monkeypatch, "i1", "i2")
    run_round(tmp_path, reef, "sdft", {"job_samples": 3}, run_id=run_id)
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.done == "round-0-job"


class TestStaleSamples(StaleSampleTests):
    recipe = "sdft"
    config = {"job_samples": 2}
    size = 2

    def metadata(self, batch: int, place: int) -> dict:
        return {"teacher_context": "Answer: 4"}
