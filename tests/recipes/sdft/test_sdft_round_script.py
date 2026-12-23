"""The round script of the sdft recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import (
    REPLY,
    ServedReef,
    accept_reports,
    current_resume,
    recipe_with_small_sets,
    registered_trajectories,
    run_round,
    set_plan_sizes,
)
from tests.support.stale_samples import StaleSampleTests

from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_runs

DEMONSTRATION = {"teacher_context": "Answer: 4"}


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
    records = reef.dispatcher.records
    records.accept_record(report("r-list", "i0", scenario="s", metadata={"teacher_context": ["not", "text"]}))
    records.accept_record(report("r-two-calls", "i0", "i1", scenario="s", metadata=DEMONSTRATION))
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 4})

    assert set_plan_sizes(reef, run_id, "round-0-reports", 1) == [2]
    assert len(reef.wait_for_job().samples) == 2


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
