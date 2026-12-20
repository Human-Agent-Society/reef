"""``Rounds`` takes an artifact through rounds of rollouts, processing, training and scoring."""

from collections.abc import Mapping
from typing import Any

import pytest

from reef.control.recipe.context import Finish, StepRejectedError
from reef.control.recipe.rounds import Rounds
from reef.core.plugins import PluginConfigError
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Step

HARNESS = {"name": "terminus-2"}
CONFIG: dict[str, Any] = {
    "start_artifact_id": "a0",
    "rollout": {"task_names": ["add", "sort"], "rollouts_per_task": 2},
    "score": {"task_names": ["sum"]},
    "harness": HARNESS,
    "process": {"steps": [{"operator": "score", "params": {"min_score": 0.5}}]},
    "max_rounds": 2,
}


def evaluated(evaluation_id: str, *scores: float | str) -> dict[str, JsonValue]:
    """The result of an evaluation of the task ``sum`` with one rollout for each of ``scores``."""
    numbers = [score for score in scores if not isinstance(score, str)]
    return {
        "evaluation_id": evaluation_id,
        "mean_score": sum(numbers) / len(numbers) if numbers else None,
        "evaluation": {"scores": [{"task": "sum", "scores": list(scores)}]},
    }


class Run:
    """A ``Rounds`` procedure and its state, taken one step at a time as the step runner takes it."""

    def __init__(self, **changes: Any) -> None:
        self.procedure = Rounds.from_config({**CONFIG, **changes})
        self.step, self.state = self.procedure.next_step(None, None, None)

    def end(self, result: Mapping[str, JsonValue]) -> Step | Finish:
        """End the current step with ``result`` and return the next one."""
        if not isinstance(self.step, Step):
            raise AssertionError("the procedure finished")
        self.step, self.state = self.procedure.next_step(self.state, self.step, result)
        return self.step

    def round(self, number: int, score: float, kept: int = 4) -> Step | Finish:
        """Take one whole round whose rollouts ``kept`` trajectories pass and whose new artifact scores ``score``."""
        self.end(evaluated(f"rollout-{number}", 1.0))
        self.end({"set": f"set-{number}", "read": 4, "kept": kept})
        self.end({"request_id": f"r{number}", "job_id": f"job-{number}", "artifact_id": f"a{number}", "metrics": {}})
        return self.end(evaluated(f"score-{number}", score))


@pytest.mark.unit
def test_a_round_makes_rollouts_processes_them_trains_and_scores_the_new_artifact() -> None:
    run = Run()
    score_tasks = {"harness": HARNESS, "task_names": ["sum"], "rollouts_per_task": 1}
    assert run.step == Step("evaluate", {"artifact_id": "a0", **score_tasks}), "round 0 scores the start artifact"

    rollouts = run.end(evaluated("score-0", 0.5))
    assert rollouts == Step(
        "evaluate", {"artifact_id": "a0", "harness": HARNESS, "task_names": ["add", "sort"], "rollouts_per_task": 2}
    )
    processing = run.end(evaluated("rollout-1", 1.0, "failed"))
    assert processing == Step("process", {**CONFIG["process"], "evaluation_id": "rollout-1", "name": "rounds round 1"})
    # The processor names the set that it wrote: the round trains that set.
    training = run.end({"set": "set-1", "read": 4, "kept": 3})
    assert training == Step(
        "train",
        {
            "text": "rounds round 1",
            "session": "",
            "artifact_id": "",
            "sets": [{"name": "set-1"}],
            "train_from": "a0",
        },
    )
    scoring = run.end({"request_id": "r1", "job_id": "job-1", "artifact_id": "a1", "metrics": {"loss": 0.2}})
    assert scoring == Step("evaluate", {"artifact_id": "a1", **score_tasks})

    assert run.end(evaluated("score-1", 0.75)) == Step(
        "evaluate", {"artifact_id": "a1", "harness": HARNESS, "task_names": ["add", "sort"], "rollouts_per_task": 2}
    ), "the next round makes its rollouts with the best artifact"
    assert run.state["best"] == 1
    assert run.state["rounds"][1] == {
        "number": 1,
        "artifact_id": "a0",
        "rollout": {"evaluation_id": "rollout-1", "mean_score": 1.0},
        "set": "set-1",
        "kept": 3,
        "training": {"request_id": "r1", "job_id": "job-1"},
        "new_artifact_id": "a1",
        "score": {"evaluation_id": "score-1", "mean_score": 0.75},
        "improved": True,
    }


@pytest.mark.unit
def test_the_rounds_end_at_max_rounds_and_the_best_round_is_the_earlier_of_equal_scores() -> None:
    run = Run()
    run.end(evaluated("score-0", 0.5))
    assert isinstance(run.round(1, 0.75), Step)
    assert run.round(2, 0.75) == Finish("the procedure ran its 2 rounds")
    assert run.state["best"] == 1 and [item.get("improved") for item in run.state["rounds"]] == [None, True, False]


@pytest.mark.unit
def test_all_rounds_trains_every_set_from_the_start_and_this_round_trains_its_own_from_its_artifact() -> None:
    def second_training(**changes: Any) -> Mapping[str, Any]:
        run = Run(**changes)
        run.end(evaluated("score-0", 0.5))
        run.round(1, 0.25)
        run.end(evaluated("rollout-2", 1.0))
        training = run.end({"set": "set-2", "read": 4, "kept": 4})
        assert isinstance(training, Step)
        return training.request

    every = second_training(parameters={"objective": "sft"})
    assert every["sets"] == [{"name": "set-1"}, {"name": "set-2"}]
    assert (every["train_from"], every["parameters"]) == ("a0", {"objective": "sft"})

    # Round 1 did not improve: ``best`` keeps the start artifact for the rollouts, and ``newest`` takes round 1's.
    own = second_training(data_policy="this_round")
    assert (own["sets"], own["train_from"]) == ([{"name": "set-2"}], "a0")
    newest = second_training(data_policy="this_round", rollout_with="newest")
    assert (newest["sets"], newest["train_from"]) == ([{"name": "set-2"}], "a1")


@pytest.mark.unit
def test_the_rounds_end_early_without_improvement_or_with_too_few_trajectories() -> None:
    patient = Run(max_rounds=5, patience=2, min_improvement=0.1)
    patient.end(evaluated("score-0", 0.5))
    assert isinstance(patient.round(1, 0.75), Step)
    assert isinstance(patient.round(2, 0.8), Step), "a rise of 0.05 is no improvement, and the first such round"
    assert patient.round(3, 0.5) == Finish("the score did not improve in the last 2 rounds")
    assert patient.state["best"] == 2, "the best round is the highest score, also when it was no improvement"

    few = Run(min_samples=3)
    few.end(evaluated("score-0", 0.5))
    few.end(evaluated("rollout-1", 1.0))
    assert few.end({"set": "set-1", "read": 4, "kept": 2}) == Finish("round 1 kept 2 trajectories, fewer than 3")


@pytest.mark.unit
def test_min_samples_counts_the_trajectories_of_a_kept_rollout() -> None:
    run = Run(min_samples=2)
    run.end(evaluated("score-0", 0.5))
    run.end(evaluated("rollout-1", 1.0))
    training = run.end({"set": "set-1", "kept": 1, "trajectory_count": 2})
    assert isinstance(training, Step) and training.kind == "train"
    assert run.state["rounds"][1]["kept"] == 1
    assert run.state["rounds"][1]["trajectory_count"] == 2

    empty = Run()
    empty.end(evaluated("score-0", 0.5))
    empty.end(evaluated("rollout-1", 1.0))
    assert empty.end({"set": "set-1", "kept": 1, "trajectory_count": 0}) == Finish(
        "round 1 kept 0 trajectories, fewer than 1"
    )


@pytest.mark.unit
def test_a_result_that_a_round_cannot_use_is_rejected_and_changes_no_state() -> None:
    run = Run()
    with pytest.raises(StepRejectedError, match="only 0 of 1 scheduled rollouts have scores"):
        run.end({"evaluation_id": "score-0", "mean_score": 0.5, "evaluation": {"scores": []}})
    with pytest.raises(StepRejectedError, match="no rollout of the evaluation has a score"):
        run.end(evaluated("score-0", "failed"))
    run.end(evaluated("score-0", 0.5))
    before = run.state
    with pytest.raises(StepRejectedError, match="no rollout of the evaluation has a score"):
        run.end(evaluated("rollout-1", "failed"))
    run.end(evaluated("rollout-1", 1.0))
    for unusable in ({"kept": 4}, {"set": "", "kept": 4}, {"set": "set-1"}, {"set": "set-1", "kept": True}):
        with pytest.raises(StepRejectedError, match="names no set and no kept count"):
            run.end(unusable)
    for count in (True, -1, None):
        with pytest.raises(StepRejectedError, match="trajectory_count"):
            run.end({"set": "set-1", "kept": 1, "trajectory_count": count})
    assert before["rounds"][-1] == {"number": 1, "artifact_id": "a0"}, "a rejected result changes no earlier state"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"start_artifact_id": ""}, "start_artifact_id"),
        ({"rollout": {"task_names": []}}, "rollout.task_names"),
        ({"score": {"task_names": ["sum"], "rollouts_per_task": 0}}, "score.rollouts_per_task"),
        ({"score": {"task_names": ["sort"]}}, "share the tasks sort"),
        ({"harness": {}}, "harness is"),
        ({"process": {"name": "mine"}}, "without evaluation_id and name"),
        ({"data_policy": "newest"}, "data_policy is one of"),
        ({"rollout_with": "start"}, "rollout_with is one of"),
        ({"max_rounds": 21}, "max_rounds is an integer from 1 to 20"),
        ({"patience": 0}, "patience is an integer"),
        ({"min_improvement": 2}, "min_improvement is a number from 0 to 1"),
        ({"min_samples": 0}, "min_samples is a positive integer"),
        ({"max_concurrent_rollouts": True}, "max_concurrent_rollouts is a positive integer"),
        ({"rounds": 3}, "unknown key"),
        ({"score": None}, "rollout_with is newest"),
        ({"min_scored_fraction": 0}, "min_scored_fraction is a number above 0 and at most 1"),
        ({"min_scored_fraction": 1.5}, "min_scored_fraction is a number above 0 and at most 1"),
    ],
)
def test_rounds_refuses_a_config_outside_its_definition(change: Mapping[str, Any], message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        Rounds.from_config({**CONFIG, **change})


def rolled(evaluation_id: str, *scores: float | str) -> dict[str, JsonValue]:
    """The result of an evaluation of the rollout tasks ``add`` and ``sort``, two rollouts each, with ``scores``."""
    numbers = [score for score in scores if not isinstance(score, str)]
    rows = [{"task": "add", "scores": list(scores[:2])}, {"task": "sort", "scores": list(scores[2:])}]
    return {
        "evaluation_id": evaluation_id,
        "mean_score": sum(numbers) / len(numbers) if numbers else None,
        "evaluation": {"scores": rows},
    }


@pytest.mark.unit
def test_without_score_the_rollouts_of_a_round_score_the_artifact_that_made_them() -> None:
    run = Run(score=None, rollout_with="newest", max_rounds=2)
    rollout_tasks = {"harness": HARNESS, "task_names": ["add", "sort"], "rollouts_per_task": 2}
    assert run.step == Step("evaluate", {"artifact_id": "a0", **rollout_tasks})

    # The rollouts of round 1 give round 0, the start artifact, its score, and are the data of round 1.
    assert run.end(rolled("rollout-1", 1.0, 0.0, 0.0, 0.0)) == Step(
        "process", {**CONFIG["process"], "evaluation_id": "rollout-1", "name": "rounds round 1"}
    )
    assert run.state["rounds"][0]["score"] == {"evaluation_id": "rollout-1", "mean_score": 0.25}
    assert run.state["best"] == 0
    training = run.end({"set": "set-1", "read": 4, "kept": 1})
    assert isinstance(training, Step) and training.request["train_from"] == "a0"
    assert run.end({"request_id": "r1", "job_id": "job-1", "artifact_id": "a1", "metrics": {}}) == Step(
        "evaluate", {"artifact_id": "a1", **rollout_tasks}
    ), "one evaluation for each round: no scoring on other tasks"

    # The rollouts of round 2, made with a1, score round 1.
    assert isinstance(run.end(rolled("rollout-2", 1.0, 1.0, 0.0, 0.0)), Step)
    first = run.state["rounds"][1]
    assert (first["score"], first["improved"]) == ({"evaluation_id": "rollout-2", "mean_score": 0.5}, True)
    assert run.state["best"] == 1
    run.end({"set": "set-2", "read": 4, "kept": 2})
    assert run.end({"request_id": "r2", "job_id": "job-2", "artifact_id": "a2", "metrics": {}}) == Step(
        "evaluate", {"artifact_id": "a2", **rollout_tasks}
    )

    # The last evaluation scores round 2 and ends the procedure: no round trains its rollouts.
    assert run.end(rolled("rollout-3", 1.0, 0.0, 0.0, 0.0)) == Finish("the procedure ran its 2 rounds")
    assert [item["number"] for item in run.state["rounds"]] == [0, 1, 2]
    assert run.state["rounds"][2]["improved"] is False and run.state["best"] == 1


@pytest.mark.unit
def test_an_evaluation_scores_an_artifact_when_enough_of_its_rollouts_have_a_score() -> None:
    strict = Run(score=None, rollout_with="newest")
    with pytest.raises(StepRejectedError, match="only 3 of 4 scheduled rollouts have scores"):
        strict.end(rolled("rollout-1", 1.0, "failed", 0.0, 0.0))
    tolerant = Run(score=None, rollout_with="newest", min_scored_fraction=0.75)
    assert isinstance(tolerant.end(rolled("rollout-1", 1.0, "failed", 0.0, 0.0)), Step)
    assert tolerant.state["rounds"][0]["score"]["mean_score"] == pytest.approx(1 / 3)
    with pytest.raises(StepRejectedError, match="only 2 of 4 scheduled rollouts have scores"):
        Run(score=None, rollout_with="newest", min_scored_fraction=0.75).end(
            rolled("rollout-1", 1.0, "failed", "failed", 0.0)
        )
