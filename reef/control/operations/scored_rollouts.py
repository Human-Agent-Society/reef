"""``ScoredRolloutProcessor``: Reef's own trajectory processor, which keeps the scored rollouts of an evaluation.

A recipe's procedure asks control for a processing of the rollouts of an evaluation (``ProcessTrajectories``). A
deployment can give control a processor of its own (``RecipeCallRunner.use_processor``). Without one, a Reef service
uses this processor, so that a procedure such as ``reef.control.recipe.rounds.Rounds`` runs on Reef alone.

The request is ``{evaluation_id, name, min_score?}``:

- ``evaluation_id``: an ended evaluation of the scenario.
- ``name``: the title of the trajectory set that the run writes.
- ``min_score``: the lowest score of a rollout that the run keeps. Without it, the run keeps every scored rollout.

The run writes the trajectories of the scored attempt of each kept rollout as trajectory items of the scenario's
owner, in a new trajectory set. The result gives the set's name (``set``), the counts of scored rollouts read
(``read``) and kept (``kept``), and the number of trajectories written (``trajectory_count``). One rollout can have
several scored conversations.
"""

from __future__ import annotations

from collections.abc import Mapping

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.trajectory_processor import TrajectoryProcessor
from reef.core.errors import ReefError
from reef.core.values import JsonValue
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND_CONTRACT, rollout_of
from reef.storage.data.items import NewItem

REQUEST_KEYS = frozenset({"evaluation_id", "name", "min_score"})
#: The kind of the stored set that a run writes.
TRAJECTORY_SET = "trajectory_set"


class ScoredRolloutProcessor(TrajectoryProcessor):
    """Writes the scored rollouts of an evaluation, with a score of at least ``min_score``, into a trajectory set.

    Values: ``dispatcher`` holds the scenarios and the data store. ``reads`` reads an evaluation and the trajectories
    of its rollouts. ``results`` holds the result of each run that ``start`` did since the processor was built, by
    scenario and run ID.

    Operations: ``start`` does the whole run before it returns. The set of a run is the stored set with the source
    key ``recipe-run:<scenario>:<run_id>``, and each item's ID comes from the set and the rollout, so a second
    ``start`` of a run writes the same set and the same items again and changes nothing. ``end`` gives the result
    of a run that ``start`` did in this process. Control asks for a run again after a restart, so ``start`` comes
    before each ``end``.

    Purpose: the service assembly gives it to the runner of the recipes' calls of a Reef service.
    """

    def __init__(self, dispatcher: Dispatcher, reads: EvaluationReads) -> None:
        self.dispatcher = dispatcher
        self.reads = reads
        self.results: dict[tuple[str, str], Mapping[str, JsonValue]] = {}

    def start(self, scenario: str, owner: str, run_id: str, request: Mapping[str, JsonValue]) -> None:
        if not set(request) <= REQUEST_KEYS:
            raise ValueError("a trajectory processing request is {evaluation_id, name, min_score?}")
        evaluation_id, name, min_score = request.get("evaluation_id"), request.get("name"), request.get("min_score")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("evaluation_id is the non-empty ID of an evaluation of the scenario")
        if not isinstance(name, str) or not name:
            raise ValueError("name is the non-empty title of the set that the run writes")
        if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, (int, float))):
            raise ValueError("min_score is a number")
        store = self.dispatcher.data_store
        if store is None:
            raise ValueError("this deployment has no data store to write a trajectory set to")
        evaluation = self.reads.get(scenario, evaluation_id)
        if evaluation is None:
            raise ValueError(f"scenario {scenario!r} has no evaluation {evaluation_id!r}")
        if evaluation.finished_at is None:
            raise ValueError(f"evaluation {evaluation_id!r} is {evaluation.state}")
        source = {"kind": "recipe_run", "scenario": scenario, "evaluation_id": evaluation_id}
        written, _ = store.stored_sets.create(
            owner,
            TRAJECTORY_SET,
            source_key=f"recipe-run:{scenario}:{run_id}",
            attributes={"title": name, "source": source},
        )
        read = kept = trajectory_count = 0
        for item in self.reads.exported_rollouts(scenario, evaluation_id) or ():
            result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" else None
            score = None if result is None else result.score.value
            if score is None:
                continue
            read += 1
            if min_score is not None and score < min_score:
                continue
            kept += 1
            rollout = rollout_of(item)
            trajectories = self.reads.iter_rollout_trajectories(
                scenario, evaluation_id, item, every_attempt=False, include_records=False
            )
            scored = [trajectory for trajectory in trajectories if trajectory["extra"]["reef"]["evaluation"]["scored"]]
            store.create(
                owner,
                [
                    NewItem(
                        f"recipe-run/{written.name}/{rollout.task_index}.{rollout.repeat}.{conversation}",
                        trajectory,
                        {"kind": "trajectory", "trajectory_sets": [written.name]},
                    )
                    for conversation, trajectory in enumerate(scored)
                ],
            )
            trajectory_count += len(scored)
        self.results[(scenario, run_id)] = {
            "set": written.name,
            "read": read,
            "kept": kept,
            "trajectory_count": trajectory_count,
        }

    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        result = self.results.get((scenario, run_id))
        if result is None:
            raise ReefError(f"no trajectory processing run {run_id!r} of scenario {scenario!r} ran in this process")
        return result
