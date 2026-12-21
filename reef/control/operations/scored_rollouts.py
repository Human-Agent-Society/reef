"""``ScoredRolloutProcessor``: Reef's own trajectory processor, which keeps the scored rollouts of an evaluation.

A recipe asks control for a processing of the rollouts of an evaluation (``ProcessTrajectories``). A deployment can
give control a processor of its own (``RecipeCallRunner.use_processor``). Without one, a Reef service uses this
processor, so that such a recipe runs on Reef alone.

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

from reef.control.operations.evaluation_reads_calls import EvaluationCallReads
from reef.control.operations.trajectory_processor import TrajectoryProcessor
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND_CONTRACT, rollout_of
from reef.protocol.base import JsonValue, ReefError
from reef.storage.data.items import NewItem
from reef.storage.data.store import DataStore

REQUEST_KEYS = frozenset({"evaluation_id", "name", "min_score"})
#: The kind of the stored set that a run writes.
TRAJECTORY_SET = "trajectory_set"


class ScoredRolloutProcessor(TrajectoryProcessor):
    """Writes the scored rollouts of an evaluation, with a score of at least ``min_score``, into a trajectory set.

    Values: ``reads`` reads evaluations and their trajectories. ``store`` is the destination data store, or
    None when the deployment has none. ``results`` maps each completed (scenario, owner, run ID) to
    its scenario generation and result. The result contains the set name and the counts of
    rollouts read, rollouts kept and trajectories written.

    Operations: ``start`` requires an ended evaluation on every attempt. A repeat in the same
    scenario generation returns without rewriting completed conversations. After restart, the
    same run reuses its set by source key, independent of edits to its title or source description.
    Generation keys separate recreated scenarios. Pre-generation runs retain their original
    scenario and run ID binding because their keys do not record the generation. ``end`` returns the
    result or raises ``ReefError`` for a run absent from the current generation in this process.

    Purpose: the recipe call runner uses this processor to build trajectory sets from scored rollouts.
    """

    def __init__(self, store: DataStore | None, reads: EvaluationCallReads) -> None:
        self.store = store
        self.reads = reads
        self.results: dict[tuple[str, str, str], tuple[str, Mapping[str, JsonValue]]] = {}

    def start(self, scenario: str, owner: str, run_id: str, request: Mapping[str, JsonValue]) -> None:
        store = self.store
        if store is None:
            raise ValueError("this deployment has no data store to write a trajectory set to")
        generation = store.scenario_generation(owner, scenario)
        if not set(request) <= REQUEST_KEYS:
            raise ValueError("a trajectory processing request is {evaluation_id, name, min_score?}")
        evaluation_id, name, min_score = request.get("evaluation_id"), request.get("name"), request.get("min_score")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("evaluation_id is the non-empty ID of an evaluation of the scenario")
        if not isinstance(name, str) or not name:
            raise ValueError("name is the non-empty title of the set that the run writes")
        if min_score is not None and (isinstance(min_score, bool) or not isinstance(min_score, (int, float))):
            raise ValueError("min_score is a number")
        evaluation = self.reads.get(scenario, evaluation_id)
        if evaluation is None:
            raise ValueError(f"scenario {scenario!r} has no evaluation {evaluation_id!r}")
        if evaluation.finished_at is None:
            raise ValueError(f"evaluation {evaluation_id!r} is {evaluation.state}")
        key = (scenario, owner, run_id)
        cached = self.results.get(key)
        if cached is not None and cached[0] == generation:
            return
        source = {"kind": "recipe_run", "scenario": scenario, "evaluation_id": evaluation_id}
        # Use the immutable key for identity. A set's owner can replace all its display attributes.
        source_key = f"recipe-generation:{generation}:{scenario}:{run_id}"
        sets = store.stored_sets
        existing = sets.read(owner, TRAJECTORY_SET, source_key=source_key)
        if existing:
            (written,) = existing
        else:
            # Legacy keys do not encode a generation. Preserve their original binding on replay.
            legacy = sets.read(owner, TRAJECTORY_SET, source_key=f"recipe-run:{scenario}:{run_id}")
            if legacy:
                (written,) = legacy
            else:
                written, _ = sets.create(
                    owner, TRAJECTORY_SET, source_key=source_key, attributes={"title": name, "source": source}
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
        self.results[key] = generation, {
            "set": written.name,
            "read": read,
            "kept": kept,
            "trajectory_count": trajectory_count,
        }

    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        cached = self.results.get((scenario, owner, run_id))
        if cached is None or self.store is None or cached[0] != self.store.scenario_generation(owner, scenario):
            raise ReefError(f"no trajectory processing run {run_id!r} of scenario {scenario!r} ran in this process")
        return cached[1]
