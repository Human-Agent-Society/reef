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

from reef.control.evaluation_reads_calls import EvaluationCallReads
from reef.control.operations.trajectory_processor import TrajectoryProcessor
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND_CONTRACT, rollout_of
from reef.protocol.base import JsonValue, ReefError
from reef.storage.data.items import NewItem
from reef.storage.data.sets import RECIPE_RUN_SOURCE_KEY_PREFIX
from reef.storage.data.store import DataStore

REQUEST_KEYS = frozenset({"evaluation_id", "name", "min_score"})
#: The kind of the stored set that a run writes.
TRAJECTORY_SET = "trajectory_set"


def write_rollouts(store: DataStore, owner: str, rollouts: list[list[NewItem]]) -> None:
    """Create the items of ``rollouts`` of ``owner`` in one ``create``. When it fails, create the items of each
    rollout alone, in order, as when each rollout had a ``create`` of its own: the rollouts before one that fails
    alone stay, and its error is raised. A group can fail where its rollouts do not: an ``ItemConflictError`` of one
    rollout, or an ``OSError`` of the segment file that the size of the group asks for."""
    items = [item for rollout in rollouts for item in rollout]
    if not items:
        return
    try:
        store.create(owner, items)
    except (ReefError, OSError):
        for rollout in rollouts:
            store.create(owner, rollout)


class ScoredRolloutProcessor(TrajectoryProcessor):
    """Writes the scored rollouts of an evaluation, with a score of at least ``min_score``, into a trajectory set.

    Values: ``store`` is the destination data store or None when the deployment has none. ``reads``
    provides evaluations and rollout trajectories. ``results`` maps each completed (scenario, owner,
    run ID) to the set name and counts of scored rollouts read, kept and trajectories written.

    Operations: ``start`` requires a data store and an ended evaluation. It processes the current
    rollouts on each call. The owner and source key ``recipe-run:<scenario>:<run_id>`` select the
    set. Replaying unchanged input reuses each item by set, rollout and conversation index.
    A new score can change the selection. A different body for an existing item ID raises
    ``ItemConflictError``. ``end`` returns the latest successful result in this process or raises
    ``ReefError`` when the process has no result for this run.

    Purpose: the service assembly gives it to the runner of the recipes' calls of a Reef service.
    """

    def __init__(self, store: DataStore | None, reads: EvaluationCallReads) -> None:
        self.store = store
        self.reads = reads
        self.results: dict[tuple[str, str, str], Mapping[str, JsonValue]] = {}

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
        store = self.store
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
            source_key=f"{RECIPE_RUN_SOURCE_KEY_PREFIX}{scenario}:{run_id}",
            attributes={"title": name, "source": source},
        )
        read = kept = trajectory_count = 0
        # The items of each rollout that is not written yet, by rollout, and their count.
        pending: list[list[NewItem]] = []
        pending_items = 0
        try:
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
                scored = [
                    trajectory for trajectory in trajectories if trajectory["extra"]["reef"]["evaluation"]["scored"]
                ]
                trajectory_count += len(scored)
                if not scored:
                    continue
                pending.append(
                    [
                        NewItem(
                            f"recipe-run/{written.name}/{rollout.task_index}.{rollout.repeat}.{conversation}",
                            trajectory,
                            {"kind": "trajectory", "trajectory_sets": [written.name]},
                        )
                        for conversation, trajectory in enumerate(scored)
                    ]
                )
                pending_items += len(scored)
                if pending_items >= 200:
                    # A failed write is not tried again below: the group leaves ``pending`` first.
                    group, pending, pending_items = pending, [], 0
                    write_rollouts(store, owner, group)
                    # The next reads must not hold the written items.
                    group.clear()
        except Exception:
            # A failed read of a later rollout keeps the rollouts read before it, as when each had a create of its own.
            write_rollouts(store, owner, pending)
            raise
        write_rollouts(store, owner, pending)
        self.results[(scenario, owner, run_id)] = {
            "set": written.name,
            "read": read,
            "kept": kept,
            "trajectory_count": trajectory_count,
        }

    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        result = self.results.get((scenario, owner, run_id))
        if result is None:
            raise ReefError(f"no trajectory processing run {run_id!r} of scenario {scenario!r} ran in this process")
        return result
