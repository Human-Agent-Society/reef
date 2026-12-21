#!/usr/bin/env python3
"""One round of the TTT-Discover recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Read the reports after the cursor, the last report that a job took, with the place of each in its step's grid:
   its step, its group and its rollout. Once one step holds a rollout at each place, and one artifact sampled all of
   them, train the built-in ``tttd`` objective on the step: each group is one comparison set, without the groups
   whose rollouts all have the same score, as the reference leaves them out. Reef's built-in ``ScoredRolloutSamples``
   makes each rollout one sample with its score as its reward. Move the cursor past the last report read. The
   reports of a step that did not complete before it are left: they are of an older version. The next round opens
   when the job ends; without a job, it opens when a report came after the last one read for each place that the
   most complete step is missing, and reads again from the cursor.

The script keeps only the cursor from one round to the next, no record ID: retention may remove records, and the
next round reads what the scenario still keeps. A round that fails runs again as its next attempt. The round's plan
is kept in the script's state the first time, so an attempt repeats the same calls with the same keys, and Reef
answers each repeat with what the first call did.
"""

import math

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: Reef's built-in samples class that makes each rollout one sample, with the report's score as its reward.
SAMPLES = "reef.plugins.samples:ScoredRolloutSamples"
#: The most records that one register_set takes: the largest grid.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
groups_per_step = int(config.get("groups_per_step", 8))
rollouts_per_group = int(config.get("rollouts_per_group", 64))
grid = {"groups_per_step": groups_per_step, "rollouts_per_group": rollouts_per_group}
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if rollouts_per_group < 3:
    # With two different scores in a group, the winner's advantage can approach one trillion.
    raise SystemExit("rollouts_per_group is at least 3")
if groups_per_step * rollouts_per_group > SET_RECORDS:
    # One set holds the whole step.
    raise SystemExit(f"groups_per_step times rollouts_per_group is at most {SET_RECORDS}, the records of one set")


def coordinate(value: object) -> int | None:
    """A grid coordinate of a report: an integral number as an int, such as 3 or 3.0; None for another value, a bool
    included."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not float(value).is_integer():
        return None
    return int(value)


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def one_artifact(reports: list[dict]) -> bool:
    """Whether one artifact sampled the calls of ``reports``, and the scenario keeps each: the scores of rollouts of
    several versions do not compare, and a rollout whose call is gone does not train."""
    artifacts = set()
    for report in reports:
        called = kept_record(report["references"][0])
        if called is None:
            return False
        artifacts.add(called.get("artifact_id"))
    return len(artifacts - {None}) <= 1


def training_groups(reports: dict[tuple[int, int], dict]) -> list[list[dict]]:
    """The groups of a complete step that train, each its reports in rollout order: those whose rollouts do not all
    have the same score; the first group when every group does, for a step of no gradient, as the reference does."""
    groups = [[reports[group, rollout] for rollout in range(rollouts_per_group)] for group in range(groups_per_step)]
    varied = [group for group in groups if len({report["score"] for report in group}) > 1]
    return varied or groups[:1]


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
    ``through``, the sequence of the last report that a job took."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
    training_key = reef.state.get("training")
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            # The next round opens when the job ends; this one only waits on.
            return {**plan, "wait": training_key}
        if training.state == "finished" and training.artifact_id is not None:
            plan["propose"] = training.artifact_id
    # The report at each place of each step's grid, by step, then by (group, rollout); the first report of a place
    # counts.
    steps: dict[int, dict[tuple[int, int], dict]] = {}
    # The complete steps that several versions sampled, or one of whose calls is gone: they never train.
    mixed: set[int] = set()
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        score = report.get("score")
        if not isinstance(score, int | float) or isinstance(score, bool) or not math.isfinite(score):
            # A rollout without a finite score has no reward to compare.
            continue
        detail = kept_record(report["agent_record_id"])
        if detail is None:
            continue
        metadata = detail["payload"].get("metadata") or {}
        step, group, rollout = (coordinate(metadata.get(name)) for name in ("step", "group", "rollout"))
        announced = {name: coordinate(metadata.get(name)) for name in grid}
        if step is None or group is None or rollout is None or announced != grid or len(report["references"]) != 1:
            # A report of another grid, or of several calls, is not a rollout of this search.
            continue
        if not (0 <= group < groups_per_step and 0 <= rollout < rollouts_per_group):
            continue
        if step in mixed:
            continue
        places = steps.setdefault(step, {})
        places.setdefault((group, rollout), report)
        if len(places) < groups_per_step * rollouts_per_group:
            continue
        if not one_artifact(list(places.values())):
            # A step of several versions, or one of whose calls is gone, never trains.
            mixed.add(step)
            continue
        plan["train"] = [
            {"agent_record_id": report["agent_record_id"], "group": f"step-{step}-group-{report_group}"}
            for report_group, reports in enumerate(training_groups(places))
            for report in reports
        ]
        plan["through"] = plan["read"]
        return plan
    most = max((len(places) for step, places in steps.items() if step not in mixed), default=0)
    plan["missing"] = groups_per_step * rollouts_per_group - most
    return plan


plan = reef.state.get(f"round-{number}")
if plan is None:
    plan = make_plan()
    reef.state.set(f"round-{number}", plan)

if plan.get("wait") is not None:
    reef.resume_when(done=plan["wait"])
    raise SystemExit(0)
if plan["propose"] is not None:
    reef.propose(plan["propose"])
made = None
if plan["train"] is not None:
    # Each record names its comparison set: the training job compares the rewards within each.
    made = reef.register_set(plan["train"], key=f"round-{number}-step", samples=SAMPLES)
if made is None:
    reef.state.update(training=None, through=plan["through"])
    # The next round opens once a report came after the last one read for each place that the most complete step is
    # missing, and reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif made.trajectory_count != len(plan["train"]):
    # Reef made no sample of some of the step's reports, such as of reports that retention removed (made.skipped):
    # a comparison set of a part of its rollouts does not train. The cursor moves past the step all the same.
    reef.state.update(training=None, through=plan["through"])
    reef.resume_when(
        new_records=groups_per_step * rollouts_per_group, after_sequence=plan["through"], request_type="report"
    )
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="tttd", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"])
    reef.resume_when(done=f"round-{number}-job")
