#!/usr/bin/env python3
"""One round of the CORAL recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Read the reports after the cursor, the last report that a job took. Each report is one graded CORAL attempt, with
   its score and ``metadata.coral``: its ``commit_hash`` and its ``parent_hash``. The attempts of one parent commit
   (of no parent: the root) are siblings, and the first ``group_size`` of them form one group; a parent's later
   siblings form a new group. A complete group trains when one artifact served all its calls. Once complete groups
   hold ``job_samples`` attempts, register them with Reef's built-in ``ScoredRolloutSamples``, each attempt's calls
   one multi-turn sample with the score as its reward and each group one comparison set, and train the built-in
   ``tttd`` objective on them. Move the cursor past the last report read: a group that is not complete then is left,
   as its later siblings would run on the new version. The next round opens when the job ends; without a job, it
   opens when a report came after the last one read for each attempt that the job is missing, and reads again from
   the cursor.

The script keeps only the cursor from one round to the next, no record ID: retention may remove records, and the
next round reads what the scenario still keeps. A round that fails runs again as its next attempt. The round's plan
is kept in the script's state the first time, so an attempt repeats the same calls with the same keys, and Reef
answers each repeat with what the first call did.
"""

import math

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: Reef's built-in samples class: each attempt's calls as one multi-turn sample, with the score as its reward.
SAMPLES = "reef.plugins.samples:ScoredRolloutSamples"
SAMPLES_CONFIG = {"accept_multi_turn_policy_samples": True}
#: The group of the attempts without a parent commit: they all diverged from the task's seed.
ROOT_GROUP = "__coral_root__"
#: The most records that one register_set takes.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
group_size = int(config.get("group_size", 2))
job_samples = int(config.get("job_samples", 4))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if group_size < 2:
    raise SystemExit("group_size is at least 2: relative rewards need contrast")


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def attempt_of(report: dict) -> dict | None:
    """The attempt of a report row: its sibling group and commit; None for a report that is no graded CORAL attempt:
    without a finite score or a commit hash, or that the scenario no longer keeps."""
    score = report.get("score")
    if not isinstance(score, int | float) or isinstance(score, bool) or not math.isfinite(score):
        return None
    if not report["references"]:
        return None
    detail = kept_record(report["agent_record_id"])
    metadata = (detail or {}).get("payload", {}).get("metadata") or {}
    coral = metadata.get("coral") if isinstance(metadata, dict) else None
    if not isinstance(coral, dict) or not isinstance(coral.get("commit_hash"), str) or not coral["commit_hash"]:
        return None
    parent = coral.get("parent_hash")
    return {
        "report": report["agent_record_id"],
        "references": report["references"],
        "commit": coral["commit_hash"],
        "parent": parent if isinstance(parent, str) and parent else ROOT_GROUP,
    }


def one_artifact(group: list[dict]) -> bool:
    """Whether one artifact served every call of the attempts of ``group``, and the scenario keeps each: the scores of
    attempts of several versions do not compare."""
    artifacts = set()
    for attempt in group:
        for reference in attempt["references"]:
            called = kept_record(reference)
            if called is None:
                return False
            artifacts.add(called.get("artifact_id"))
    return len(artifacts - {None}) <= 1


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
    # The open group of each parent, its attempts in arrival order, and the complete groups that train, each with its
    # name: the parent and the group's number among the parent's groups.
    open_groups: dict[str, list[dict]] = {}
    numbers: dict[str, int] = {}
    ready: list[tuple[str, list[dict]]] = []
    # The commits that have an attempt: the first report of a commit counts.
    seen: set[str] = set()
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        attempt = attempt_of(report)
        if attempt is None or attempt["commit"] in seen:
            continue
        seen.add(attempt["commit"])
        group = open_groups.setdefault(attempt["parent"], [])
        group.append(attempt)
        if len(group) < group_size:
            continue
        # The group is complete: later siblings of its parent form a new group.
        del open_groups[attempt["parent"]]
        index = numbers[attempt["parent"]] = numbers.get(attempt["parent"], -1) + 1
        if not one_artifact(group):
            # A group of several versions never trains.
            continue
        ready.append((f"{attempt['parent']}#{index}", group))
        if sum(len(members) for _, members in ready) >= min(job_samples, SET_RECORDS):
            plan["train"] = [
                {"agent_record_id": member["report"], "group": name} for name, members in ready for member in members
            ]
            plan["through"] = plan["read"]
            return plan
    plan["missing"] = job_samples - sum(len(members) for _, members in ready)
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
    # Each record names its group: the training job compares the rewards within each.
    made = reef.register_set(
        plan["train"], key=f"round-{number}-groups", samples=SAMPLES, samples_config=SAMPLES_CONFIG
    )
if made is None:
    reef.state.update(training=None, through=plan["through"])
    # The next round opens once a report came after the last one read for each attempt that the job is missing, and
    # reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif made.trajectory_count != made.records:
    # Reef made no sample of some of the attempts, such as of reports that retention removed (made.skipped): a part of
    # a group does not train. The cursor moves past them all the same.
    reef.state.update(training=None, through=plan["through"])
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="tttd", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"])
    reef.resume_when(done=f"round-{number}-job")
