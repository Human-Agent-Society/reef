#!/usr/bin/env python3
"""One round of the CORAL recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves once Reef decides the round. The round that
   proposes starts no job: the next round finds the new version as its serving artifact.
2. Read the reports after the cursor, the last report that a job took. Each report is one graded CORAL attempt, with
   its score and ``metadata.coral``: its ``commit_hash`` and its ``parent_hash``. The attempts of one parent commit
   (of no parent: the root) are siblings, and the first ``group_size`` of them form one group; a parent's later
   siblings form a new group. An attempt whose calls have different tools does not count: one sample has one list of
   tools. A complete group trains when one artifact served all its calls, and that artifact served at most
   ``max_artifact_lag`` versions before the serving one; another group is left as a whole. Once complete groups hold
   ``job_samples`` attempts, register them, each attempt one sample of all its calls with the score as its reward
   and each group one comparison set, and train the built-in ``tttd`` objective on them. Move the cursor past the
   last report read: a group that is not complete then is left, as its later siblings would run on the new version.
   A set that misses an attempt, which retention removed, does not train, and the next round reads its groups again.
   The next round opens when the job ends; without a job, it opens when a report came after the last one read for
   each attempt that the job is missing, and reads again from the cursor.

The script keeps the cursor and the versions that served from one round to the next, no record ID: retention may
remove records, and the next round reads what the scenario still keeps. A round that fails runs again as its next
attempt. The round's plan is kept in the script's state the first time, so an attempt repeats the same calls with
the same keys, and Reef answers each repeat with what the first call did.
"""

import json
import math
import time
from itertools import groupby
from operator import itemgetter

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The group of the attempts without a parent commit: they all diverged from the task's seed.
ROOT_GROUP = "__coral_root__"
#: The most records that one register_set takes.
SET_RECORDS = 1000
#: The most calls that the records of one register_set name together.
SET_CALLS = 10_000

reef = Reef.from_env()
config = reef.config
group_size = int(config.get("group_size", 4))
job_samples = int(config.get("job_samples", 4))
max_artifact_lag = int(config.get("max_artifact_lag", 0))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if max_artifact_lag < 0:
    raise SystemExit("max_artifact_lag is from 0")
if group_size < 3:
    # tttd sets the weight of each reward of a group at a KL divergence of log(2), which two rewards never reach.
    raise SystemExit("group_size is at least 3: tttd has no finite advantages for a group of two")
if job_samples < 1 or job_samples + group_size - 1 > SET_RECORDS:
    # A job takes whole groups, so it holds up to group_size - 1 attempts more than job_samples, in one set.
    raise SystemExit(f"job_samples is from 1, and job_samples + group_size - 1 at most {SET_RECORDS}")


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def attempt_of(report: dict) -> dict | None:
    """The attempt of a report row: its commit, its sibling group, its calls and the artifacts that served them. The
    calls are those of the conversation that each referenced call ends, in reference order and each once, or None when
    the scenario no longer keeps one of them. ``metadata.coral.calls`` names the attempt's own calls: the others of its
    conversations are of earlier attempts, which have scores of their own. None for a report that is no graded CORAL
    attempt: without a finite score or a commit hash, or that the scenario no longer keeps; and for an attempt whose
    conversations have different tools, as one sample has one list of tools."""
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
    attempt = {
        "report": report["agent_record_id"],
        "commit": coral["commit_hash"],
        "parent": parent if isinstance(parent, str) and parent else ROOT_GROUP,
        "calls": None,
        "artifacts": set(),
    }
    ends = [kept_record(reference) for reference in report["references"]]
    own = coral.get("calls")
    if any(end is None for end in ends):
        return attempt
    calls = [call for end in ends for call in end["trajectory"] if not isinstance(own, list) or call["record"] in own]
    if not calls or not all(call["kept"] for call in calls):
        return attempt
    # The calls of one conversation have the same tools, those of the call that ends it. Reef compares the tools as
    # JSON text, in which true and 1 differ, unlike in Python.
    tools = {json.dumps(end["payload"].get("tools") or None, sort_keys=True) for end in ends}
    if len(tools) > 1:
        return None
    # A dict keeps the order, and each call once.
    attempt["calls"] = list(dict.fromkeys(call["record"] for call in calls))
    attempt["artifacts"] = {call["artifact_id"] for call in calls}
    return attempt


def served_versions() -> list[str]:
    """The versions that the rounds of this run found serving, oldest first, the serving one last: at most
    ``max_artifact_lag + 1`` of them. Empty while the runtime has none: no sample is stale then."""
    versions = list(reef.state.get("versions", []))
    serving = reef.round.serving_artifact
    if serving is not None and (not versions or versions[-1] != serving):
        versions.append(serving)
    return versions[-(max_artifact_lag + 1) :]


def fresh(attempt: dict, versions: list[str]) -> bool:
    """Whether each call of ``attempt`` is of one of ``versions``. Without a known serving version, no attempt is
    stale; nor is one without its calls, which does not train."""
    return not versions or attempt["artifacts"] <= set(versions)


def group_trains(group: list[dict], versions: list[str]) -> bool:
    """Whether the complete group ``group`` trains: the scenario keeps each call of its attempts, one artifact served
    them all, one of ``versions``, and one set holds their calls. The scores of attempts of several versions do not
    compare."""
    if any(attempt["calls"] is None or not fresh(attempt, versions) for attempt in group):
        return False
    artifacts = set().union(*(attempt["artifacts"] for attempt in group))
    if len(artifacts - {None}) > 1:
        return False
    calls = sum(len(attempt["calls"]) for attempt in group)
    if calls > SET_CALLS:
        commits = ", ".join(attempt["commit"] for attempt in group)
        print(f"the group of {commits} does not train: its {calls} calls are more than the {SET_CALLS} of one set")
    return calls <= SET_CALLS


def fewest_reports(ready: int, open_groups: dict[str, list[dict]]) -> int:
    """The fewest reports after which complete groups can hold ``job_samples`` attempts, from ``ready`` attempts in
    complete groups: a report completes at most one group, the fullest open groups first, then new groups."""
    reports = 0
    for missing in sorted(group_size - len(group) for group in open_groups.values()):
        if ready >= job_samples:
            return reports
        reports, ready = reports + missing, ready + group_size
    while ready < job_samples:
        reports, ready = reports + group_size, ready + group_size
    return reports


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
    ``through``, the sequence of the last report that a job took, and the versions that served."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
    versions = plan["versions"] = served_versions()
    # The cursor before this round: a round whose set misses an attempt reads its groups again from here.
    plan["from"] = plan["through"]
    training_key = reef.state.get("training")
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            # The next round opens when the job ends; this one only waits on.
            return {**plan, "wait": training_key}
        if training.state == "finished" and training.artifact_id is not None:
            # The candidate serves once Reef decides this round, and the next job trains on from it. The next round
            # chooses the reports of that job, against the version that serves then.
            return {**plan, "propose": training.artifact_id}
    # The open group of each parent, its attempts in arrival order, and the records of the complete groups that train.
    # A group's name is its parent and its number among the parent's groups.
    open_groups: dict[str, list[dict]] = {}
    numbers: dict[str, int] = {}
    ready: list[dict] = []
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
        if not group_trains(group, versions):
            continue
        name = f"{attempt['parent']}#{index}"
        ready.extend(
            {"agent_record_id": member["report"], "calls": member["calls"], "group": name} for member in group
        )
        if len(ready) >= job_samples:
            plan["train"], plan["through"] = ready, plan["read"]
            return plan
    # An open group with a stale attempt does not train once it is complete.
    can_train = {
        parent: group for parent, group in open_groups.items() if all(fresh(attempt, versions) for attempt in group)
    }
    plan["missing"] = fewest_reports(len(ready), can_train)
    return plan


def sets_of(records: list[dict]) -> list[list[dict]]:
    """``records``, whose groups each stand together, as the records of the fewest sets in order that hold at most
    ``SET_CALLS`` calls each. A group is never split, and one group alone fits (``group_trains``)."""
    sets: list[list[dict]] = [[]]
    calls = 0
    for _, members in groupby(records, key=itemgetter("group")):
        group = list(members)
        size = sum(len(member["calls"]) for member in group)
        if calls + size > SET_CALLS:
            sets.append([])
            calls = 0
        sets[-1].extend(group)
        calls += size
    return sets


plan = reef.state.get(f"round-{number}")
if plan is None:
    plan = make_plan()
    if plan["train"] is not None:
        # One state value holds the calls of one set, and not those of every job. The plan comes last, with their
        # number.
        planned = sets_of(plan["train"])
        for index, records in enumerate(planned):
            reef.state.set(f"round-{number}-set-{index}", records)
        plan["train"] = len(planned)
    reef.state.set(f"round-{number}", plan)

if plan.get("wait") is not None:
    reef.resume_when(done=plan["wait"])
    raise SystemExit(0)
if plan["propose"] is not None:
    reef.propose(plan["propose"])
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once the reports after the cursor can fill a job.
    reef.resume_when(new_records=fewest_reports(0, {}), after_sequence=plan["through"], request_type="report")
    raise SystemExit(0)
if plan["train"] is None:
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once a report came after the last one read for each attempt that the job is missing, and
    # reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
    raise SystemExit(0)
# Each record names its group: the training job compares the rewards within each.
made = [
    reef.register_set(reef.state.get(f"round-{number}-set-{index}"), key=f"round-{number}-groups-{index}")
    for index in range(plan["train"])
]
if any(one.trajectory_count != one.records for one in made):
    # Some of the attempts gave no sample, such as reports that retention removed (made.skipped): a part of a group
    # does not train. The cursor stays, and the next round opens at once: it reads the groups again without
    # them, and trains the complete ones.
    reef.state.update(training=None, through=plan["from"], versions=plan["versions"])
    reef.resume_when(at=time.time())
else:
    reef.train(key=f"round-{number}-job", sets=made, objective="tttd", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], versions=plan["versions"])
    reef.resume_when(done=f"round-{number}-job")
