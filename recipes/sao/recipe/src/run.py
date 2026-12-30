#!/usr/bin/env python3
"""One round of the SAO recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves once Reef decides the round; the next round finds
   it as its serving artifact, and the script adds it to the versions that it keeps in its state.
2. Read the reports after the cursor, the last report that a job took. Each report is one rollout with its score. A
   rollout trains when the version of its last call is one of the versions that served, at most ``max_artifact_lag``
   versions before the serving one; an older rollout, or one of an unknown version, is left. So is a rollout whose
   last call ended abnormally, such as at its token limit: Reef does not train such a reply. Take the next
   ``job_samples`` rollouts that train and register them, each one sample: the reply of its last call, with the
   messages before it as context and its score as its reward. Train the built-in ``sao`` objective on them, and move
   the cursor past the last of them. The next round opens when the job ends; without a job, it opens when a report came
   after the last one read for each rollout that the job is missing, and reads again from the cursor.

The script keeps the cursor and the versions that served from one round to the next, no record ID: retention may
remove records, and the next round reads what the scenario still keeps. A round that fails runs again as its next
attempt. The round's plan is kept in the script's state the first time, so an attempt repeats the same calls with the
same keys, and Reef answers each repeat with what the first call did.
"""

import math

from reef_client import ReefClientError
from reef_client.recipe import Reef
from replies import ended_normally

#: The most records that one register_set takes.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 8))
max_artifact_lag = int(config.get("max_artifact_lag", 64))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if not 1 <= job_samples <= SET_RECORDS or max_artifact_lag < 0:
    raise SystemExit(f"job_samples is from 1 to {SET_RECORDS}, and max_artifact_lag from 0")


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def served_versions() -> list[str]:
    """The versions that served, oldest first, the serving one last: at most ``max_artifact_lag + 1`` of them."""
    versions = list(reef.state.get("versions", []))
    serving = reef.round.serving_artifact
    if serving is not None and (not versions or versions[-1] != serving):
        versions.append(serving)
    return versions[-(max_artifact_lag + 1) :]


def trains(report: dict, versions: list[str]) -> bool:
    """Whether the rollout of ``report`` trains: a finite score, one conversation, whose last call the report
    references, a reply of that call that ended normally, and the version of that call at most ``max_artifact_lag``
    versions before the serving one. Without a known serving version, no rollout is stale."""
    score = report.get("score")
    if not isinstance(score, int | float) or isinstance(score, bool) or not math.isfinite(score):
        return False
    if len(report["references"]) != 1:
        return False
    called = kept_record(report["references"][0])
    if called is None or not ended_normally(called["payload"].get("response")):
        return False
    return not versions or called.get("artifact_id") in versions


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the key of the last job, the cursor,
    ``through``, the sequence of the last report that a job took, and the versions that served."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
    versions = served_versions()
    training_key = reef.state.get("training")
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            # The next round opens when the job ends; this one only waits on.
            return {**plan, "wait": training_key}
        if training.state == "finished" and training.artifact_id is not None:
            # The candidate serves only once Reef decides the round: the rollouts of this round are chosen against
            # the versions that serve now, and the candidate joins them in the next round, as its serving artifact.
            plan["propose"] = training.artifact_id
    plan["versions"] = versions
    rollouts: list[dict] = []
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        if not trains(report, versions):
            continue
        # Only the reply of the last call trains: the earlier calls of the conversation may have scores of their own.
        rollouts.append({"agent_record_id": report["agent_record_id"], "calls": report["references"]})
        if len(rollouts) == job_samples:
            # The job takes these rollouts: the cursor moves past the last one, and the next round reads on from it.
            plan["train"], plan["through"] = rollouts, plan["read"]
            return plan
    plan["missing"] = job_samples - len(rollouts)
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
    made = reef.register_set(plan["train"], key=f"round-{number}-rollouts")
if made is None:
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once a report came after the last one read for each rollout that the job is missing, and
    # reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif made.trajectory_count == 0:
    # No rollout gave a sample, such as reports that retention removed (made.skipped). The cursor moves past them all
    # the same.
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="sao", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], versions=plan["versions"])
    reef.resume_when(done=f"round-{number}-job")
