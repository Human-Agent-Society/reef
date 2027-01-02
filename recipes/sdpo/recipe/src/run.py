#!/usr/bin/env python3
"""One round of the SDPO recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves once Reef decides the round. The round that
   proposes starts no job: the next round finds the new version as its serving artifact.
2. Read the reports after the cursor, the last report that a job took, with the place of each in its step's grid:
   its step, its group (the question) and its rollout (the attempt). A stale attempt takes no place: one whose call
   no version made that served at most ``max_artifact_lag`` versions before the serving one. So a step with such an
   attempt does not train, in whole or in part. Once one step holds an attempt at each place, one artifact sampled
   all of them, and the attempts at each question had one request, write each attempt's teacher request: the
   question, then the reply of the first correct sibling, in the SDPO reference's reprompt template. An attempt
   whose teacher would read nothing more than the student has the weight 0. Register the step with these requests
   and train the built-in ``sdpo`` objective on it, then move the cursor past the last report read. The reports of a
   step that did not complete before it are left: they are of an older version. The next round opens when the job
   ends; without a job, it opens when a report came after the last one read for each place that the most complete
   step is missing, and reads again from the cursor.

The script keeps the cursor and the versions that served from one round to the next, no record ID: retention may
remove records, and the next round reads what the scenario still keeps. A round that fails runs again as its next
attempt. The round's plan is kept in the script's state the first time, so an attempt repeats the same calls with
the same keys, and Reef answers each repeat with what the first call did.
"""

import math
import re

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The teacher's final user message, from the SDPO reference (lasgroup/SDPO at 7c457fc1b1f6,
#: verl/trainer/config/sdpo.yaml).
REPROMPT_TEMPLATE = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
SOLUTION_TEMPLATE = "\nCorrect solution:\n\n{successful_previous_attempt}"
FEEDBACK_TEMPLATE = "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}"
THINKING_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
#: The most records that one register_set takes: the largest grid.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
groups_per_step = int(config.get("groups_per_step", 32))
rollouts_per_group = int(config.get("rollouts_per_group", 8))
max_teacher_prompt_tokens = int(config.get("max_teacher_prompt_tokens", 10240))
max_teacher_tokens = int(config.get("max_teacher_tokens", 18944))
success_reward_threshold = float(config.get("success_reward_threshold", 0.5))
allow_own_success = bool(config.get("allow_own_success_as_demonstration", False))
remove_thinking = bool(config.get("remove_thinking_from_demonstration", True))
include_feedback = bool(config.get("include_environment_feedback", False))
feedback_only_without_solution = bool(config.get("environment_feedback_only_without_solution", True))
max_artifact_lag = int(config.get("max_artifact_lag", 0))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if max_artifact_lag < 0:
    raise SystemExit("max_artifact_lag is from 0")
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


def attempt_of(report_id: str) -> dict | None:
    """The attempt of the report ``report_id``: its place, score, feedback and call (``{messages, tools, reply}`` as
    Reef's chat template reads it, and its artifact); None for a report that the scenario no longer keeps, or that is
    no attempt of this grid: without a finite score, of several calls, out of the grid, or whose call has no reply or
    does not end with the user's question."""
    report = kept_record(report_id)
    if report is None:
        return None
    score = report.get("score")
    if not isinstance(score, int | float) or isinstance(score, bool) or not math.isfinite(score):
        return None
    if len(report["references"]) != 1:
        return None
    metadata = report["payload"].get("metadata") or {}
    step, group, rollout = (coordinate(metadata.get(name)) for name in ("step", "group", "rollout"))
    if step is None or group is None or rollout is None:
        return None
    if not (0 <= group < groups_per_step and 0 <= rollout < rollouts_per_group):
        return None
    called = kept_record(report["references"][0])
    if called is None:
        return None
    call = called.get("call")
    if call is None or not call["messages"] or call["messages"][-1].get("role") != "user":
        return None
    feedback = metadata.get("teacher_context")
    return {
        "report": report_id,
        "step": step,
        "place": (group, rollout),
        "score": float(score),
        "feedback": feedback if isinstance(feedback, str) else "",
        "artifact": called.get("artifact_id"),
        "call": call,
    }


def served_versions() -> list[str]:
    """The versions that the rounds of this run found serving, oldest first, the serving one last: at most
    ``max_artifact_lag + 1`` of them. Empty while the runtime has none: no sample is stale then."""
    versions = list(reef.state.get("versions", []))
    serving = reef.round.serving_artifact
    if serving is not None and (not versions or versions[-1] != serving):
        versions.append(serving)
    return versions[-(max_artifact_lag + 1) :]


def step_trains(attempts: dict) -> bool:
    """Whether a complete step trains: one artifact sampled each attempt, and the attempts at each question had one
    request, so that a correct attempt is a demonstration for the others."""
    if len({attempt["artifact"] for attempt in attempts.values()}) != 1 or None in {
        attempt["artifact"] for attempt in attempts.values()
    }:
        return False
    for group in range(groups_per_step):
        requests = [
            (attempts[group, rollout]["call"]["messages"], attempts[group, rollout]["call"]["tools"])
            for rollout in range(rollouts_per_group)
        ]
        if any(request != requests[0] for request in requests):
            return False
    return True


def teacher_records(attempts: dict) -> list[dict]:
    """The records of a complete step, by question and then by attempt, each with its teacher request and weight."""
    records = []
    for group in range(groups_per_step):
        siblings = [attempts[group, rollout] for rollout in range(rollouts_per_group)]
        for attempt in siblings:
            # 1. The demonstration: the reply of the first correct sibling, when the question has one.
            solution = None
            for sibling in siblings:
                if sibling["score"] < success_reward_threshold or (sibling is attempt and not allow_own_success):
                    continue
                reply = sibling["call"]["reply"]
                solution = THINKING_BLOCK.sub("", reply) if remove_thinking else reply
                break
            # 2. The environment's feedback on this attempt, when enabled; by default only without a demonstration.
            feedback = attempt["feedback"] if include_feedback and attempt["feedback"] else None
            if solution is not None and feedback_only_without_solution:
                feedback = None
            # 3. The teacher reads the student's request with a new final user message. Without a demonstration and
            #    without feedback, it reads what the student read, and the attempt has the weight 0.
            messages = attempt["call"]["messages"]
            active = solution is not None or feedback is not None
            if active:
                prompt = REPROMPT_TEMPLATE.format(
                    prompt=messages[-1]["content"],
                    solution=(
                        "" if solution is None else SOLUTION_TEMPLATE.format(successful_previous_attempt=solution)
                    ),
                    feedback="" if feedback is None else FEEDBACK_TEMPLATE.format(feedback_raw=feedback),
                )
                messages = [*messages[:-1], {"role": "user", "content": prompt}]
            teacher = {
                "messages": messages,
                "tools": attempt["call"]["tools"],
                "max_prompt_tokens": max_teacher_prompt_tokens,
                "max_tokens": max_teacher_tokens,
            }
            records.append({"agent_record_id": attempt["report"], "teacher": teacher, "weight": float(active)})
    return records


def make_plan() -> tuple[dict, dict]:
    """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
    ``through``, the sequence of the last report that a job took, and the versions that served. Then the attempts of
    the step that trains, by place; empty without one."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
    versions = plan["versions"] = served_versions()
    training_key = reef.state.get("training")
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            # The next round opens when the job ends; this one only waits on.
            return {**plan, "wait": training_key}, {}
        if training.state == "finished" and training.artifact_id is not None:
            # The candidate serves once Reef decides this round, and the next job trains on from it. The next round
            # chooses the reports of that job, against the version that serves then.
            return {**plan, "propose": training.artifact_id}, {}
    # The attempt at each place of each step's grid, by step; the first report of a place counts.
    steps: dict[int, dict[tuple[int, int], dict]] = {}
    # The complete steps that do not train: they never will.
    failed: set[int] = set()
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        attempt = attempt_of(report["agent_record_id"])
        if attempt is None or attempt["step"] in failed:
            continue
        if versions and attempt["artifact"] not in versions:
            # A stale attempt takes no place: a step that an older version sampled does not complete.
            continue
        attempts = steps.setdefault(attempt["step"], {})
        attempts.setdefault(attempt["place"], attempt)
        if len(attempts) < groups_per_step * rollouts_per_group:
            continue
        if not step_trains(attempts):
            failed.add(attempt["step"])
            continue
        # The plan keeps the step's reports, by question and then by attempt: each attempt of the round writes the
        # same teacher requests of them again, as a plan of their texts would be too large to keep.
        plan["train"] = [attempts[group, rollout]["report"] for group, rollout in sorted(attempts)]
        plan["through"] = plan["read"]
        return plan, attempts
    most = max((len(attempts) for step, attempts in steps.items() if step not in failed), default=0)
    plan["missing"] = groups_per_step * rollouts_per_group - most
    return plan, {}


plan = reef.state.get(f"round-{number}")
attempts: dict = {}
if plan is None:
    plan, attempts = make_plan()
    reef.state.set(f"round-{number}", plan)

if plan.get("wait") is not None:
    reef.resume_when(done=plan["wait"])
    raise SystemExit(0)
if plan["propose"] is not None:
    reef.propose(plan["propose"])
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once the reports after the cursor can fill a job.
    reef.resume_when(
        new_records=groups_per_step * rollouts_per_group, after_sequence=plan["through"], request_type="report"
    )
    raise SystemExit(0)
made = None
if plan["train"] is not None:
    # An attempt that stopped after the registration left the set, also when retention removed a report since.
    made = reef.registered_set(f"round-{number}-step")
if plan["train"] is not None and made is None:
    # An attempt of the round that found the plan of an earlier one reads the step's reports again.
    for report_id in plan["train"] if not attempts else ():
        attempt = attempt_of(report_id)
        if attempt is not None:
            attempts[attempt["place"]] = attempt
    if len(attempts) == len(plan["train"]):
        # Each record names its teacher request and weight: the report gives the trajectory of its call, with its
        # score.
        made = reef.register_set(teacher_records(attempts), key=f"round-{number}-step")
    else:
        # Retention removed a report of the step since the round planned: the step no longer trains.
        plan = {**plan, "train": None, "missing": groups_per_step * rollouts_per_group, "read": plan["through"]}
if made is None:
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once a report came after the last one read for each place that the most complete step is
    # missing, and reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif made.trajectory_count != made.records:
    # Reef made no sample of some of the step's reports, such as of reports that retention removed (made.skipped): a
    # part of a step does not train. The cursor moves past the step all the same.
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    reef.resume_when(
        new_records=groups_per_step * rollouts_per_group, after_sequence=plan["through"], request_type="report"
    )
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="sdpo", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], versions=plan["versions"])
    reef.resume_when(done=f"round-{number}-job")
