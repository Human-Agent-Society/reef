#!/usr/bin/env python3
"""One round of the SDFT recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves once Reef decides the round. The round that
   proposes starts no job: the next round finds the new version as its serving artifact.
2. Take the next ``job_samples`` reports after the cursor, the last report that a job took, oldest first, without
   the stale ones: those whose call no version made that served at most ``max_artifact_lag`` versions before the
   serving one. Each report references the model's answer and carries the client's demonstration
   (``metadata.teacher_context``). Write the teacher request of each: the question with the demonstration added, in
   the SDFT reference's template. Register the reports with these requests, each one sample: the model's own answer,
   which the teacher scores. Train the built-in ``sdft`` objective on them, and move the cursor past them. A report
   that does not train, such as one without a single call, is left out. The next round opens when the job ends;
   without a job, it opens when a report came after the last one read for each report that is missing, and reads
   again from the cursor.

A report without a demonstration teaches nothing: its teacher would read the student's own question. It takes no place
in a job, and the cursor moves past it. The title of the job's trajectory set gives the number of these reports. When
the first ``job_samples`` reports of the run all have no demonstration, the run ends with that reason. After one report
with a demonstration, the run goes on.

The script keeps the cursor and the versions that served from one round to the next, no record ID: retention may
remove records, and the next round reads what the scenario still keeps. A round that fails runs again as its next
attempt. The round's plan and the sets that it registered are kept in the script's state the first time, so an
attempt repeats the same calls with the same keys, and Reef answers each repeat with what the first call did.
"""

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The demonstration block of the teacher's request, from the SDFT reference (idanshen/Self-Distillation at
#: d77573212fa0, main.py).
DEMONSTRATION_TEMPLATE = (
    "This is an example for a response to the question:\n{demonstration}\n\n"
    "Now answer with a response of your own, including the thinking process."
)
#: The most records that one register_set takes.
SET_RECORDS = 1000
#: The most characters of a report's ID in a title or a reason. The client chooses the ID, and Reef limits both texts.
ID_CHARACTERS = 200

reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 4))
max_teacher_tokens = int(config.get("max_teacher_tokens", 0))
max_artifact_lag = int(config.get("max_artifact_lag", 0))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if max_artifact_lag < 0:
    raise SystemExit("max_artifact_lag is from 0")


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its payload, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def has_demonstration(report: dict) -> bool:
    """Whether the client's demonstration in the record ``report``, ``metadata.teacher_context``, is a text that is not
    blank."""
    metadata = report["payload"].get("metadata")
    demonstration = metadata.get("teacher_context") if isinstance(metadata, dict) else None
    return isinstance(demonstration, str) and bool(demonstration.strip())


def served_versions() -> list[str]:
    """The versions that the rounds of this run found serving, oldest first, the serving one last: at most
    ``max_artifact_lag + 1`` of them. Empty while the runtime has none: no sample is stale then."""
    versions = list(reef.state.get("versions", []))
    serving = reef.round.serving_artifact
    if serving is not None and (not versions or versions[-1] != serving):
        versions.append(serving)
    return versions[-(max_artifact_lag + 1) :]


def stale(report: dict, versions: list[str]) -> bool:
    """Whether another version than ``versions`` made the call of ``report``, or an unknown one. A report that does
    not reference one call, or whose call the scenario no longer keeps, is not stale: it is left out later."""
    if not versions or len(report["references"]) != 1:
        return False
    called = kept_record(report["references"][0])
    return called is not None and called.get("artifact_id") not in versions


def teacher_messages(messages: list[dict], demonstration: str) -> list[dict]:
    """The student's request ``messages`` with the demonstration block at the end of the final user message, as the
    reference rewrites the question. A request that ends with another message, such as a tool result, gets the block
    as a new user message, so that the demonstration still comes right before the reply."""
    # str.replace: a demonstration may hold braces.
    block = DEMONSTRATION_TEMPLATE.replace("{demonstration}", demonstration)
    if messages and messages[-1]["role"] == "user":
        question = messages[-1]["content"]
        return [*messages[:-1], {**messages[-1], "content": f"{question}\n\n{block}" if question else block}]
    return [*messages, {"role": "user", "content": block}]


def teacher_records(report_ids: list[str]) -> tuple[list[dict], int]:
    """The records of the reports ``report_ids`` that train, each with its teacher request, and the number of the
    reports that the scenario no longer keeps, or whose call it no longer keeps. Each report has a demonstration. It
    does not train when it does not reference exactly one call, or when that call has no reply."""
    records = []
    gone = 0
    for report_id in report_ids:
        report = kept_record(report_id)
        if report is None:
            gone += 1
            continue
        if len(report["references"]) != 1:
            continue
        called = kept_record(report["references"][0])
        if called is None:
            gone += 1
            continue
        call = called["call"]
        if call is None:
            continue
        teacher = {
            "messages": teacher_messages(call["messages"], report["payload"]["metadata"]["teacher_context"]),
            "tools": call["tools"],
            "max_tokens": max_teacher_tokens,
        }
        # A job needs a reward for each sample. The teacher's distribution is the training signal, not the reward.
        reward = 0.0 if report["score"] is None else report["score"]
        records.append({"agent_record_id": report_id, "teacher": teacher, "reward": reward})
    return records, gone


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the key of the last job, the versions that
    served, and what the run knows of its reports:

    - ``through``: the cursor, the sequence of the last report that a job took or that the rounds passed;
    - ``undemonstrated``: the number of the reports without a demonstration up to the cursor, since those that the last
      job counted, and the ID of the first one;
    - ``demonstrated``: whether a report that the run read had a demonstration. Until then, no report waits for a job,
      so ``undemonstrated`` counts every report of the run."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
    plan["undemonstrated"] = reef.state.get("undemonstrated", [0, None])
    plan["demonstrated"] = reef.state.get("demonstrated", False)
    versions = plan["versions"] = served_versions()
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
    reports: list[str] = []
    count, first = plan["undemonstrated"]
    # Whether the cursor stays: a report after it may still train in a later job.
    held = False
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        kept = kept_record(report["agent_record_id"])
        if kept is None:
            # Retention removed it since the list was read.
            continue
        if not has_demonstration(kept):
            count, first = count + 1, first or report["agent_record_id"][:ID_CHARACTERS]
            if not held:
                plan["through"], plan["undemonstrated"] = plan["read"], [count, first]
            continue
        plan["demonstrated"] = held = True
        if stale(report, versions):
            continue
        reports.append(report["agent_record_id"])
        if len(reports) == job_samples:
            # The job takes these reports: the cursor moves past the last one, and the next round reads on from it.
            plan["train"], plan["through"], plan["undemonstrated"] = reports, plan["read"], [count, first]
            return plan
    # How many more reports the run needs: for a job, or to end while no report has a demonstration.
    plan["missing"] = job_samples - (len(reports) if plan["demonstrated"] else count)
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
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once the reports after the cursor can fill a job.
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
    raise SystemExit(0)
undemonstrated, first_undemonstrated = plan["undemonstrated"]
without = f"{undemonstrated} without a demonstration in metadata.teacher_context, the first {first_undemonstrated}"
if undemonstrated:
    print(f"reports left out: {without}")
if plan["train"] is None and plan["missing"] <= 0:
    reef.finish(
        f"no report has a demonstration, so nothing trains; reports left out: {without}. Send reports with the "
        "demonstration, then start the recipe again"
    )
    raise SystemExit(0)
if plan["train"] is not None and "sets" not in plan:
    # The key of each set, kept before its registration: an attempt that stopped after it finds the set by the key.
    keys = plan.setdefault("keys", [])
    sets = []
    # register_set takes at most SET_RECORDS records: a larger job registers several sets.
    for index, start in enumerate(range(0, len(plan["train"]), SET_RECORDS)):
        made = reef.registered_set(keys[index]) if index < len(keys) else None
        if made is None:
            records, gone = teacher_records(plan["train"][start : start + SET_RECORDS])
            # A key names one request. An attempt that finds fewer reports than the one before makes another request.
            keys[index : index + 1] = [f"round-{number}-reports-{index}" + (f"-without-{gone}" if gone else "")]
            reef.state.set(f"round-{number}", plan)
            if not records:
                continue
            title = f"{keys[index]}; reports left out: {without}" if undemonstrated else None
            made = reef.register_set(records, key=keys[index], title=title)
        if made.trajectory_count > 0:
            sets.append(made.name)
    # Kept before the job starts, so that each attempt starts the same job, also when retention removes a report.
    plan["sets"] = sets
    reef.state.set(f"round-{number}", plan)
# The counts up to the cursor; a job that starts takes them into its title.
known = {key: plan[key] for key in ("through", "undemonstrated", "demonstrated", "versions")}
if plan["train"] is None:
    reef.state.update(training=None, **known)
    # The next round opens once a report came after the last one read for each report that is missing, and reads
    # again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif not plan["sets"]:
    # No report trains, such as reports of a call without a reply, or that retention removed. The cursor moves past
    # them all the same.
    reef.state.update(training=None, **known)
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=plan["sets"], objective="sdft", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", **known | {"undemonstrated": [0, None]})
    reef.resume_when(done=f"round-{number}-job")
