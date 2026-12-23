#!/usr/bin/env python3
"""One round of the OPD recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves once Reef decides the round. The round that
   proposes starts no job: the next round finds the new version as its serving artifact.
2. Take the next ``job_samples`` reports after the cursor, the last report that a job took, oldest first, without
   the stale ones: those whose call no version made that served at most ``max_artifact_lag`` versions before the
   serving one. Each report references one call of the served model, with an empty ``metadata.teacher_context``.
   Register the reports, each one sample: the model's own call, whose sequence the deployment's teacher scores token
   by token. Train the built-in ``opd`` objective on them, and move the cursor past them. A report that brings a
   text for the teacher, or that does not reference exactly one call, is left out. The next round opens when the job
   ends; without a job, it opens when a report came after the last one read for each report that is missing, and
   reads again from the cursor.

The script keeps the cursor and the versions that served from one round to the next, no record ID: retention may
remove records, and the next round reads what the scenario still keeps. A round that fails runs again as its next
attempt. The round's plan is kept in the script's state the first time, so an attempt repeats the same calls with
the same keys, and Reef answers each repeat with what the first call did.
"""

from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The most records that one register_set takes.
SET_RECORDS = 1000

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


def trains(report_id: str) -> bool:
    """Whether the report ``report_id`` trains: the scenario keeps it, it references exactly one call, and its
    ``teacher_context`` is empty. The teacher reads what the student read: a report that brings a text for the teacher
    is another method's."""
    report = kept_record(report_id)
    if report is None:
        return False
    metadata = report["payload"].get("metadata")
    context = metadata.get("teacher_context", "") if isinstance(metadata, dict) else ""
    return context == "" and len(report["references"]) == 1


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
    ``through``, the sequence of the last report that a job took, and the versions that served."""
    plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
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
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        if stale(report, versions):
            continue
        reports.append(report["agent_record_id"])
        if len(reports) == job_samples:
            # The job takes these reports: the cursor moves past the last one, and the next round reads on from it.
            plan["train"] = [report_id for report_id in reports if trains(report_id)]
            plan["through"] = plan["read"]
            return plan
    plan["missing"] = job_samples - len(reports)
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
sets = []
if plan["train"] is not None:
    # register_set takes at most SET_RECORDS records: a larger job registers several sets.
    for start in range(0, len(plan["train"]), SET_RECORDS):
        records = [
            {
                "agent_record_id": report_id,
                # No messages: the teacher reads the student's own sequence, token for token.
                "teacher": {"messages": None, "max_tokens": max_teacher_tokens},
                # A job needs a reward for each sample. The teacher's distribution is the training signal.
                "reward": 0.0,
            }
            for report_id in plan["train"][start : start + SET_RECORDS]
        ]
        sets.append(reef.register_set(records, key=f"round-{number}-reports-{start // SET_RECORDS}"))
trained = [made for made in sets if made.trajectory_count > 0]
if plan["train"] is None:
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    # The next round opens once a report came after the last one read for each report that is missing, and reads
    # again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif not trained:
    # No report trains, such as reports whose teacher_context is not empty, or whose calls retention removed
    # (made.skipped). The cursor moves past them all the same.
    reef.state.update(training=None, through=plan["through"], versions=plan["versions"])
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=trained, objective="opd", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], versions=plan["versions"])
    reef.resume_when(done=f"round-{number}-job")
