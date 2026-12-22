#!/usr/bin/env python3
"""One round of the SDFT recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Take the next ``job_samples`` reports after the cursor, the last report that a job took, oldest first. Each
   report references the model's answer and carries the client's demonstration (``metadata.teacher_context``).
   Reef's built-in ``DemonstrationSamples`` makes one sample of each: the model's own answer, whose teacher reads
   the question with the demonstration added. Train the built-in ``sdft`` objective on them, and move the cursor
   past them. The next round opens when the job ends; without a job, it opens when a report came after the last
   one read for each report that is missing, and reads again from the cursor.

The script keeps only the cursor from one round to the next, no record ID: retention may remove records, and the
next round reads what the scenario still keeps. A round that fails runs again as its next attempt. The round's plan
is kept in the script's state the first time, so an attempt repeats the same calls with the same keys, and Reef
answers each repeat with what the first call did.
"""

from reef_client.recipe import Reef

#: The built-in samples class and report type of SDFT, which Reef runs on the chosen reports.
SAMPLES = "reef.plugins.samples:DemonstrationSamples"
REPORT = "reef.plugins.samples:TeacherContextReport"
#: The most records that one register_set takes.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 4))
max_teacher_tokens = int(config.get("max_teacher_tokens", 0))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round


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
    reports: list[str] = []
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        reports.append(report["agent_record_id"])
        if len(reports) == job_samples:
            # The job takes these reports: the cursor moves past the last one, and the next round reads on from it.
            plan["train"], plan["through"] = reports, plan["read"]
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
sets = []
if plan["train"] is not None:
    # register_set takes at most SET_RECORDS records: a larger job registers several sets.
    for start in range(0, len(plan["train"]), SET_RECORDS):
        made = reef.register_set(
            plan["train"][start : start + SET_RECORDS],
            key=f"round-{number}-reports-{start // SET_RECORDS}",
            samples=SAMPLES,
            samples_config={"max_teacher_tokens": max_teacher_tokens},
            report=REPORT,
        )
        sets.append(made)
trained = [made for made in sets if made.trajectory_count > 0]
if plan["train"] is None:
    reef.state.update(training=None, through=plan["through"])
    # The next round opens once a report came after the last one read for each report that is missing, and reads
    # again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif not trained:
    # Reef made no sample of the reports, such as of reports whose teacher_context is no text, or that retention
    # removed (made.skipped). The cursor moves past them all the same.
    reef.state.update(training=None, through=plan["through"])
    reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=trained, objective="sdft", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"])
    reef.resume_when(done=f"round-{number}-job")
