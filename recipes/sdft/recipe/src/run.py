#!/usr/bin/env python3
"""One round of the SDFT recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Take the next ``job_samples`` reports, oldest first: those that wait from earlier rounds, then new ones. Each
   report references the model's answer and carries the client's demonstration (``metadata.teacher_context``). Reef's
   built-in ``DemonstrationSamples`` makes one sample of each: the model's own answer, whose teacher reads the
   question with the demonstration added. Train the built-in ``sdft`` objective on them. The next round opens when
   the job ends; without a job, it opens when a report came for each one that the next job is missing.

A round that fails runs again as its next attempt. The round's plan is kept in the script's state the first time,
so an attempt repeats the same calls with the same keys, and Reef answers each repeat with what the first call did.
"""

from reef_client.recipe import Reef

#: The built-in samples class and report type of SDFT, which Reef runs on the chosen reports.
SAMPLES = "reef.plugins.samples:DemonstrationSamples"
REPORT = "reef.plugins.samples:TeacherContextReport"

reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 4))
max_teacher_tokens = int(config.get("max_teacher_tokens", 0))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the cursor, ``through``, the sequence of the
    last report that a round read, and ``pending``, the reports that wait for a job, oldest first."""
    plan: dict = {
        "propose": None,
        "train": None,
        "through": reef.state.get("through", 0),
        "pending": reef.state.get("pending", []),
    }
    training_key = reef.state.get("training")
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            # The next round opens when the job ends; this one only waits on.
            return {**plan, "wait": training_key}
        if training.state == "finished" and training.artifact_id is not None:
            plan["propose"] = training.artifact_id
    pending = list(plan["pending"])
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        if len(pending) >= job_samples:
            break
        # The cursor moves past every report read: the ones that the job of this round does not take wait.
        pending.append(report["agent_record_id"])
        plan["through"] = report["sequence"]
    if len(pending) >= job_samples:
        plan["train"], pending = pending[:job_samples], pending[job_samples:]
    plan["pending"] = pending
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
    made = reef.register_set(
        plan["train"],
        key=f"round-{number}-reports",
        samples=SAMPLES,
        samples_config={"max_teacher_tokens": max_teacher_tokens},
        report=REPORT,
    )
if made is None or made.trajectory_count == 0:
    # No job: fewer than job_samples reports came, or Reef made no sample of them, such as of reports whose
    # teacher_context is no text (made.skipped).
    reef.state.update(training=None, through=plan["through"], pending=plan["pending"])
    # The next round opens once a report came after the cursor for each one that the next job is missing. Retention
    # removes the oldest records first, so these reports are the last that it removes.
    missing = job_samples - len(plan["pending"])
    reef.resume_when(new_records=max(1, missing), after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="sdft", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], pending=plan["pending"])
    reef.resume_when(done=f"round-{number}-job")
