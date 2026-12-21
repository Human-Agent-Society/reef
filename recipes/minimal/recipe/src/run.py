#!/usr/bin/env python3
"""One round of the minimal recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Read the reports that came since the last round read. When at least ``job_samples`` runs scored ``min_score`` or
   more, with those that passed before and wait, register them as a trajectory set and train the built-in ``sft``
   objective on it. The next round opens when the job ends; without a job, it opens when a report came for each run
   that is missing.

A round that fails runs again as its next attempt. The round's plan is kept in the script's state the first time,
so an attempt repeats the same calls with the same keys, and Reef answers each repeat with what the first call did.
"""

from reef_client.recipe import Reef

reef = Reef.from_env()
config = reef.config
min_score = float(config.get("min_score", 1.0))
job_samples = int(config.get("job_samples", 4))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round


def make_plan() -> dict:
    """What this round does, from the state that the rounds before left: the cursor, ``through``, the sequence of the
    last report that a round read, and ``pending``, the reports that passed and wait for a job."""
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
    reports = list(reef.records(after_sequence=plan["through"], request_type="report"))
    passed = plan["pending"] + [
        report["agent_record_id"] for report in reports if (report.get("score") or 0) >= min_score
    ]
    if reports:
        # The cursor moves past every report read: the ones that passed wait in ``pending``.
        plan["through"] = reports[-1]["sequence"]
    if len(passed) >= job_samples:
        plan["train"], plan["pending"] = passed, []
    else:
        plan["pending"] = passed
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
if plan["train"] is None:
    reef.state.update(training=None, through=plan["through"], pending=plan["pending"])
    # The next round opens once a report came after the cursor for each run that is missing. Retention removes the
    # oldest records first, so these reports are the last that it removes.
    missing = job_samples - len(plan["pending"])
    reef.resume_when(new_records=missing, after_sequence=plan["through"], request_type="report")
else:
    made = reef.register_set(plan["train"], key=f"round-{number}-runs")
    reef.train(key=f"round-{number}-job", sets=[made], objective="sft", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"], pending=[])
    reef.resume_when(done=f"round-{number}-job")
