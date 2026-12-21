#!/usr/bin/env python3
"""One round of the SDPO recipe.

Each round does two things, in this order:

1. When the round before started a training job, propose its artifact once the job finished. A recipe without tests
   serves the last candidate of a round, so each new version serves.
2. Read the reports after the cursor, the last report that a job took, with the grid coordinates of each: its step,
   its group (the question) and its rollout (the attempt). Once one step holds an attempt at each place of the grid,
   register its reports with Reef's built-in ``GridSamples`` and ``SiblingDemonstrationJobData``: each attempt
   becomes one sample, whose teacher reads the question with a correct sibling's response. Train the built-in
   ``sdpo`` objective on them, and move the cursor past the last report read. The reports of a step that did not
   complete before it are left: they are of an older version. The next round opens when the job ends; without a
   job, it opens when a report came after the last one read for each place that the most complete step is missing,
   and reads again from the cursor.

The script keeps only the cursor from one round to the next, no record ID: retention may remove records, and the
next round reads what the scenario still keeps. A round that fails runs again as its next attempt. The round's plan
is kept in the script's state the first time, so an attempt repeats the same calls with the same keys, and Reef
answers each repeat with what the first call did.
"""

from reef_client.recipe import Reef

#: The built-in samples class, report type and job data class of SDPO, which Reef runs on the reports of a step.
SAMPLES = "reef.plugins.samples:GridSamples"
REPORT = "reef.plugins.samples:GridRolloutReport"
JOBS = "reef.plugins.samples:SiblingDemonstrationJobData"
#: The most records that one register_set takes: the largest grid.
SET_RECORDS = 1000

reef = Reef.from_env()
config = reef.config
groups_per_step = int(config.get("groups_per_step", 32))
rollouts_per_group = int(config.get("rollouts_per_group", 8))
samples_config = {
    "groups_per_step": groups_per_step,
    "rollouts_per_group": rollouts_per_group,
    "max_teacher_prompt_tokens": int(config.get("max_teacher_prompt_tokens", 10240)),
    "max_teacher_tokens": int(config.get("max_teacher_tokens", 18944)),
}
jobs_config = dict(config.get("jobs_config", {}))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if groups_per_step * rollouts_per_group > SET_RECORDS:
    # Reef checks a step as a whole, so one set holds the whole grid.
    raise SystemExit(f"groups_per_step times rollouts_per_group is at most {SET_RECORDS}, the records of one set")


def coordinate(value: object) -> int | None:
    """A grid coordinate of a report: an integral number as an int, such as 3 or 3.0; None for another value, a bool
    included."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not float(value).is_integer():
        return None
    return int(value)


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
    steps: dict[int, dict[tuple[int, int], str]] = {}
    # The last report read: a round without a job waits for reports after it.
    plan["read"] = plan["through"]
    for report in reef.records(after_sequence=plan["through"], request_type="report"):
        plan["read"] = report["sequence"]
        metadata = reef.record(report["agent_record_id"])["payload"].get("metadata") or {}
        step, group, rollout = (coordinate(metadata.get(name)) for name in ("step", "group", "rollout"))
        if step is None or group is None or rollout is None:
            # Reef refuses such a report when it comes; one of another kind trains nothing here.
            continue
        if not (0 <= group < groups_per_step and 0 <= rollout < rollouts_per_group):
            continue
        places = steps.setdefault(step, {})
        places.setdefault((group, rollout), report["agent_record_id"])
        if len(places) == groups_per_step * rollouts_per_group:
            # The step is complete: the job takes its reports, question by question.
            plan["train"] = [
                [places[group, rollout] for rollout in range(rollouts_per_group)] for group in range(groups_per_step)
            ]
            plan["through"] = plan["read"]
            return plan
    most = max((len(places) for places in steps.values()), default=0)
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
    # One set holds the step's grid: Reef checks the step as a whole, as its samples stage does. A step whose calls
    # name more than one artifact, or whose attempts at a question differ in their request, trains nothing.
    made = reef.register_set(
        [report_id for attempts in plan["train"] for report_id in attempts],
        key=f"round-{number}-grid",
        samples=SAMPLES,
        samples_config=samples_config,
        report=REPORT,
        jobs=JOBS,
        jobs_config=jobs_config,
    )
if made is None:
    reef.state.update(training=None, through=plan["through"])
    # The next round opens once a report came after the last one read for each place that the most complete step is
    # missing, and reads again from the cursor.
    reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
elif made.trajectory_count == 0:
    # Reef made no sample of the step, such as of a step that failed its check or whose reports retention removed
    # (made.skipped). The cursor moves past them all the same.
    reef.state.update(training=None, through=plan["through"])
    grid = groups_per_step * rollouts_per_group
    reef.resume_when(new_records=grid, after_sequence=plan["through"], request_type="report")
else:
    reef.train(key=f"round-{number}-job", sets=[made], objective="sdpo", parameters=job_parameters)
    reef.state.update(training=f"round-{number}-job", through=plan["through"])
    reef.resume_when(done=f"round-{number}-job")
