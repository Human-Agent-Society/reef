#!/usr/bin/env python3
"""One round of the AutoEnvScaling recipe, from seed tasks and variants of them.

A round waits for nothing. It looks at everything that is under way, does what can be done now, in this order, and says
what the next round waits for:

1. The job that runs: once it ended, place each task that trained for the first time against the pass-rate band, and
   keep a task outside it as a parent. Review the pool when a review is due, and propose the trained artifact. A recipe
   without tests serves it.
2. The next batch: while the pool has room, take ``count`` slots. The newest parents take up to ``variant_share`` of
   them, for one variant each, and the next seeds the others, in the order of their names. The contamination check may
   refuse a seed.
3. The batch: evaluate its seeds with Harbor's oracle agent. A seed whose solution scores below 1, as the solution of a
   converted TMax task does, which does nothing, passes. Another seed also runs with the nop agent, which must score
   below 1. For each variant, a coding agent, the Designer, writes the task in a sandbox of its own, over many rounds
   (``variants.py``). With a calibration, the policy that serves then runs the variant a few times (``calibration.py``),
   and meanwhile no other version is proposed. Once the last slot ends, the seeds and the variants that passed join the
   pool.
4. The next job: take the tasks that wait first, register them in the ``train`` split, and train the built-in
   ``objective`` on them.

The state holds all of it in one value, ``progress``, which the script writes after each step that changed something
outside: a round that stops goes on from there in its next attempt. Each action has a key that follows from the number
of its batch or job, which the state names first. So an attempt repeats the calls of the one before, and Reef answers
each with what the first call did. The state names tasks and jobs by their IDs. Their content stays in Reef.
"""

import json
import os
import statistics
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from calibration import CalibrationRule
from claude import TOKEN_VARIABLE, Designer
from contamination import ReferenceTasks, reference_instructions
from limits import ID_BYTES, MAX_PARENTS, STATE_BYTES, most_state_bytes
from pool import Band, Pool, ReviewRule, finite_rewards
from reef_client import ReefClientError
from reef_client.recipe import Reef
from variants import Variants, new_slot

#: The checks of one agent on a seed that may give no score before the seed is refused.
CHECK_ATTEMPTS = 3
#: The same while no check of the batch gave a score, as when the sandboxes are down, and the seconds between two.
OUTAGE_ATTEMPTS = 9
OUTAGE_SECONDS = 300
#: The outages of the Designer in a row before the run makes no more variants, such as a spent plan. After each one, no
#: variant starts for a time: OUTAGE_SECONDS, twice as long after each further one, up to LONGEST_OUTAGE_SECONDS.
DESIGNER_OUTAGES = 24
LONGEST_OUTAGE_SECONDS = 3600
#: The jobs that fail in a row before the run ends: each one takes its seeds.
FAILED_JOBS = 3
#: The most characters of an error that the state and the end of the run name.
ERROR_CHARACTERS = 500

reef = Reef.from_env()
config = reef.config
number = reef.round.round
seeds_name = str(config["seeds"] or "")
count = int(config["count"])
job_tasks = int(config["job_tasks"])
min_job_tasks = int(config["min_job_tasks"])
refill_tasks = int(config["refill_tasks"])
capacity = int(config["pool_capacity"])
jobs_per_batch = int(config["jobs_per_batch"])
variant_share = float(config["variant_share"])
designer_concurrency = int(config["designer_concurrency"])
# A bare off in YAML is false.
contamination = str(config["contamination"] or "off")
band = Band(config["band_low"], config["band_high"])
rule = ReviewRule(
    int(config["review_interval"]), int(config["review_window"]), band, float(config["review_min_reward_std"])
)
calibration = CalibrationRule.of(config, band)
if not seeds_name:
    # A person must correct the config: no attempt can pass, so the run ends with the reason.
    reef.finish("config needs seeds: the benchmark of the seed tasks, which the scenario holds in train")
    raise SystemExit(0)
if not 1 <= count <= 1000 or not 1 <= min_job_tasks <= job_tasks <= 1000 or refill_tasks < 1:
    raise SystemExit(
        "count, min_job_tasks and job_tasks are 1 to 1000, in order for a job, and refill_tasks at least 1"
    )
if capacity and capacity < min_job_tasks:
    raise SystemExit("pool_capacity is 0 or at least min_job_tasks: a smaller pool never fills a job")
if jobs_per_batch < 0 or not 0 <= variant_share <= 1 or not 1 <= designer_concurrency <= 8:
    raise SystemExit("jobs_per_batch is at least 0, variant_share 0 to 1, and designer_concurrency 1 to 8")
if min(int(config[name]) for name in ("max_checks", "max_turns", "agent_timeout_seconds")) < 1:
    raise SystemExit("max_checks, max_turns and agent_timeout_seconds are at least 1")
if contamination not in ("off", "measure", "refuse"):
    raise SystemExit("contamination is off, measure or refuse")
if contamination != "off" and (not config["contamination_tasks"] or int(config["contamination_ngram"]) < 1):
    raise SystemExit(
        "contamination needs contamination_tasks, a directory below src/, and a contamination_ngram from 1"
    )
#: Without a pool, a batch starts while fewer tasks than this wait: a job needs min_job_tasks of them.
room = max(refill_tasks, min_job_tasks)
#: The slots of a batch for variants: a share above 0 gives at least one.
variant_slots = max(1, int(count * variant_share + 1e-9)) if variant_share else 0
# A batch joins a pool that had room for one more task.
active_tasks = (capacity or room + job_tasks) - 1 + count
kept_rewards = rule.window if capacity else 0
most_bytes = most_state_bytes(active_tasks=active_tasks, count=count, rewards=kept_rewards, variants=variant_slots)
if most_bytes > STATE_BYTES:
    raise SystemExit("the state cannot hold a pool of this size: lower pool_capacity, review_window or count")

progress: dict[str, Any] = {
    # The name and the ID of the last seed taken.
    "cursor": None,
    # The batch: {number, benchmark, seeds, agent, attempt, after, checking, solved, has_scores, variants}. seeds maps
    # each seed to whether it passed. The agent checks those of checking, not before the time after. solved lists those
    # that the oracle agent solved, for the nop agent. variants holds a slot for each variant (new_slot).
    "batch": None,
    "batches": 0,
    # The jobs that ended since the last batch was taken.
    "batch_jobs": 0,
    "pool": Pool.empty(),
    # The job that runs or is about to: {number, tasks, filed}; the number of the next job; and the jobs that failed
    # since the last one that finished, with the error of the last.
    "job": None,
    "jobs": 0,
    "failed_jobs": 0,
    "job_error": "",
    # The artifact of the last job: {artifact, serving, round}. round is the one that proposes it, or None while it waits
    # for the calibrations that run with serving, the version that serves.
    "proposal": None,
    # The tasks outside the band that no variant was made of yet, oldest first: {task, pass_rate, rollouts, direction}.
    "parents": [],
    # A name of this run of the recipe, the number of the next variant, and the outages of the Designer in a row, with
    # the time before which no variant starts.
    "run": "",
    "variants": 0,
    "outages": 0,
    "outage_until": 0.0,
    # How many tasks had each result.
    "results": {},
    **reef.state.get("progress", {}),
}
pool = Pool(progress["pool"], capacity, rule)


def save() -> None:
    reef.state.set("progress", progress)


def add_result(result: str, task: str, reason: str = "") -> None:
    progress["results"][result] = progress["results"].get(result, 0) + 1
    print(f"the task {task}: {result}{reason and f': {reason}'}")


# ------------------------------------------------------------------------------------------------ 1. the running job


def end_job() -> None:
    """Take the end of the running job, when it ended."""
    job = progress["job"]
    if job is None or not job["filed"]:
        return
    training = reef.training(f"job-{job['number']}")
    if not training.ended:
        return
    metrics = (training.metrics or {}).get("rollout_rewards") or {}
    rewards = {task: finite_rewards(metrics.get(task)) for task in job["tasks"]}
    # Reversed, so that the variants take the parents of one job in the order of the job.
    for task in reversed(job["tasks"]):
        if not pool.value["tasks"][task]["jobs"]:
            place_task(task, rewards[task])
    for task, reason in pool.job_ended(job["tasks"], rewards).items():
        print(f"the review retired the task {task}: {reason}")
    if training.state == "finished":
        progress["failed_jobs"] = 0
        if training.artifact_id is not None:
            serving = reef.round.serving_artifact
            progress["proposal"] = {"artifact": training.artifact_id, "serving": serving, "round": None}
    else:
        progress["failed_jobs"] += 1
        progress["job_error"] = str(training.error)[:ERROR_CHARACTERS]
        print(f"job {job['number']} failed: {training.error}")
    progress["job"] = None
    progress["batch_jobs"] += 1
    save()


def propose_artifact() -> None:
    """Propose the artifact of the last job, once no calibration runs with the version that it replaces."""
    proposal = progress["proposal"]
    if proposal is None:
        return
    if proposal["round"] not in (None, number):
        return
    if proposal["serving"] != reef.round.serving_artifact:
        # Also before an attempt after a stop, and while a calibration runs: a person can go back to the version before.
        print(f"the artifact {proposal['artifact']} is not proposed: a person activated another one since")
        progress["proposal"] = None
        save()
        return
    if proposal["round"] is None:
        if any(slot["calibration"] is not None for slot in open_variants()):
            return
        proposal["round"] = number
        save()
    # Also in an attempt after a stop, whose round lost the proposal.
    reef.propose(proposal["artifact"])


def place_task(task: str, rewards: Sequence[float]) -> None:
    """Place ``task`` against the band by the ``rewards`` of its first job. A task outside the band is a parent, to vary
    as a harder or a simpler task."""
    if not rewards:
        add_result("no_reward", task, "no rollout gave a reward")
        return
    pass_rate = statistics.fmean(rewards)
    place = band.place(pass_rate)
    add_result(place, task, f"pass rate {pass_rate:.2f}")
    # A mean outside [0, 1] is no pass rate.
    if place != "inside" and 0 <= pass_rate <= 1:
        direction = "harder" if place == "above" else "simpler"
        keep_parent({"task": task, "pass_rate": pass_rate, "rollouts": len(rewards), "direction": direction})


def keep_parent(parent: dict[str, Any]) -> None:
    progress["parents"] = [*progress["parents"], parent][-MAX_PARENTS:]


# ------------------------------------------------------------------------------------------------- 2. the next batch


def usable_seeds() -> list[tuple[str, str]]:
    """The name and the ID of each seed that the scenario uses in ``train`` alone, in the order of the names, without
    those whose ID is too long for the state."""
    found = [(row["name"], row["id"]) for row in reef.tasks(seeds_name) if row["splits"] == ["train"]]
    usable = sorted(seed for seed in found if len(json.dumps(seed[1])) <= ID_BYTES)
    if len(usable) < len(found):
        print(f"{len(found) - len(usable)} seeds are left out: their item IDs have more than {ID_BYTES} bytes")
    return usable


def has_room() -> bool:
    """Whether the next batch may start: the pool has room, and ``jobs_per_batch`` jobs ended since the last batch, or
    no job can start without one."""
    is_due = progress["batch_jobs"] >= jobs_per_batch
    if not is_due and (progress["job"] is not None or pool.waiting_count >= min_job_tasks):
        return False
    return pool.active_count < capacity if capacity else pool.waiting_count < room


def can_vary() -> bool:
    return variant_slots > 0 and progress["outages"] < DESIGNER_OUTAGES


def take_batch() -> bool:
    """Take the next variants and seeds as a batch, when there is none and the pool has room. Return False when no parent
    and no seed is left for one now."""
    if progress["batch"] is not None or not has_room():
        return True
    cursor = progress["cursor"]
    left = [seed for seed in usable_seeds() if cursor is None or seed > tuple(cursor)]
    if not left and cursor is None:
        raise SystemExit(f"the scenario uses no task of the benchmark {seeds_name!r} in train alone")
    # The newest parents first.
    is_varying = can_vary() and progress["outage_until"] <= time.time()
    parents = progress["parents"][::-1][:variant_slots] if is_varying else []
    taken = left[: count - len(parents)]
    if not taken and not parents:
        return False
    passed = [seed for _, seed in taken if is_clean(seed)]
    if taken:
        progress["cursor"] = list(taken[-1])
    if passed or parents:
        progress["parents"] = progress["parents"][: len(progress["parents"]) - len(parents)]
        progress["batch"] = {
            "number": progress["batches"],
            "benchmark": None,
            "seeds": dict.fromkeys(passed, False),
            "agent": "oracle",
            "attempt": 1,
            "after": 0.0,
            "checking": passed,
            "solved": [],
            "has_scores": False,
            "variants": [new_slot(progress["variants"] + index, parent) for index, parent in enumerate(parents)],
        }
        progress["batches"] += 1
        progress["variants"] += len(parents)
        progress["batch_jobs"] = 0
    save()
    return True


def is_clean(seed: str) -> bool:
    """Whether the contamination check lets ``seed`` pass."""
    if references is None:
        return True
    with tempfile.TemporaryDirectory(prefix="autoenvscaling-") as directory:
        try:
            files = reef.download_task(seed, directory)
        except ReefClientError as exc:
            if exc.status != 404:
                raise
            add_result("lost", seed, "the scenario uses it no more")
            return False
        path = files / "instruction.md"
        defect = references.defect(path.read_text(encoding="utf-8", errors="replace") if path.is_file() else "")
    if defect is None:
        return True
    if contamination == "refuse":
        add_result("contaminated", seed, defect)
        return False
    print(f"the seed {seed} trains, and the contamination check found: {defect}")
    return True


# ------------------------------------------------------------------------------------------------------ 3. the batch


def check_batch() -> str | None:
    """Take the checks that ended, start the next one, and once every slot of the batch ended, add the tasks that passed
    to the pool. Return the key of the evaluation of the seeds that runs, or None."""
    write_variants()
    while (batch := progress["batch"]) is not None and batch["after"] <= time.time():
        if not batch["checking"] and batch["solved"]:
            batch.update(agent="nop", attempt=1, checking=batch["solved"], solved=[])
        if not batch["checking"]:
            if open_variants():
                return None
            for slot in batch["variants"]:
                if slot["task"] is not None:
                    pool.add(slot["task"], slot["benchmark"])
            for seed, has_passed in batch["seeds"].items():
                if has_passed:
                    pool.add(seed)
            progress["batch"] = None
            save()
            continue
        key = f"seeds-{batch['number']}"
        try:
            if batch["benchmark"] is None:
                batch["benchmark"] = reef.register_tasks(key=key, tasks=batch["checking"]).name
                save()
            key = f"{key}-{batch['agent']}-{batch['attempt']}"
            evaluation = reef.evaluate(
                key=key,
                harness=batch["agent"],
                benchmark=batch["benchmark"],
                task_names=batch["checking"],
                max_concurrent_rollouts=int(config["check_concurrency"]),
            )
        except ReefClientError as exc:
            # Reef refuses the check for any seed of the benchmark that the script does not reach. The other seeds go on
            # in a benchmark of their own, under the number of a new batch.
            lost = lost_tasks(exc, list(batch["seeds"]))
            for name in ("checking", "solved"):
                batch[name] = [seed for seed in batch[name] if seed not in lost]
            seeds = {seed: has_passed for seed, has_passed in batch["seeds"].items() if seed not in lost}
            batch.update(number=progress["batches"], benchmark=None, seeds=seeds)
            progress["batches"] += 1
            save()
            continue
        if not evaluation.ended:
            return key
        take_check(batch, {row["task"]: row["rollouts"][0] for row in evaluation.tasks})
        save()
    return None


def open_variants() -> list[dict[str, Any]]:
    """The slots of the batch whose variant is not decided yet."""
    batch = progress["batch"]
    return [] if batch is None else [slot for slot in batch["variants"] if slot["stage"] != "ended"]


def write_variants() -> None:
    """Take each variant of the batch as far as it goes now. At most ``designer_concurrency`` are written at once."""
    for slot in open_variants():
        if slot["stage"] == "waits":
            if progress["outage_until"] > time.time():
                # Another variant met an outage, which this one would meet too.
                slot["stage"] = "ended"
                keep_parent(slot["parent"])
                save()
                continue
            if sum(other["stage"] == "runs" for other in open_variants()) >= designer_concurrency:
                continue
        # A calibration that starts now would lose its model to the artifact that waits or that this round proposes.
        proposal = progress["proposal"]
        variants.step(slot, may_calibrate=proposal is None or proposal["round"] not in (None, number))
        if slot["stage"] == "ended":
            end_variant(slot)
        save()
    for slot in (progress["batch"] or {"variants": []})["variants"]:
        # The state has what the sandbox left.
        if slot["is_open"] and slot["stage"] in ("last", "calibrates", "ended"):
            variants.designer.stop(variants.name(slot))
            slot["is_open"] = False
            save()


def end_variant(slot: dict[str, Any]) -> None:
    """Take the end of the variant in ``slot``. An outage says nothing about the variant, so the parent gives another
    one later."""
    add_result(slot["result"], slot["task"] or f"variant {slot['number']} of {slot['parent']['task']}", slot["reason"])
    # The log has it. The state keeps no text of an agent.
    slot["reason"] = ""
    if slot["result"] != "variant_outage":
        progress["outages"] = 0
        return
    progress["outages"] += 1
    pause = min(LONGEST_OUTAGE_SECONDS, OUTAGE_SECONDS * 2 ** (progress["outages"] - 1))
    progress["outage_until"] = time.time() + pause
    keep_parent(slot["parent"])


def lost_tasks(refusal: ReefClientError, tasks: Sequence[str]) -> set[str]:
    """The ``tasks`` that the script may use no more: a person deleted them, or holds them out, since the script read
    them. Raise ``refusal``, Reef's answer to an action on ``tasks``, when they do not explain it."""
    if refusal.status not in (400, 404):
        raise refusal
    usable = {seed for _, seed in usable_seeds()}
    # The benchmark of the seeds has no variant.
    benchmarks = {task: pool.value["tasks"].get(task, {}).get("benchmark") for task in tasks if task not in usable}
    lost = {task for task, benchmark in benchmarks.items() if benchmark is None or not is_there(task, benchmark)}
    if not lost:
        raise refusal
    for seed in sorted(lost):
        add_result("lost", seed, "the scenario uses it in train no more")
    return lost


def is_there(variant: str, benchmark: str) -> bool:
    """Whether the script may still train on ``variant``, which it registered as ``benchmark``."""
    try:
        return any(row["id"] == variant and "eval" not in row["splits"] for row in reef.tasks(benchmark))
    except ReefClientError as exc:
        if exc.status != 404:
            raise
        return False


def take_check(batch: dict[str, Any], rollouts: dict[str, dict[str, Any]]) -> None:
    """Take the results of one check of ``batch``: the ``rollouts`` of its agent by seed.

    A rollout without a score can be the fault of the seed or of the sandboxes. So the check runs again, up to
    ``CHECK_ATTEMPTS`` times, or ``OUTAGE_ATTEMPTS`` times with a pause while no seed of the batch had a score."""
    agent, checked = batch["agent"], batch["checking"]
    scores = {seed: rollouts[seed]["score"] for seed in checked if rollouts.get(seed, {}).get("score") is not None}
    batch["has_scores"] = batch["has_scores"] or bool(scores)
    for seed, score in scores.items():
        if score < 1:
            batch["seeds"][seed] = True
        elif agent == "nop":
            add_result("refused", seed, f"doing nothing scored {score}")
        else:
            batch["solved"].append(seed)
    unscored = [seed for seed in checked if seed not in scores]
    if unscored and batch["attempt"] < (CHECK_ATTEMPTS if batch["has_scores"] else OUTAGE_ATTEMPTS):
        after = 0.0 if batch["has_scores"] else time.time() + OUTAGE_SECONDS
        batch.update(attempt=batch["attempt"] + 1, checking=unscored, after=after)
        return
    for seed in unscored:
        error = rollouts.get(seed, {}).get("error") or "the evaluation did not run it"
        add_result("refused", seed, f"the {agent} agent gave no score: {error[-ERROR_CHARACTERS:]}")
    batch["checking"] = []


# ------------------------------------------------------------------------------------------------------- 4. the next job


def start_job() -> None:
    """Take the tasks of the next job when none runs, and file the job. The state names the tasks of the job first, so an
    attempt after a stop files the same job. A job whose tasks are lost before Reef accepts it gives the others back, and
    the next job takes them. Reef answers a repeat of a job that it accepted, whatever became of its tasks."""
    while progress["job"] is None or not progress["job"]["filed"]:
        if progress["job"] is None:
            tasks = pool.take(min_job_tasks, job_tasks)
            if not tasks:
                return
            progress["job"] = {"number": progress["jobs"], "tasks": tasks, "filed": False}
            progress["jobs"] += 1
            save()
        job = progress["job"]
        key = f"job-{job['number']}"
        try:
            benchmark = reef.register_tasks(key=f"{key}-tasks", tasks=job["tasks"], split="train")
            reef.train(
                key=key, sets=[benchmark], objective=str(config["objective"]), parameters=config["job_parameters"]
            )
        except ReefClientError as exc:
            pool.give_back(job["tasks"], lost_tasks(exc, job["tasks"]))
            progress["job"] = None
            save()
            continue
        job["filed"] = True
        save()


# ------------------------------------------------------------------------------------------------- the round's order


references = None
if contamination != "off":
    directory = Path(__file__).resolve().parent / str(config["contamination_tasks"])
    references = ReferenceTasks(reference_instructions(directory), int(config["contamination_ngram"]))
if variant_slots:
    # The name of the run, once the state holds a batch, is the one that the state has.
    progress["run"] = progress["run"] or uuid.uuid4().hex
    variants = Variants(
        reef,
        Designer(
            token=os.environ.get(TOKEN_VARIABLE, ""),
            api_key=os.environ.get("E2B_API_KEY", ""),
            model=str(config["claude_model"]),
            max_turns=int(config["max_turns"]),
            agent_seconds=int(config["agent_timeout_seconds"]),
        ),
        progress["run"],
        max_checks=int(config["max_checks"]),
        references=references,
        is_refusing=contamination == "refuse",
        calibration=calibration,
    )
end_job()
propose_artifact()
if progress["failed_jobs"] >= FAILED_JOBS:
    for slot in open_variants():
        if slot["is_open"]:
            variants.designer.stop(variants.name(slot))
        slot["calibration"] = None
    propose_artifact()
    reef.finish(f"{FAILED_JOBS} jobs in a row failed: {progress['job_error']}")
    raise SystemExit(0)
while True:
    has_seeds = take_batch()
    checking = check_batch()
    start_job()
    # A batch whose seeds were all refused, or whose tasks the job took, leaves room for the next one.
    if progress["batch"] is not None or not has_seeds or not has_room():
        break
# The last calibration may have ended in this round.
propose_artifact()

job, batch = progress["job"], progress["batch"]
waits = [slot["after"] for slot in open_variants() if slot["stage"] != "waits"]
if waits:
    # The end of a job or of a check waits for this look, at most a few minutes.
    reef.resume_when(at=min(waits))
elif job is not None and (
    # No batch is in check, or the next job has enough tasks once this one ends: the trainer waits for no check then.
    batch is None
    or pool.waiting_count + (len(job["tasks"]) if capacity else 0) >= min_job_tasks
):
    reef.resume_when(done=f"job-{job['number']}")
elif checking is not None:
    reef.resume_when(done=checking)
elif batch is not None:
    reef.resume_when(at=batch["after"])
elif can_vary() and progress["parents"]:
    # Only the Designer can give the next tasks.
    reef.resume_when(at=progress["outage_until"])
else:
    # No seed is left, and too few tasks for a job.
    reef.finish(f"no seed of {seeds_name} is left for a job: {json.dumps(progress['results'], sort_keys=True)}")
