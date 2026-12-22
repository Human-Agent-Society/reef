#!/usr/bin/env python3
"""One round of the AutoEnvScaling recipe, from seed tasks.

A round waits for nothing. It looks at everything that is under way, does what can be done now, in this order, and says
what the next round waits for:

1. The job that runs: once it ended, place each seed that trained for the first time against the pass-rate band, and
   keep a seed outside it as a parent. Review the pool when a review is due, and propose the trained artifact. A recipe
   without tests serves it.
2. The next batch: while the pool has room, take the next ``count`` seeds, in the order of their names. The
   contamination check may refuse one.
3. The batch: evaluate its seeds with Harbor's oracle agent. A seed whose solution scores below 1, as the solution of a
   converted TMax task does, which does nothing, passes. Another seed also runs with the nop agent, which must score
   below 1. The seeds that pass join the pool.
4. The next job: take the tasks that wait first, register them in the ``train`` split, and train the built-in
   ``objective`` on them.

The state holds all of it in one value, ``progress``, which the script writes after each step that changed something
outside: a round that stops goes on from there in its next attempt. Each action has a key that follows from the number
of its batch or job, which the state names first. So an attempt repeats the calls of the one before, and Reef answers
each with what the first call did. The state names tasks and jobs by their IDs. Their content stays in Reef.
"""

import json
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from contamination import ReferenceTasks, reference_instructions
from limits import ID_BYTES, MAX_PARENTS, STATE_BYTES, most_state_bytes
from pool import Band, Pool, ReviewRule, finite_rewards
from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The checks of one agent on a seed that may give no score before the seed is refused.
CHECK_ATTEMPTS = 3
#: The same while no check of the batch gave a score, as when the sandboxes are down, and the seconds between two.
OUTAGE_ATTEMPTS = 9
OUTAGE_SECONDS = 300
#: The jobs that fail in a row before the run ends: each one takes its seeds.
FAILED_JOBS = 3
#: The most characters of an error that the state and the end of the run name.
ERROR_CHARACTERS = 500

reef = Reef.from_env()
config = reef.config
number = reef.round.round
seeds_name = str(config["seeds"])
count = int(config["count"])
job_tasks = int(config["job_tasks"])
min_job_tasks = int(config["min_job_tasks"])
refill_tasks = int(config["refill_tasks"])
capacity = int(config["pool_capacity"])
# A bare off in YAML is false.
contamination = str(config["contamination"] or "off")
band = Band(config["band_low"], config["band_high"])
rule = ReviewRule(
    int(config["review_interval"]), int(config["review_window"]), band, float(config["review_min_reward_std"])
)
if not seeds_name:
    raise SystemExit("config needs seeds: the benchmark of the seed tasks, which the scenario holds in train")
if not 1 <= count <= 1000 or not 1 <= min_job_tasks <= job_tasks <= 1000 or refill_tasks < 1:
    raise SystemExit(
        "count, min_job_tasks and job_tasks are 1 to 1000, in order for a job, and refill_tasks at least 1"
    )
if capacity and capacity < min_job_tasks:
    raise SystemExit("pool_capacity is 0 or at least min_job_tasks: a smaller pool never fills a job")
if contamination not in ("off", "measure", "refuse"):
    raise SystemExit("contamination is off, measure or refuse")
if contamination != "off" and (not config["contamination_tasks"] or int(config["contamination_ngram"]) < 1):
    raise SystemExit(
        "contamination needs contamination_tasks, a directory below src/, and a contamination_ngram from 1"
    )
#: Without a pool, a batch starts while fewer tasks than this wait: a job needs min_job_tasks of them.
room = max(refill_tasks, min_job_tasks)
# A batch joins a pool that had room for one more task.
active_tasks = (capacity or room + job_tasks) - 1 + count
if most_state_bytes(active_tasks=active_tasks, count=count, rewards=rule.window if capacity else 0) > STATE_BYTES:
    raise SystemExit("the state cannot hold a pool of this size: lower pool_capacity, review_window or count")

progress: dict[str, Any] = {
    # The name and the ID of the last seed taken.
    "cursor": None,
    # The batch in check: {number, benchmark, seeds, agent, attempt, after, checking, solved, has_scores}. seeds maps
    # each seed to whether it passed. The agent checks those of checking, not before the time after. solved lists those
    # that the oracle agent solved, for the nop agent.
    "batch": None,
    "batches": 0,
    "pool": Pool.empty(),
    # The job that runs or is about to: {number, tasks, filed}; the number of the next job; and the jobs that failed
    # since the last one that finished, with the error of the last.
    "job": None,
    "jobs": 0,
    "failed_jobs": 0,
    "job_error": "",
    # The artifact of the last job, and the round that proposes it.
    "proposal": None,
    # The seeds outside the band, oldest first: {task, pass_rate, rollouts, direction}.
    "parents": [],
    # How many seeds had each result.
    "results": {},
    **reef.state.get("progress", {}),
}
pool = Pool(progress["pool"], capacity, rule)


def save() -> None:
    reef.state.set("progress", progress)


def add_result(result: str, seed: str, reason: str = "") -> None:
    progress["results"][result] = progress["results"].get(result, 0) + 1
    print(f"the seed {seed}: {result}{reason and f': {reason}'}")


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
    for task in job["tasks"]:
        if not pool.value["tasks"][task]["jobs"]:
            place_seed(task, rewards[task])
    for task, reason in pool.job_ended(job["tasks"], rewards).items():
        print(f"the review retired the task {task}: {reason}")
    if training.state == "finished":
        progress["failed_jobs"] = 0
        if training.artifact_id is not None:
            progress["proposal"] = {"round": number, "artifact": training.artifact_id}
    else:
        progress["failed_jobs"] += 1
        progress["job_error"] = str(training.error)[:ERROR_CHARACTERS]
        print(f"job {job['number']} failed: {training.error}")
    progress["job"] = None
    save()


def place_seed(task: str, rewards: Sequence[float]) -> None:
    """Place ``task`` against the band by the ``rewards`` of its first job. A seed outside the band is a parent, to vary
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
        parent = {"task": task, "pass_rate": pass_rate, "rollouts": len(rewards), "direction": direction}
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
    return pool.active_count < capacity if capacity else pool.waiting_count < room


def take_batch() -> bool:
    """Take the next seeds as a batch, when none is in check and the pool has room. Return False when no seed is left."""
    if progress["batch"] is not None or not has_room():
        return True
    cursor = progress["cursor"]
    left = [seed for seed in usable_seeds() if cursor is None or seed > tuple(cursor)]
    if not left:
        if cursor is None:
            raise SystemExit(f"the scenario uses no task of the benchmark {seeds_name!r} in train alone")
        return False
    passed = []
    for _, seed in left[:count]:
        if is_clean(seed):
            passed.append(seed)
    progress["cursor"] = list(left[:count][-1])
    if passed:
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
        }
        progress["batches"] += 1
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
    """Take the checks that ended, start the next one, and add the seeds that passed to the pool. Return the key of the
    evaluation that runs, or None."""
    while (batch := progress["batch"]) is not None and batch["after"] <= time.time():
        if not batch["checking"] and batch["solved"]:
            batch.update(agent="nop", attempt=1, checking=batch["solved"], solved=[])
        if not batch["checking"]:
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
            lost = lost_seeds(exc, list(batch["seeds"]))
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


def lost_seeds(refusal: ReefClientError, tasks: Sequence[str]) -> set[str]:
    """The ``tasks`` that the scenario uses in ``train`` no more: a person deleted them, or holds them out, since the
    script read them. Raise ``refusal``, Reef's answer to an action on ``tasks``, when they do not explain it."""
    usable = {seed for _, seed in usable_seeds()} if refusal.status in (400, 404) else set(tasks)
    lost = set(tasks) - usable
    if not lost:
        raise refusal
    for seed in sorted(lost):
        add_result("lost", seed, "the scenario uses it in train no more")
    return lost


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
            pool.give_back(job["tasks"], lost_seeds(exc, job["tasks"]))
            progress["job"] = None
            save()
            continue
        job["filed"] = True
        save()


# ------------------------------------------------------------------------------------------------- the round's order


end_job()
if progress["proposal"] is not None and progress["proposal"]["round"] == number:
    # Also in an attempt after a stop, whose round lost the proposal.
    reef.propose(progress["proposal"]["artifact"])
if progress["failed_jobs"] >= FAILED_JOBS:
    reef.finish(f"{FAILED_JOBS} jobs in a row failed: {progress['job_error']}")
    raise SystemExit(0)
references = None
if contamination != "off":
    directory = Path(__file__).resolve().parent / str(config["contamination_tasks"])
    references = ReferenceTasks(reference_instructions(directory), int(config["contamination_ngram"]))
while True:
    has_seeds = take_batch()
    checking = check_batch()
    start_job()
    # A batch whose seeds were all refused, or whose tasks the job took, leaves room for the next one.
    if progress["batch"] is not None or not has_seeds or not has_room():
        break

job, batch = progress["job"], progress["batch"]
if job is not None and (
    # No batch is in check, or the next job has enough tasks once this one ends: the trainer waits for no check then.
    batch is None
    or pool.waiting_count + (len(job["tasks"]) if capacity else 0) >= min_job_tasks
):
    reef.resume_when(done=f"job-{job['number']}")
elif checking is not None:
    reef.resume_when(done=checking)
elif batch is not None:
    reef.resume_when(at=batch["after"])
else:
    # No seed is left, and too few tasks for a job.
    reef.finish(f"no seed of {seeds_name} is left for a job: {json.dumps(progress['results'], sort_keys=True)}")
