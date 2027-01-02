#!/usr/bin/env python3
"""One round of the continual environments recipe.

A round waits for nothing. It looks at everything that is under way, does what can be done now, in this order, and says
when to look again:

1. The job that runs: once it ended, keep its rewards, review the pool of tasks when a review is due, and propose the
   trained artifact. A recipe without tests serves it. After ``FAILED_JOBS`` failed jobs in a row, the run ends.
2. The traffic: read the reports after the cursor. While the pool has room and fewer than ``OPEN_WINDOWS`` windows are
   under way, each window of ``window_sessions`` sessions gives one start: the sessions of the window that scored at most
   ``max_score``. The other reports wait in Reef, after the cursor.
3. The starts: ask the generation service for a run on the sessions of each start, oldest first. The state keeps the
   session files from the start of the window on. So a start is sent again as it was, also when Reef no longer keeps its
   records.
4. The runs: download each task that a run published since the last look, name in it the records of its sessions, and
   register the tasks as candidates, without a split, so nothing trains on them yet. A run that is stuck is cancelled.
   A run that ended before it published a task starts again, in a new attempt.
5. The candidates: evaluate them with Harbor's oracle agent, which must score exactly 1, and then with the nop agent,
   which must score less. The tasks that pass both join the pool.
6. The next job: take the first ``job_tasks`` tasks of the pool's queue, register them in the ``train`` split, and
   train the built-in ``slime_dataset`` objective on them. The tasks train again until a review retires them.

The script saves all of it as one object, ``progress`` (``ProgressStore``), after each step that changed something
outside: a round that stops goes on from there in its next attempt. Each step that writes repeats safely. A start
carries a request ID that follows from its sessions, and each action of Reef a key that follows from what it writes.
The state names records, tasks and jobs by their IDs. Their content stays in Reef and in the generation service.
"""

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pool import Pool, ReviewRule
from progress import ProgressStore
from reef_client import ReefClientError
from reef_client.recipe import Reef, pack_tasks
from service import GenerationService, Publication, RefusedError, ServiceDownError, ServiceError
from sessions import Session, failed_sessions, read_session, run_source, start_request_id
from task_files import name_source_records

#: The refusals of a start, and the failed runs of a window without a task, after which the window builds none.
WINDOW_FAILURES = 9
#: The seconds before a window starts again after its run ended without a task.
FAILED_RUN_SECONDS = 600
#: The checks of one agent on a task that may give no score before the task is refused.
CHECK_ATTEMPTS = 3
#: The most tasks that one benchmark of candidates holds, and the most bytes of its archive (Reef's limit).
BATCH_TASKS = 50
BATCH_BYTES = 32 * 1024 * 1024
#: The windows whose start waits or whose run works. At this many, the script reads no further: the traffic stays in
#: Reef, and neither a round nor the state grows with it.
OPEN_WINDOWS = 16
#: The failed jobs in a row that end the run: its config does not change, so each later job would fail alike.
FAILED_JOBS = 3
#: The characters of a job's error that the state and the reason of the run keep.
ERROR_CHARACTERS = 500

reef = Reef.from_env()
config = reef.config
number = reef.round.round
window_sessions = int(config["window_sessions"])
max_score = float(config["max_score"])
stage = str(config["stage"])
job_tasks = int(config["job_tasks"])
pool_capacity = int(config["pool_capacity"])
poll_seconds = float(config["poll_seconds"])
source_tag = tuple(str(config["source_tag"]).split("=", 1))
missing = [name for name in ("service_url", "spec", "generator") if not config.get(name)]
if missing:
    # A person must correct the config: no attempt can pass, so the run ends with the reason.
    reef.finish(f"config needs {', '.join(missing)}: the generation service, its spec and its generator")
    raise SystemExit(0)
if not str(config["service_url"]).startswith(("http://", "https://")):
    raise SystemExit("service_url is an http or https URL")
if str(config["token_env"]).startswith("REEF_"):
    # The token of the round, which opens this run, is in such a variable.
    raise SystemExit(
        f"token_env names {config['token_env']}: a name that starts with REEF_ is Reef's, and its value never goes to the "
        "generation service. Give the token another name in src.secrets"
    )
if not os.environ.get(str(config["token_env"])):
    raise SystemExit(f"{config['token_env']}, the access token of the generation service, is not set: see src.secrets")
if len(source_tag) != 2 or not all(source_tag):
    raise SystemExit("source_tag is <name>=<value>, the header x-reef-tag-<name> of each call of a session")
if window_sessions < 1 or not 1 <= job_tasks <= pool_capacity or poll_seconds <= 0:
    raise SystemExit(
        "window_sessions and job_tasks are at least 1, pool_capacity at least job_tasks, poll_seconds above 0"
    )
service = GenerationService(str(config["service_url"]), os.environ[str(config["token_env"])])
rule = ReviewRule(
    int(config["review_interval"]),
    int(config["review_window"]),
    float(config["review_band_low"]),
    float(config["review_band_high"]),
    float(config["review_min_reward_std"]),
)
store = ProgressStore(reef.state)
progress: dict[str, Any] = {
    # The sequence of the last report read, and the sessions of the next window by their report.
    "through": 0,
    "waiting": [],
    # The number of the next window.
    "window": 0,
    # Each window that has a start, a run or tasks to register, by its number: {source, records}, the numbers of pieces
    # of the documents source-<window>, which its run reads, and records-<window>, the records of each source folder.
    "windows": {},
    # Each start that waits for a run: {window, attempt, failures, after, sent}. ``sent`` says that a call went out
    # whose answer is not known: the service may have the run.
    "starts": [],
    # Each run that works or has tasks to take: {window, attempt, failures, run_id, stage, seen, since, taken}.
    "runs": [],
    # Each benchmark of candidates: {window, publications, benchmark, names, agent, attempt, checking, passed}.
    "batches": [],
    "pool": Pool.empty(),
    # The job that runs or is about to: {number, tasks, filed}; and the number of the next job.
    "job": None,
    "jobs": 0,
    # The jobs that failed since the last one that finished, and the error of the last one.
    "failed_jobs": 0,
    "job_error": "",
    # The artifact of the last job, and the round that proposes it.
    "proposal": None,
    **store.load(),
}
pool = Pool(progress["pool"], rule)


def digest_of(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


# ------------------------------------------------------------------------------------------------ 1. the running job


def end_job() -> None:
    """Take the end of the running job, when it ended."""
    job = progress["job"]
    if job is None or not job["filed"]:
        return
    training = reef.training(f"job-{job['number']}")
    if not training.ended:
        return
    if training.state == "failed":
        progress["failed_jobs"] += 1
        progress["job_error"] = str(training.error)[:ERROR_CHARACTERS]
        print(f"job {job['number']} failed: {training.error}")
    else:
        progress["failed_jobs"] = 0
    retired = pool.job_ended(job["tasks"], (training.metrics or {}).get("rollout_rewards") or {})
    for task, reason in retired.items():
        print(f"the review retired the task {task}: {reason}")
    if training.state == "finished" and training.artifact_id is not None:
        progress["proposal"] = {"round": number, "artifact": training.artifact_id}
    progress["job"] = None
    store.save(progress)


def end_run() -> None:
    """End the run after its last failed job, and cancel the runs of the generation service that it leaves: those that
    work, and those of a start whose answer was lost, which the same start finds."""
    try:
        for record in progress["runs"]:
            cancel_run(record["run_id"])
        for start in progress["starts"]:
            if start.get("sent"):
                source = store.load_document(
                    f"source-{start['window']}", progress["windows"][str(start["window"])]["source"]
                )
                try:
                    run = started_run(start, source)
                except ServiceDownError:
                    raise
                except ServiceError as exc:
                    print(f"the service gave no run of window {start['window']} to cancel: {exc}")
                    continue
                cancel_run(run.run_id)
    except ServiceDownError as exc:
        # Each further call would wait as long: the run ends, and the service keeps what is left.
        print(f"the generation service does not answer, so its runs are not cancelled: {exc}")
    reef.finish(f"{FAILED_JOBS} jobs in a row failed: {progress['job_error']}")


def cancel_run(run_id: str) -> None:
    """Cancel the run ``run_id``. ``ServiceDownError`` when the service does not answer; another failure, such as of a
    run that ended, is printed."""
    try:
        service.cancel(run_id)
    except ServiceDownError:
        raise
    except ServiceError as exc:
        print(f"the run {run_id} is not cancelled: {exc}")


# ---------------------------------------------------------------------------------------------------- 2. the traffic


def read_traffic() -> None:
    """Read the reports after the cursor into windows, and make a start of each full window, until a full window has to
    wait (``make_windows``)."""
    tag = (source_tag[0].strip().lower(), source_tag[1])
    # The listing names the tags of the calls between the reports, so most calls need no read of their own.
    tags: dict[str, dict[str, Any]] = {}
    read: dict[str, Session] = {}
    make_windows(read)
    for row in reef.records(after_sequence=progress["through"]):
        if len(progress["waiting"]) >= window_sessions:
            break
        if row["request_type"] == "inference":
            tags[row["agent_record_id"]] = row["tags"]
            continue
        if row["request_type"] != "report":
            continue
        progress["through"] = row["sequence"]
        session = read_session(reef, row["agent_record_id"], tag, tags)
        if session is not None:
            read[session.report] = session
            progress["waiting"].append(session.report)
            make_windows(read)
    store.save(progress)


def make_windows(read: dict[str, Session]) -> None:
    """Make a start of the waiting sessions once they are a window, the pool has room, and fewer than ``OPEN_WINDOWS``
    windows are under way. ``read`` holds the sessions that this round read."""
    if len(progress["waiting"]) < window_sessions or pool.active_count >= pool_capacity:
        return
    if len(progress["starts"]) + len(progress["runs"]) >= OPEN_WINDOWS:
        return
    tag = (source_tag[0].strip().lower(), source_tag[1])
    found = [read.get(report) or read_session(reef, report, tag, {}) for report in progress["waiting"]]
    window = [session for session in found if session is not None]
    repeated = {session.report for session in window if not store.first_use("call", session.last, session.report)}
    failed = failed_sessions(window, max_score, repeated)
    window_number = progress["window"]
    source, records = run_source(reef, window_number, failed, int(config["max_source_bytes"]))
    if source["files"]:
        progress["windows"][str(window_number)] = {
            "source": store.save_document(f"source-{window_number}", source),
            "records": store.save_document(f"records-{window_number}", records),
        }
        progress["starts"].append({"window": window_number, "attempt": 0, "failures": 0, "after": 0.0, "sent": False})
    else:
        print(f"window {window_number} builds no task: it has no failed session that fits")
    progress["waiting"] = []
    progress["window"] += 1
    store.save(progress)


# ----------------------------------------------------------------------------------------------------- 3. the starts


def start_runs() -> None:
    """Start the run of each start whose time came, oldest first. A start that the service refuses because the
    workspace has its most runs (429) waits, with those after it."""
    for start in list(progress["starts"]):
        if start["after"] > time.time():
            continue
        window = start["window"]
        source = store.load_document(f"source-{window}", progress["windows"][str(window)]["source"])
        try:
            run = started_run(start, source)
        except RefusedError as exc:
            if exc.status == 429:
                return
            window_failed(start, str(exc), poll_seconds)
            continue
        except ServiceDownError:
            raise
        except ServiceError as exc:
            print(f"the start of window {window} waits for the next look: {exc}")
            continue
        progress["runs"].append(
            {
                **{name: start[name] for name in ("window", "attempt", "failures")},
                "run_id": run.run_id,
                "stage": stage,
                "seen": "",
                "since": time.time(),
                "taken": [],
            }
        )
        progress["starts"].remove(start)
        store.save(progress)
        print(f"window {window}: run {run.run_id} with {len(source['files'])} sessions, attempt {start['attempt']}")


def started_run(start: dict[str, Any], source: dict[str, Any]) -> Any:
    """The run of ``start`` on ``source``. A conflict (409) says that its request ID has another body: ``spec``,
    ``params`` or ``targets`` changed after a start whose answer was lost. The next attempt has a new request ID."""
    for _ in range(2):
        start["sent"] = True
        store.save(progress)
        try:
            return service.start(
                request_id=start_request_id(str(config["generator"]), source, start["attempt"]),
                spec=str(config["spec"]),
                generator=str(config["generator"]),
                source=source,
                params=config["params"],
                targets=config["targets"],
            )
        except RefusedError as exc:
            start["sent"] = False
            if exc.status != 409:
                store.save(progress)
                raise
            start["attempt"] += 1
            store.save(progress)
    raise ServiceError("the service refused two request IDs in a row as used")


def window_failed(start: dict[str, Any], reason: str, wait_seconds: float) -> None:
    """Count a failure of the window of ``start``: it starts again after ``wait_seconds``, or builds no task after its
    last failure."""
    start["failures"] += 1
    start["after"] = time.time() + wait_seconds
    print(f"window {start['window']} failed ({start['failures']} of {WINDOW_FAILURES}): {reason}")
    if start["failures"] >= WINDOW_FAILURES and start in progress["starts"]:
        progress["starts"].remove(start)
    store.save(progress)


# ------------------------------------------------------------------------------------------------------- 4. the runs


def collect_tasks(work: Path) -> None:
    """Take the tasks that each run published since the last look, by window. ``work`` gets their files."""
    for record in sorted(progress["runs"], key=lambda entry: entry["window"]):
        try:
            collect_run(record, work)
        except ServiceDownError:
            raise
        except ServiceError as exc:
            print(f"the run {record['run_id']} waits for the next look: {exc}")


def collect_run(record: dict[str, Any], work: Path) -> None:
    run = service.run(record["run_id"])
    published = service.publications(run.run_id, record["stage"])
    if run.ended and run.state != "finished" and not published:
        # The service could not start its work. The window's next attempt has a new request ID, so it gets a new run.
        start = {"window": record["window"], "failures": record["failures"], "attempt": record["attempt"] + 1}
        progress["runs"].remove(record)
        progress["starts"].append(start)
        progress["starts"].sort(key=lambda entry: entry["window"])
        window_failed(start, f"the run {run.run_id} ended {run.state}: {run.error}", FAILED_RUN_SECONDS)
        return
    # Only a task that downloads is taken: another one is tried again at the next look.
    left = [task for task in published if task.item_id not in record["taken"]]
    fresh = []
    for task in left:
        try:
            download(task, record["window"], work)
        except ServiceDownError:
            raise
        except ServiceError as exc:
            print(f"the task {task.name} waits for the next look: {exc}")
            continue
        fresh.append(task)
    if fresh:
        progress["batches"].extend(batches_of(record["window"], fresh))
        record["taken"].extend(task.item_id for task in fresh)
        store.save(progress)
    if run.ended:
        if len(fresh) == len(left):
            if run.state != "finished":
                print(f"the run {run.run_id} ended {run.state}: {run.error}")
            progress["runs"].remove(record)
            store.save(progress)
    elif run.progress != record["seen"]:
        record.update(seen=run.progress, since=time.time())
        store.save(progress)
    elif time.time() - record["since"] >= float(config["stall_seconds"]):
        print(f"the run {run.run_id} is stuck: cancelled")
        service.cancel(run.run_id)


def download(task: Publication, window: int, work: Path) -> Path:
    """The directory of ``task``, of the run of ``window``, below ``work``, downloaded once in a round. It names the
    records of its sessions (``name_source_records``). Two runs can publish one task name, so each task has a directory
    of its own."""
    parent = work / digest_of(task.run_id, task.stage, task.item_id)
    if not (parent / task.name).exists():
        parent.mkdir(exist_ok=True)
        records = store.load_document(f"records-{window}", progress["windows"][str(window)]["records"])
        name_source_records(service.download(task, parent), records)
    return parent / task.name


def batches_of(window: int, tasks: list[Publication]) -> list[dict[str, Any]]:
    """``tasks``, of the run of ``window``, in batches of at most ``BATCH_TASKS`` with distinct names, as the state keeps
    them."""
    batches: list[list[Publication]] = []
    for task in tasks:
        free = (batch for batch in batches if len(batch) < BATCH_TASKS and task.name not in {t.name for t in batch})
        batch = next(free, None)
        if batch is None:
            batches.append([task])
        else:
            batch.append(task)
    return [new_batch(window, [vars(task) for task in batch]) for batch in batches]


def new_batch(window: int, publications: list[dict[str, str]]) -> dict[str, Any]:
    """A batch of ``publications`` of the run of ``window`` before its registration."""
    return {
        "window": window,
        "publications": publications,
        "benchmark": None,
        # The item ID of each task, by its name; those that the next check runs, and those that passed this agent.
        "names": {},
        "agent": "oracle",
        "attempt": 1,
        "checking": [],
        "passed": [],
    }


def register_batches(work: Path) -> None:
    """Register each batch of candidates as a benchmark without a split. Reef refuses a whole benchmark for one task
    that Harbor cannot load, so a refused batch goes on as batches of one task, and a refused task is left out."""
    waiting = [batch for batch in progress["batches"] if batch["benchmark"] is None]
    while waiting:
        batch = waiting.pop(0)
        tasks = [Publication(**publication) for publication in batch["publications"]]
        try:
            directories = [download(task, batch["window"], work) for task in tasks]
        except ServiceError as exc:
            # An attempt that stopped had the files. Reef can have registered them, and tells it only for the same
            # request: the batch waits for its files, and the other batches go on.
            print(f"a batch of {len(tasks)} tasks waits for the next look: {exc}")
            continue
        refusal = None
        if len(pack_tasks(directories)) > BATCH_BYTES:
            refusal = f"its archive has more than {BATCH_BYTES} bytes"
        else:
            try:
                made = reef.register_tasks(key=batch_key(batch), directories=directories)
            except ReefClientError as exc:
                if exc.status not in (400, 413):
                    raise
                refusal = str(exc)
        position = progress["batches"].index(batch)
        if refusal is None:
            batch.update(benchmark=made.name, names=made.tasks, checking=[made.tasks[task.name] for task in tasks])
        elif len(tasks) == 1:
            print(f"the task {tasks[0].name} is refused: {refusal}")
            progress["batches"].pop(position)
        else:
            singles = [new_batch(batch["window"], [publication]) for publication in batch["publications"]]
            progress["batches"][position : position + 1] = singles
            waiting = [*singles, *waiting]
        store.save(progress)


def batch_key(batch: dict[str, Any]) -> str:
    """The key of the benchmark of ``batch``: it follows from the published tasks that the benchmark holds."""
    return "tasks-" + digest_of(*(f"{p['run_id']}/{p['stage']}/{p['item_id']}" for p in batch["publications"]))


# ------------------------------------------------------------------------------------------------- 5. the candidates


def check_batches() -> str | None:
    """Take the checks that ended, start the next ones, and add the tasks that passed to the pool. Return the key of an
    evaluation that still runs, or None."""
    running = None
    for batch in list(progress["batches"]):
        if batch["benchmark"] is None:
            continue
        if not config["check_tasks"]:
            batch.update(agent="nop", passed=batch["checking"], checking=[])
        while batch["checking"]:
            key = f"{batch_key(batch)}-{batch['agent']}-{batch['attempt']}"
            evaluation = reef.evaluate(
                key=key,
                harness=batch["agent"],
                benchmark=batch["benchmark"],
                task_names=batch["checking"],
                max_concurrent_rollouts=int(config["check_concurrency"]),
            )
            if not evaluation.ended:
                running = key
                break
            take_check(batch, {row["task"]: row["rollouts"][0] for row in evaluation.tasks})
            store.save(progress)
        else:
            accept(batch)
    return running


def take_check(batch: dict[str, Any], rollouts: dict[str, dict[str, Any]]) -> None:
    """Take the results of one check of ``batch``: the ``rollouts`` of its agent by task. A rollout without a score
    says nothing about its task, so the check runs again, up to ``CHECK_ATTEMPTS`` times."""
    unscored = []
    for task in batch["checking"]:
        rollout = rollouts.get(task, {"score": None, "error": "the evaluation did not run the task"})
        score = rollout["score"]
        if score is None:
            unscored.append(task)
        elif (batch["agent"] == "oracle" and score == 1) or (batch["agent"] == "nop" and score < 1):
            batch["passed"].append(task)
        else:
            print(f"the task {task} is refused: the {batch['agent']} agent scored {score}")
    if unscored and batch["attempt"] < CHECK_ATTEMPTS:
        batch.update(checking=unscored, attempt=batch["attempt"] + 1)
        return
    for task in unscored:
        print(f"the task {task} is refused: the {batch['agent']} agent gave no score: {rollouts.get(task)}")
    if batch["agent"] == "oracle":
        # A task that the reference solution does not solve needs no second sandbox.
        in_order = [task for task in batch["names"].values() if task in batch["passed"]]
        batch.update(agent="nop", attempt=1, checking=in_order, passed=[])
    else:
        batch["checking"] = []


def accept(batch: dict[str, Any]) -> None:
    """Add the tasks of ``batch`` that passed to the pool, in the order published, and drop the batch."""
    for name, task in batch["names"].items():
        if task not in batch["passed"]:
            continue
        # A name trains once, as one task. Two runs can publish the same files, so the batch is the user of the name.
        if not store.first_use("name", name, batch_key(batch)):
            print(f"the task {name} is refused: a task of this name trained before")
            continue
        pool.add(task, batch["benchmark"])
    progress["batches"].remove(batch)
    store.save(progress)


def forget_windows() -> None:
    """Remove the documents of each window that has no start, no run and no task to register."""
    used = {entry["window"] for entry in [*progress["starts"], *progress["runs"]]}
    used |= {batch["window"] for batch in progress["batches"] if batch["benchmark"] is None}
    done = [window for window in progress["windows"] if int(window) not in used]
    for window in done:
        for name, pieces in progress["windows"].pop(window).items():
            store.delete_document(f"{name}-{window}", pieces)
    if done:
        store.save(progress)


# --------------------------------------------------------------------------------------------------- 6. the next job


def is_there(task: str, benchmark: str) -> bool:
    """Whether the script may still train on ``task``, which it registered as ``benchmark``."""
    try:
        return any(row["id"] == task and set(row["splits"]) <= {"train"} for row in reef.tasks(benchmark))
    except ReefClientError as exc:
        if exc.status != 404:
            raise
        return False


def can_register(key: str, task: str) -> bool:
    """Whether ``task`` can still be registered in ``train``, checking the live rows of the benchmark it registers."""
    try:
        made = reef.register_tasks(key=key, tasks=[task], split="train")
    except ReefClientError as exc:
        if exc.status not in (400, 404):
            raise
        return False
    return is_there(task, made.name)


def lost_tasks(refusal: ReefClientError, key: str, tasks: Sequence[str]) -> set[str]:
    """The ``tasks`` that the script may use no more: a person deleted them, or holds them out in ``eval``, since the
    script accepted them. Raise ``refusal``, Reef's answer to an action on ``tasks``, when they do not explain it."""
    if refusal.status not in (400, 404):
        raise refusal
    benchmarks = pool.value.get("benchmarks", {})
    lost: set[str] = set()
    for index, task in enumerate(tasks):
        benchmark = benchmarks.get(task)
        if benchmark is not None and is_there(task, benchmark):
            continue
        if not can_register(f"{key}-check-{index}", task):
            lost.add(task)
    if not lost:
        raise refusal
    for task in sorted(lost):
        print(f"the task {task} is lost: the scenario uses it in train no more")
    return lost


def start_job() -> None:
    """Take the tasks of the next job when none runs, and file the job. The state names the job's tasks first, so an
    attempt after a stop files the same job. A job whose tasks are lost before Reef accepts it gives the others back,
    and the next job takes them. Reef answers a repeat of a job that it accepted, whatever became of its tasks."""
    while progress["job"] is None or not progress["job"]["filed"]:
        if progress["job"] is None:
            tasks = pool.take(job_tasks)
            if not tasks:
                return
            progress["job"] = {"number": progress["jobs"], "tasks": tasks, "filed": False}
            progress["jobs"] += 1
            store.save(progress)
        job = progress["job"]
        key = f"job-{job['number']}"
        try:
            benchmark = reef.register_tasks(key=f"{key}-tasks", tasks=job["tasks"], split="train")
            reef.train(
                key=key,
                sets=[benchmark],
                objective="slime_dataset",
                parameters=config["job_parameters"],
            )
        except ReefClientError as exc:
            pool.give_back(job["tasks"], lost_tasks(exc, key, job["tasks"]))
            progress["job"] = None
            store.save(progress)
            continue
        job["filed"] = True
        store.save(progress)


# ------------------------------------------------------------------------------------------------- the round's order


end_job()
if progress["failed_jobs"] >= FAILED_JOBS:
    end_run()
    raise SystemExit(0)
if progress["proposal"] is not None and progress["proposal"]["round"] == number:
    # Also in an attempt after a stop, whose round lost the proposal.
    reef.propose(progress["proposal"]["artifact"])
read_traffic()
with tempfile.TemporaryDirectory(prefix="continual-envs-") as directory:
    try:
        start_runs()
        collect_tasks(Path(directory))
    except ServiceDownError as exc:
        print(f"the generation service does not answer, the next look tries again: {exc}")
    register_batches(Path(directory))
forget_windows()
checking = check_batches()
start_job()

training_key = None if progress["job"] is None else f"job-{progress['job']['number']}"
has_room = pool.active_count < pool_capacity
outside = progress["starts"] or progress["runs"] or any(batch["benchmark"] is None for batch in progress["batches"])
if outside or (training_key is not None and (checking is not None or has_room)):
    # Reef does not see the service's runs, and one condition names one thing: look again after a while.
    reef.resume_when(at=time.time() + poll_seconds)
elif training_key is not None or checking is not None:
    reef.resume_when(done=training_key or checking)
elif len(progress["waiting"]) >= window_sessions:
    # A run that ended in this round made room for the window that waits.
    reef.resume_when(at=time.time())
else:
    # Nothing is under way: the next window has yet to fill.
    reef.resume_when(
        new_records=window_sessions - len(progress["waiting"]),
        after_sequence=progress["through"],
        request_type="report",
    )
