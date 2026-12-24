#!/usr/bin/env python3
"""One round of the ReasoningBank recipe.

Each round does these things, in this order:

1. Read the records after the cursor until ``job_samples`` runs wait (``runs``). With fewer, keep the cursor and the
   waiting runs, and open the next round when more records came. Else these runs are the round's job.
2. For each run of the job: label it a success or a failure, by its score or by the judge; write memory items from it
   with the extractor; and leave out an item that carries a credential or an instruction override (``algorithm``).
3. Add the items to the bank: an item replaces the item of the same slug, and the oldest items past ``max_items``
   leave.
4. Write the bank as the skills ``skills/rb-*`` of the serving harness (``bank``), import the harness and propose it. A
   recipe without tests serves the proposal.

What the script keeps in its state:

- ``progress``, one value: the cursor, the waiting runs, and the job with the bank that its runs made. The script
  writes it after each run, so an attempt or a round that goes on after a stop asks no model again for a run that it
  learned from, and imports the same files.
- ``bank-<artifact>``: the bank that an artifact serves. A round starts from the bank of the harness that serves, so
  the bank never runs ahead of it: not when Reef refuses a harness, when a round fails, or when a person goes back to
  an earlier harness. The state keeps the last ``MAX_BANKS`` of them. A serving harness without a stored bank, such as
  one of an earlier run, gives its own skills as the bank, in the order of their names.
"""

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from algorithm import ReplyError, consolidate, extract, label, screen
from bank import OUTCOMES, MemoryItem, items_of_skills, slug_of, with_skills
from models import Model, ModelUnavailableError, NoReplyError
from reef_client import ReefClientError
from reef_client.recipe import Reef
from runs import read_run

#: The record type that names the runs of each source.
SOURCES = {"finished": "inference", "reported": "report"}
#: The seconds until the next round when a model does not answer, and the rounds without an answer after which the job
#: goes on without the run, so that a run whose calls always run out of time stops no later one.
RETRY_SECONDS = 300
MAX_WAITS = 12
#: The seconds after which a round starts no other run, but leaves the rest of the job to the next round, and the most
#: seconds that the two model calls of one run may take. Both together leave time to import the harness: Reef stops a
#: script at ``src.timeout_sec`` and counts the attempt as failed.
ROUND_SECONDS = 1800
RUN_SECONDS = 1500
#: The calls of reported runs that the script remembers, so that a second report of a run teaches nothing.
REMEMBERED_CALLS = 1000
#: The most bytes of ``progress`` as JSON, below the 1 MiB that Reef takes as one state value. These limits keep it
#: there: the most runs of one round, the most characters of a run's record ID as JSON, the most printable ASCII
#: characters of the reason why a run teaches nothing, and the most bytes of the items of a job or a bank as JSON.
MAX_PROGRESS_BYTES = 900_000
MAX_JOB_SAMPLES = 1000
MAX_RECORD_CHARACTERS = 128
MAX_REASON_CHARACTERS = 160
MAX_BANK_BYTES = 500_000
#: The most slugs of dropped items that a job remembers for its notes: the last ones.
MAX_DROPPED_SLUGS = 200
#: The banks that the state keeps: those of the harnesses that this run proposed last, for a person who goes back.
MAX_BANKS = 10
#: Why a screened item stays out of the bank.
SCREEN_REFUSAL = "an item carries a credential or an instruction override"
#: Why the items of a whole run stay out of the bank.
TOO_LONG = "the items are too long for the bank"

started = time.monotonic()
reef = Reef.from_env()
config = reef.config
source = str(config.get("runs", "finished"))
job_samples = int(config.get("job_samples", 1))
max_traces_per_step = int(config.get("max_traces_per_step", 0))
success_score = float(config.get("success_score", 1.0))
max_items_per_trace = int(config.get("max_items_per_trace", 3))
max_items = int(config.get("max_items", 50))
if source not in SOURCES:
    raise SystemExit(f"runs is one of {', '.join(SOURCES)}, not {source!r}")
if not 1 <= job_samples <= MAX_JOB_SAMPLES or max_items_per_trace < 1:
    raise SystemExit(f"job_samples is from 1 to {MAX_JOB_SAMPLES}, and max_items_per_trace is at least 1")
if max_items < 0 or max_traces_per_step < 0:
    raise SystemExit("max_items and max_traces_per_step are at least 0 (0 sets no limit)")
number = reef.round.round
serving = reef.round.serving_artifact
if serving is None:
    raise SystemExit("the scenario serves no harness to add skills to")
model_timeout_s = float(config.get("model_timeout_s", 600))
judge = Model(reef, str(config.get("judge_model") or "active"), model_timeout_s)
extractor = Model(reef, str(config.get("extract_model") or "active"), model_timeout_s)
if 2 * model_timeout_s > RUN_SECONDS:
    raise SystemExit(f"model_timeout_s is at most {RUN_SECONDS // 2}: a run calls both models in one round")


def bank_key(artifact_id: str) -> str:
    """The state key of the bank that ``artifact_id`` serves."""
    return f"bank-{hashlib.sha256(artifact_id.encode()).hexdigest()[:32]}"


def bank_rows(bank: Sequence[MemoryItem]) -> list[dict[str, Any]]:
    """``bank`` as the state keeps it: one object for each item, oldest first."""
    return [asdict(item) for item in bank]


def newest(bank: Sequence[MemoryItem]) -> list[MemoryItem]:
    """The longest end of ``bank`` that ``MAX_BANK_BYTES`` holds as a JSON list: the oldest items leave first."""
    size, kept = 2, 0
    for item in reversed(bank):
        size += len(json.dumps(asdict(item))) + (2 if kept else 0)
        if size > MAX_BANK_BYTES:
            break
        kept += 1
    return list(bank[len(bank) - kept :])


def save_progress() -> None:
    """Write ``progress``. While it is larger than ``MAX_PROGRESS_BYTES``, the script forgets the oldest calls of
    reported runs: the limits of the other fields keep them below it."""
    while len(json.dumps(progress)) > MAX_PROGRESS_BYTES and progress["taken"]:
        progress["taken"] = progress["taken"][len(progress["taken"]) // 10 + 1 :]
    reef.state.set("progress", progress)


def next_round_for(count: int) -> None:
    """Open the next round once ``count`` records that can name a run came after the cursor."""
    reef.resume_when(new_records=count, after_sequence=progress["through"], request_type=SOURCES[source])


def read_waiting_runs() -> None:
    """Read the records after the cursor until ``job_samples`` runs wait, and move the cursor past each record read."""
    for row in reef.records(after_sequence=progress["through"], request_type=SOURCES[source]):
        if len(progress["waiting"]) >= job_samples:
            return
        progress["through"] = row["sequence"]
        if len(json.dumps(row["agent_record_id"])) > MAX_RECORD_CHARACTERS:
            print(f"the record at {row['sequence']} is left out: its ID is too long for the state of the round")
            continue
        run = read_run(reef, source, row["agent_record_id"], progress["taken"])
        if run is None:
            continue
        progress["waiting"].append(run.record)
        if source == "reported":
            progress["taken"] = [*progress["taken"], *run.calls][-REMEMBERED_CALLS:]


def learn(record: str, bank: Sequence[MemoryItem]) -> tuple[dict[str, Any], list[MemoryItem]]:
    """What the run of ``record`` teaches: the entry that the job keeps of it, and the items that may enter the bank.
    The entry has the run's ``outcome``, or None without one, whether the judge gave it (``judged``), ``skipped``, why
    the run adds nothing, or None, and ``screened``, the number of items that stay out of the bank (``screen``).
    ``ModelUnavailableError`` when a model does not answer now, until the run got no answer in ``MAX_WAITS`` rounds: it
    then adds nothing."""
    entry: dict[str, Any] = {"outcome": None, "judged": False, "skipped": None, "screened": 0}
    # The calls of this run are in progress["taken"] since the script chose it.
    run = read_run(reef, source, record, ())
    if run is None:
        entry["skipped"] = "the scenario no longer keeps the run"
        return entry, []
    entry["judged"] = run.score is None
    reason = None
    try:
        entry["outcome"] = outcome = label(run, judge, success_score)
        items = extract(run, outcome, bank, extractor, step=number + 1, limit=max_items_per_trace)
    except ModelUnavailableError as exc:
        if job["first_wait"] is None or number - job["first_wait"] + 1 < MAX_WAITS:
            raise
        reason = f"no answer in {MAX_WAITS} rounds: {exc}"
    except (ReplyError, NoReplyError) as exc:
        reason = str(exc)
    if reason is not None:
        entry["skipped"] = re.sub(r"[^ -~]", "?", reason)[:MAX_REASON_CHARACTERS]
        return entry, []
    safe = screen(items)
    entry["screened"] = len(items) - len(safe)
    if len(newest(safe)) < len(safe):
        entry["skipped"] = TOO_LONG
        return entry, []
    return entry, safe


def taught_by_job(bank: Sequence[MemoryItem]) -> list[MemoryItem]:
    """The items of ``bank`` that the runs of the job taught."""
    return [item for item in bank if item.step >= job["step"]]


def refused(exc: ReefClientError) -> str:
    """Why Reef refused a harness, for a refusal of its files (400, 413); any other error is raised again."""
    if exc.status not in (400, 413):
        raise exc
    return str(exc)


def publish(files: Mapping[str, str], bank: Sequence[MemoryItem]) -> str | None:
    """Import the harness ``files``, edited from the serving one, with the bank that it serves, and propose it; answer
    why Reef refused it, or None. A repeat finds the same artifact: the key names the parent and the files."""
    request = json.dumps([serving, files], sort_keys=True)
    try:
        artifact_id = reef.import_artifact(
            files, key=f"harness-{hashlib.sha256(request.encode()).hexdigest()[:32]}", parent_artifact_id=serving
        )
    except ReefClientError as exc:
        return refused(exc)
    # The bank is stored before the artifact can serve.
    reef.state.set(bank_key(artifact_id), bank_rows(bank))
    try:
        reef.propose(artifact_id)
    except ReefClientError as exc:
        return refused(exc)
    progress["banks"] = [*(key for key in progress["banks"] if key != bank_key(artifact_id)), bank_key(artifact_id)]
    return None


progress = {"through": 0, "waiting": [], "taken": [], "banks": [], "job": None, **reef.state.get("progress", {})}
job = progress["job"]
if job is not None and job["round"] not in (None, number):
    # An earlier round finished it. A job of this round is there when an attempt finished it and then stopped: the
    # round lost its proposal then, so this attempt imports and proposes the same harness again.
    job = None
if job is None:
    read_waiting_runs()
    if len(progress["waiting"]) < job_samples:
        progress["job"] = None
        save_progress()
        next_round_for(job_samples - len(progress["waiting"]))
        raise SystemExit(0)
    # ``round`` is the round that finished the job, and None before.
    # ``first_wait`` is the first of the rounds in a row in which the next run got no answer of a model, or None.
    # ``bank`` is the bank of the harness ``parent`` with what the runs of ``learned`` taught, or None before the first.
    # Their items have a step from ``step``, and the older ones a lower step.
    job = {
        "runs": progress["waiting"],
        "learned": [],
        "first_wait": None,
        "parent": None,
        "bank": None,
        "dropped": [],
        "step": number + 1,
        "round": None,
    }
    if max_traces_per_step:
        job["runs"] = job["runs"][:max_traces_per_step]
    progress.update(waiting=[], job=job)
    save_progress()

files = reef.artifact_tree(serving).files
stored = reef.state.get(bank_key(serving))
start = items_of_skills(files) if stored is None else [MemoryItem(**row) for row in stored]
# An item keeps the slug that named it, so it is known by that slug and by the one of its title.
known = {slug for item in start for slug in (item.slug, slug_of(item.title))}
grown = [MemoryItem(**row) for row in job["bank"] or []]
# Another harness serves since the job began, or no run taught yet: the job goes on from the bank that serves.
whole = grown if job["parent"] == serving else consolidate(start, taught_by_job(grown))
bank = newest(whole)
dropped = [*job["dropped"], *(item.slug for item in whole[: len(whole) - len(bank)])]
for record in job["runs"][len(job["learned"]) :]:
    if time.monotonic() - started > ROUND_SECONDS:
        print(f"{len(job['learned'])} of {len(job['runs'])} runs are done: the next round goes on")
        reef.resume_when(at=time.time())
        raise SystemExit(0)
    try:
        # The extractor reads the titles that the runs before added.
        entry, items = learn(record, bank)
    except ModelUnavailableError as exc:
        # The number of the round counts, so an attempt that runs again does not count its round twice.
        if job["first_wait"] is None:
            job["first_wait"] = number
        save_progress()
        print(f"{exc}: the next round goes on in {RETRY_SECONDS} s")
        reef.resume_when(at=time.time() + RETRY_SECONDS)
        raise SystemExit(0) from None
    longer = consolidate(bank, items)
    bank = newest(longer)
    dropped += [item.slug for item in longer[: len(longer) - len(bank)]]
    job["learned"].append(entry)
    job.update(first_wait=None, parent=serving, bank=bank_rows(bank), dropped=dropped[-MAX_DROPPED_SLUGS:])
    save_progress()

new = [item.slug for item in taught_by_job(bank)]
if max_items:
    dropped += [item.slug for item in bank[:-max_items]]
    bank = bank[-max_items:]
candidate = with_skills(files, bank)
refusal = None
if candidate == files:
    # Nothing to serve: the serving harness serves this bank too.
    reef.state.set(bank_key(serving), bank_rows(bank))
else:
    refusal = publish(candidate, bank)
learned = job["learned"]
reasons = [
    {"record": record, "reason": reason}
    for record, entry in zip(job["runs"], learned, strict=True)
    for reason in [SCREEN_REFUSAL] * entry["screened"] + ([] if entry["skipped"] is None else [entry["skipped"]])
]
notes = {
    "runs": len(learned),
    "judged": sum(entry["judged"] for entry in learned),
    "outcomes": {outcome: sum(entry["outcome"] == outcome for entry in learned) for outcome in OUTCOMES},
    "added": [slug for slug in new if slug not in known],
    "replaced": [slug for slug in new if slug in known],
    "dropped": dropped[-MAX_DROPPED_SLUGS:],
    "skipped": reasons,
    "items": len(bank),
    "refused": refusal,
}
print(json.dumps(notes, ensure_ascii=False))
job["round"] = number
progress["banks"] = progress["banks"][-MAX_BANKS:]
save_progress()
state_keys = reef.state.keys()
for key in state_keys:
    if key.startswith("bank-") and key not in (bank_key(serving), *progress["banks"]):
        reef.state.delete(key)
next_round_for(job_samples)
