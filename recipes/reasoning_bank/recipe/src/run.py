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

- ``progress``, one value: the cursor, the waiting runs, and the job with what each of its runs taught. The script
  writes it after each run, so an attempt or a round that goes on after a stop asks no model again for a run that it
  learned from, and imports the same files.
- ``bank-<artifact>``: the bank that an artifact serves. A round starts from the bank of the harness that serves, so
  the bank never runs ahead of it: not when Reef refuses a harness, when a round fails, or when a person goes back to
  an earlier harness. A serving harness without a stored bank, such as one of an earlier run, gives its own skills as
  the bank.
"""

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from algorithm import ReplyError, consolidate, extract, label, screen
from bank import OUTCOMES, MemoryItem, items_of_skills, slug_of, with_skills
from models import ModelUnavailableError, NoReplyError, model_of
from reef_client import ReefClientError
from reef_client.recipe import Reef
from runs import read_run

#: The record type that names the runs of each source.
SOURCES = {"finished": "inference", "reported": "report"}
#: The seconds until the next round when a model does not answer.
RETRY_SECONDS = 60
#: The calls of reported runs that the script remembers, so that a second report of a run teaches nothing.
REMEMBERED_CALLS = 1000
#: The most bytes of one state value, and of ``progress`` when the script saves it (``save_progress``).
STATE_BYTES = 1 << 20
MAX_PROGRESS_BYTES = 900_000
#: The most runs of one round: ``progress`` holds their IDs whatever they teach.
MAX_JOB_SAMPLES = 1000
#: Why a screened item stays out of the bank.
SCREEN_REFUSAL = "an item carries a credential or an instruction override"
#: Why the items of a whole run stay out of the bank (``save_progress``).
TOO_LONG = "the items are too long for the state of the round"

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


def bank_key(artifact_id: str) -> str:
    """The state key of the bank that ``artifact_id`` serves."""
    return f"bank-{hashlib.sha256(artifact_id.encode()).hexdigest()[:32]}"


def bank_rows(bank: Sequence[MemoryItem]) -> list[dict[str, Any]]:
    """``bank`` as the state keeps it: one object for each item, oldest first."""
    return [asdict(item) for item in bank]


def save_progress() -> None:
    """Write ``progress`` within ``MAX_PROGRESS_BYTES``, so that Reef always takes it. While it is larger, the run of
    the job with the longest entry teaches nothing, and after all runs, the script forgets the oldest calls of reported
    runs. A few short fields for each of at most ``MAX_JOB_SAMPLES`` runs are then left."""
    entries = [] if progress["job"] is None else progress["job"]["learned"]
    for entry in sorted(entries, key=lambda learned: len(json.dumps(learned)), reverse=True):
        if len(json.dumps(progress)) <= MAX_PROGRESS_BYTES:
            break
        entry.update(items=[], skipped=[TOO_LONG])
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
        run = read_run(reef, source, row["agent_record_id"], progress["taken"])
        if run is None:
            continue
        progress["waiting"].append(run.record)
        if source == "reported":
            progress["taken"] = [*progress["taken"], *run.calls][-REMEMBERED_CALLS:]


def learn(record: str, bank: Sequence[MemoryItem]) -> dict[str, Any]:
    """What the run of ``record`` teaches, as the job keeps it: its ``outcome``, or None without one, whether the judge
    gave it (``judged``), the ``items`` that may enter the bank, and ``skipped``, why the run or an item adds nothing.
    ``ModelUnavailableError`` when a model does not answer now."""
    learned: dict[str, Any] = {"record": record, "outcome": None, "judged": False, "items": [], "skipped": []}
    # The calls of this run are in progress["taken"] since the script chose it.
    run = read_run(reef, source, record, ())
    if run is None:
        learned["skipped"].append("the scenario no longer keeps the run")
        return learned
    learned["judged"] = run.score is None
    try:
        learned["outcome"] = outcome = label(run, judge, success_score)
        items = extract(run, outcome, bank, extractor, step=number + 1, limit=max_items_per_trace)
    except (ReplyError, NoReplyError) as exc:
        learned["skipped"].append(str(exc))
        return learned
    safe = screen(items)
    learned["items"] = bank_rows(safe)
    learned["skipped"] = [SCREEN_REFUSAL] * (len(items) - len(safe))
    return learned


def grown_bank() -> list[MemoryItem]:
    """The bank of the serving harness with what the runs of the job taught so far, as ``progress`` keeps it."""
    return consolidate(start, [MemoryItem(**row) for entry in job["learned"] for row in entry["items"]])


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
    kept_banks.add(bank_key(artifact_id))
    return None


progress = {"through": 0, "waiting": [], "taken": [], "job": None, **reef.state.get("progress", {})}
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
    job = {"runs": progress["waiting"], "learned": [], "round": None}
    if max_traces_per_step:
        job["runs"] = job["runs"][:max_traces_per_step]
    progress.update(waiting=[], job=job)
    save_progress()

judge = model_of(reef, str(config.get("judge_model", "served")), config)
extractor = model_of(reef, str(config.get("extract_model", "served")), config)
files = reef.artifact_tree(serving).files
stored = reef.state.get(bank_key(serving))
start = items_of_skills(files) if stored is None else [MemoryItem(**row) for row in stored]
# An item keeps the slug that named it, so it is known by that slug and by the one of its title.
known = {slug for item in start for slug in (item.slug, slug_of(item.title))}
for record in job["runs"][len(job["learned"]) :]:
    try:
        # The extractor reads the titles that the runs before added.
        job["learned"].append(learn(record, grown_bank()))
    except ModelUnavailableError as exc:
        print(f"{exc}: the next round goes on in {RETRY_SECONDS} s")
        reef.resume_when(at=time.time() + RETRY_SECONDS)
        raise SystemExit(0) from None
    save_progress()

bank = grown_bank()
dropped = bank[: max(0, len(bank) - max_items)] if max_items else []
bank = bank[len(dropped) :]
while len(json.dumps(bank_rows(bank))) > STATE_BYTES:
    # One state value holds the bank: past its limit, the oldest items leave too.
    dropped, bank = [*dropped, bank[0]], bank[1:]
candidate = with_skills(files, bank)
kept_banks = {bank_key(serving)}
refusal = None
if candidate == files:
    # Nothing to serve: the serving harness serves this bank too.
    reef.state.set(bank_key(serving), bank_rows(bank))
else:
    refusal = publish(candidate, bank)
taught = job["learned"]
new = list(dict.fromkeys(row["slug"] for entry in taught for row in entry["items"]))
notes = {
    "runs": len(taught),
    "judged": sum(entry["judged"] for entry in taught),
    "outcomes": {outcome: sum(entry["outcome"] == outcome for entry in taught) for outcome in OUTCOMES},
    "added": [slug for slug in new if slug not in known],
    "replaced": [slug for slug in new if slug in known],
    "dropped": [item.slug for item in dropped],
    "skipped": [{"record": entry["record"], "reason": reason} for entry in taught for reason in entry["skipped"]],
    "items": len(bank),
    "refused": refusal,
}
print(json.dumps(notes, ensure_ascii=False))
job["round"] = number
# Not save_progress: what the job taught is in the harness now, and the round's number fits beside it.
reef.state.set("progress", progress)
state_keys = reef.state.keys()
for key in state_keys:
    if key.startswith("bank-") and key not in kept_banks:
        reef.state.delete(key)
next_round_for(job_samples)
