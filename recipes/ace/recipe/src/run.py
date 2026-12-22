#!/usr/bin/env python3
"""One round of the ACE recipe.

The served agent is ACE's Generator: it reads the playbook in ``rules.md`` at the start of every session. Each round
does these things, in this order:

1. Read the reports after the cursor until ``job_samples`` runs wait (``runs``). With fewer, keep the cursor and the
   waiting runs, and open the next round when more reports came. Else these runs are the round's job.
2. For each run of the job: the Reflector analyses it and tags the playbook's bullets as helpful or harmful, and the
   Curator writes new bullets (``algorithm``). Code counts the tags and adds the bullets (``playbook``), so each run
   reads the playbook as the runs before it left it.
3. Remove the bullets that the runs found harmful, then those past ``max_bullets``, and render the playbook into its
   block of ``rules.md``. The text outside the block stays.
4. Import the serving harness with this ``rules.md`` and propose it. A recipe without tests serves the proposal.

The first round that proposes also gives a harness without rules the text of ``base_rules``.

What the script keeps in its state:

- ``progress``: the cursor, the waiting runs, and the job with its counts. The script writes it after each run, so an
  attempt or a round that goes on after a stop asks no model again for a run that it learned from, imports the same
  files and prints the same notes.
- ``playbook-<slot>-<n>``: the playbook of the job, in parts, since it can be larger than one state value.

The playbook of a job starts from the one in the served ``rules.md``, which has every bullet with its number and its
counts. So the playbook never runs ahead of the harness that serves: not when Reef refuses a harness, when a round
fails, when a person edits ``rules.md`` or goes back to an earlier harness, or when a new run starts.
"""

import hashlib
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from algorithm import ReplyError, curate, reflect
from models import ModelUnavailableError, NoReplyError, model_of
from playbook import Playbook, bullet_tags, merged, normalized, playbook_in, rules_with
from reef_client import ReefClientError
from reef_client.recipe import Reef
from runs import Run, read_run

#: The file of the harness that holds the playbook: the rules that every session of the agent reads.
RULES_FILE = "rules.md"
#: The seconds until the next round when a model does not answer, and the rounds without an answer after which the job
#: goes on without the run, so that a run whose calls always run out of time stops no later one.
RETRY_SECONDS = 300
MAX_WAITS = 12
#: The seconds after which a round starts no other run, but leaves the rest of the job to the next round, and the most
#: seconds that the two model calls of one run may take. Both together leave time to import the harness: Reef stops a
#: script at ``src.timeout_sec`` and counts the attempt as failed.
ROUND_SECONDS = 1800
RUN_SECONDS = 1500
#: The marks of the calls that the script remembers, so that a second report on a call teaches nothing.
REMEMBERED_CALLS = 2000
#: These limits keep ``progress`` below the 1 MiB that Reef takes as one state value: the most runs of one round, and
#: the runs without a usable reply that the notes list, with the most characters of the name and the reason of each.
MAX_JOB_SAMPLES = 1000
LISTED_SKIPS = 100
SKIP_CHARACTERS = 100
#: The characters of one part of the playbook's JSON. A state value writes some of them as two.
PART_CHARACTERS = 500_000
#: The most bytes of the paths and the texts of a harness that Reef imports.
MAX_TREE_BYTES = 16 * 1024 * 1024

started = time.monotonic()
reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 1))
max_traces_per_step = int(config.get("max_traces_per_step", 0))
sections = tuple(" ".join(str(section).split()) for section in config.get("sections", ()))
max_bullets = int(config.get("max_bullets", 100))
prune_margin = int(config.get("prune_margin", 2))
base_rules = str(config.get("base_rules") or "").strip()
if not 1 <= job_samples <= MAX_JOB_SAMPLES or max_traces_per_step < 0:
    raise SystemExit(f"job_samples is from 1 to {MAX_JOB_SAMPLES}, and max_traces_per_step at least 0 (no limit)")
if not sections or not all(sections) or len({normalized(section) for section in sections}) < len(sections):
    raise SystemExit("sections must be one or more names, each non-empty and different from the others")
if max_bullets < 1 or prune_margin < 1:
    raise SystemExit("max_bullets and prune_margin must be at least 1")
number = reef.round.round
serving = reef.round.serving_artifact
if serving is None:
    raise SystemExit("the scenario serves no harness to add a playbook to")
model = model_of(reef, str(config.get("model", "served")), config)
if 2 * model.timeout_s > RUN_SECONDS:
    raise SystemExit(f"timeout_s of the model is at most {RUN_SECONDS // 2}: a run makes two calls in one round")


def save_progress() -> None:
    """Write ``progress``."""
    reef.state.set("progress", progress)


def save_playbook(playbook: Playbook) -> None:
    """Write ``playbook`` in parts and name them in ``progress``, which the caller then writes. The parts go to the
    slot that ``progress`` does not name, so the state always holds the whole playbook of the last ``progress``."""
    text = json.dumps(playbook.to_json())
    slot = 1 - progress["playbook"]["slot"]
    starts = range(0, len(text), PART_CHARACTERS)
    for part, start in enumerate(starts):
        reef.state.set(f"playbook-{slot}-{part}", text[start : start + PART_CHARACTERS])
    progress.update(playbook={"slot": slot, "parts": len(starts)}, next_number=playbook.next_number)


def playbook_keys() -> list[str]:
    """The state keys of the playbook that ``progress`` names, in the order of its parts."""
    return [f"playbook-{progress['playbook']['slot']}-{part}" for part in range(progress["playbook"]["parts"])]


def next_round_for(count: int) -> None:
    """Open the next round once ``count`` reports came after the cursor."""
    reef.resume_when(new_records=count, after_sequence=progress["through"], request_type="report")


def read_waiting_runs() -> None:
    """Read the reports after the cursor until ``job_samples`` runs wait, and move the cursor past each report read. A
    run waits as the sequence of its report: an ID can have any length."""
    for row in reef.records(after_sequence=progress["through"], request_type="report"):
        if len(progress["waiting"]) >= job_samples:
            return
        progress["through"] = row["sequence"]
        run = read_run(reef, row["agent_record_id"], progress["taken"])
        if run is not None:
            progress["waiting"].append(row["sequence"])
            progress["taken"] = [*progress["taken"], *run.calls][-REMEMBERED_CALLS:]


def kept_reports(sequences: Sequence[int]) -> dict[int, str]:
    """The record ID of each report of ``sequences``, by its sequence, that the scenario still keeps."""
    found = {}
    for row in reef.records(after_sequence=sequences[0] - 1, request_type="report"):
        if row["sequence"] > sequences[-1]:
            break
        found[row["sequence"]] = row["agent_record_id"]
    return found


def new_job(runs: Sequence[int]) -> dict[str, Any]:
    """The job of the reports with the sequences ``runs``, before its first run. It writes the playbook that serves as
    the playbook of the job.

    ``parent`` is the harness that serves. ``done`` counts the reports that the job is through with, ``runs_found``
    the runs among them and ``read`` those that the Reflector read. ``counts`` holds the counts of the notes, and
    ``skipped`` the first ``LISTED_SKIPS`` runs without a usable reply. ``first_wait`` is the first of the
    rounds in a row in which the next run got no answer of the model, or None. ``round`` is the round that finished the
    job, and None before.
    """
    save_playbook(playbook_in(files.get(RULES_FILE, ""), progress["next_number"]))
    return {
        "runs": list(runs),
        "parent": serving,
        "done": 0,
        "runs_found": 0,
        "read": 0,
        "counts": {},
        "skipped": [],
        "first_wait": None,
        "round": None,
    }


def learn(run: Run, playbook: Playbook) -> tuple[Playbook, Counter, str | None]:
    """What ``run`` teaches: ``playbook`` with its tags and its bullets, the counts of both, and why the run taught
    nothing or not all that it could, or None. The tags of a reflection count also when the Curator gives no usable
    reply. ``ModelUnavailableError`` when the model does not answer now."""
    counts: Counter = Counter()
    try:
        reflection = reflect(model, playbook, sections, run)
        tags = bullet_tags(reflection.get("bullet_tags", []), playbook)
        playbook = playbook.tagged(tags)
        counts.update(f"{tag}_tags" for tag in tags.values())
        operations = curate(model, playbook, sections, max_bullets, reflection, run)
    except (ReplyError, NoReplyError) as exc:
        return playbook, counts, str(exc)
    playbook, outcomes = merged(playbook, operations, sections)
    counts.update(outcomes)
    return playbook, counts, None


def skip(trace: str, reason: str) -> None:
    """Note in the job that the run ``trace`` taught nothing, or not all that it could, and why."""
    if len(job["skipped"]) < LISTED_SKIPS:
        job["skipped"].append({"trace": trace[:SKIP_CHARACTERS], "reason": reason[:SKIP_CHARACTERS]})
    else:
        job["counts"]["skipped_more"] = job["counts"].get("skipped_more", 0) + 1


def with_rules(text: str) -> dict[str, str]:
    """The files of the serving harness with ``text`` as its ``rules.md``, and without this file for an empty one."""
    others = {path: content for path, content in files.items() if path != RULES_FILE}
    return {**others, RULES_FILE: text} if text else others


def room_for_bullets(playbook: Playbook) -> int:
    """The bytes that an import has left for the lines of ``playbook``, beside the rest of the harness."""
    names = dict.fromkeys((*sections, *(bullet.section for bullet in playbook.bullets)))
    rest = with_rules(rules_with(rules, "\n\n".join(f"### {name}" for name in names)))
    return MAX_TREE_BYTES - sum(len(path.encode()) + len(text.encode()) for path, text in rest.items())


def refused(exc: ReefClientError) -> str:
    """Why Reef refused a harness, for a refusal of its files (400, 413); any other error is raised again."""
    if exc.status not in (400, 413):
        raise exc
    return str(exc)


def publish(candidate: Mapping[str, str]) -> str | None:
    """Import the harness ``candidate``, edited from the serving one, and propose it; answer why Reef refused it, or
    None. A harness without a change makes no artifact. A repeat finds the same artifact: the key names the parent and
    the files."""
    if candidate == files:
        return None
    request = json.dumps([serving, candidate], sort_keys=True)
    key = f"harness-{hashlib.sha256(request.encode()).hexdigest()[:32]}"
    try:
        reef.propose(reef.import_artifact(candidate, key=key, parent_artifact_id=serving))
    except ReefClientError as exc:
        return refused(exc)
    return None


tree = reef.artifact_tree(serving)
files = tree.files
if all(part["path"] != RULES_FILE for part in tree.parts.values()):
    raise SystemExit(
        f"ACE writes its playbook into {RULES_FILE}, and the {tree.adapter} harness tree takes no such file: set "
        "harness.adapter to an adapter whose tree has rules"
    )
# ``playbook`` names the parts of the job's playbook, and ``next_number`` is the number of the next new bullet.
# ``base_rules_round`` is the first round that proposed, and None before.
progress = {
    "through": 0,
    "waiting": [],
    "taken": [],
    "playbook": {"slot": 1, "parts": 0},
    "next_number": 1,
    "base_rules_round": None,
    "job": None,
    **reef.state.get("progress", {}),
}
rules = files.get(RULES_FILE, "")
if base_rules and not rules.strip() and progress["base_rules_round"] in (None, number):
    rules = f"{base_rules}\n"
job = progress["job"]
if job is not None and job["round"] not in (None, number):
    # An earlier round finished it. A job of this round is there when an attempt finished it and then stopped: the
    # round lost its proposal then, so this attempt imports and proposes the same harness again.
    job = None
if job is None:
    read_waiting_runs()
    if len(progress["waiting"]) < job_samples:
        refusal = publish(with_rules(rules))
        if refusal is not None:
            print(f"the base rules do not serve: {refusal}")
        progress["job"] = None
        if progress["base_rules_round"] is None:
            progress["base_rules_round"] = number
        save_progress()
        next_round_for(job_samples - len(progress["waiting"]))
        raise SystemExit(0)
    job = new_job(progress["waiting"])
    progress.update(waiting=[], job=job)
    save_progress()
elif job["parent"] != serving:
    # Another harness serves since the job began: each run reads its playbook now, so the job starts again.
    job = new_job(job["runs"])
    progress["job"] = job
    save_progress()

playbook = Playbook.from_json(json.loads("".join(reef.state.get(key) for key in playbook_keys())))
reports = kept_reports(job["runs"]) if job["done"] < len(job["runs"]) else {}
for sequence in job["runs"][job["done"] :]:
    if time.monotonic() - started > ROUND_SECONDS:
        print(f"{job['done']} of {len(job['runs'])} runs are done: the next round goes on")
        reef.resume_when(at=time.time())
        raise SystemExit(0)
    # The calls of this run are in progress["taken"] since the script chose it.
    run = read_run(reef, reports[sequence], ()) if sequence in reports else None
    if run is None:
        skip(reports.get(sequence, f"report {sequence}"), "the scenario no longer keeps its records")
    elif run.is_run:
        if not max_traces_per_step or job["read"] < max_traces_per_step:
            try:
                playbook, counts, reason = learn(run, playbook)
            except ModelUnavailableError as exc:
                if job["first_wait"] is None:
                    job["first_wait"] = number
                # The number of the round counts, so an attempt that runs again does not count its round twice.
                if number - job["first_wait"] + 1 < MAX_WAITS:
                    save_progress()
                    print(f"{exc}: the next round goes on in {RETRY_SECONDS} s")
                    reef.resume_when(at=time.time() + RETRY_SECONDS)
                    raise SystemExit(0) from None
                counts, reason = Counter(), f"no answer in {MAX_WAITS} rounds: {exc}"
            job["counts"] = dict(Counter(job["counts"]) + counts)
            job["read"] += 1
            if reason is not None:
                skip(run.record, reason)
            save_playbook(playbook)
        job["runs_found"] += 1
    job.update(done=job["done"] + 1, first_wait=None)
    save_progress()

pruned = playbook.pruned(prune_margin)
kept = pruned.capped(max_bullets)
kept = kept.within(room_for_bullets(kept))
refusal = publish(with_rules(rules_with(rules, kept.text(sections))))
counts = Counter(job["counts"])
notes = {
    "traces": len(job["runs"]),
    "runs": job["runs_found"],
    "read": job["read"],
    "skipped": job["skipped"],
    "skipped_more": counts["skipped_more"],
    **{name: counts[name] for name in ("helpful_tags", "harmful_tags", "added", "duplicates", "refused", "ignored")},
    "pruned": len(playbook.bullets) - len(pruned.bullets),
    "capped": len(pruned.bullets) - len(kept.bullets),
    "bullets": len(kept.bullets),
    "refusal": refusal,
}
print(json.dumps(notes, ensure_ascii=False))
job["round"] = number
if progress["base_rules_round"] is None:
    progress["base_rules_round"] = number
save_progress()
state_keys = reef.state.keys()
for key in state_keys:
    if key.startswith("playbook-") and key not in playbook_keys():
        reef.state.delete(key)
next_round_for(job_samples)
