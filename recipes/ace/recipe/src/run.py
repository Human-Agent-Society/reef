#!/usr/bin/env python3
"""One round of the ACE recipe: learn from the next reported runs, and propose the harness with the new playbook.

The served agent is ACE's Generator: it reads the playbook in ``rules.md`` at the start of every session. A round does
these steps:

1. Take the next ``job_samples`` reports after the cursor, the last report that a round learned from. Without enough
   reports, the next round opens when the missing ones came.
2. For each run, call the Reflector, which analyses the run and tags the playbook's bullets as helpful or harmful, and
   then the Curator, which writes new bullets. Code counts the tags and adds the bullets (``playbook.py``), so each run
   reads the playbook as the runs before it left it. A reply that is not the asked JSON skips its run.
3. Remove the bullets that the runs found harmful, then those past the cap, and render the playbook into its block of
   ``rules.md``. The text outside the block stays.
4. Import the harness with this ``rules.md`` as a new version and propose it. The recipe has no tests, so it serves.

The first round of a run also gives a harness without rules the text of ``base_rules``.

The playbook lives in the served ``rules.md`` alone. Each batch starts from the version that serves, so a version that
Reef or a person refuses, or a person's edit of ``rules.md``, never leaves another playbook in the state. The state is
one value, written after each run of a batch. So a round that fails, or whose model does not answer, goes on after the
last run that was finished, and asks no model twice for it. Each part of the state has a limit, so that the value stays
below the 1 MiB that Reef takes.
"""

import hashlib
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from model import Model, ModelRefusedError, ModelUnavailableError, SettingsError
from playbook import Playbook, bullet_tags, merged, normalized, playbook_in, rules_with
from reef_client import ReefClientError
from reef_client.recipe import Reef
from runs import Run, read_run, untrusted_text

PROMPTS = Path(__file__).with_name("prompts")
REFLECTOR_PROMPT = (PROMPTS / "reflector.md").read_text(encoding="utf-8")
CURATOR_PROMPT = (PROMPTS / "curator.md").read_text(encoding="utf-8")
#: The file of the harness that holds the playbook: the rules that every session of the agent reads.
RULES_FILE = "rules.md"
#: The state key of the script's one value.
STATE = "ace"
#: The seconds until the next round when the model did not answer.
MODEL_WAIT_SECONDS = 300.0
#: The rounds that a run waits for its model before the batch goes on without it.
MODEL_WAITS = 12
#: The limits of the parts of the state, whose JSON Reef takes up to 1 MiB: the reports of one batch, the marks of the
#: newest calls that a batch took, the bytes of the open batch's playbook, and the listed runs without a usable reply,
#: each with this many characters of its name and of its reason.
MAX_JOB_SAMPLES = 1000
LEARNED_CALLS = 2000
PLAYBOOK_BYTES = 1 << 19
LISTED_SKIPS = 100
SKIP_CHARS = 100

reef = Reef.from_env()
config = reef.config
number = reef.round.round


def initial_state() -> dict:
    """The state of a run's first round.

    ``through`` is the cursor: the sequence of the last report that a batch took. ``learned`` lists the marks of the
    newest calls that the batches took (``read_run``). ``next_number`` is the number of the next bullet's id.
    ``adds_base_rules`` says whether the harness still gets ``base_rules`` when it has none. ``batch`` is the open batch, or None (``new_batch``).
    ``proposed`` is the last version that a round proposed, with the round's number, or None.
    """
    return {
        "through": 0,
        "learned": [],
        "next_number": 1,
        "adds_base_rules": True,
        "batch": None,
        "proposed": None,
    }


def next_reports(state: Mapping, size: int) -> tuple[list[int], list[str], int, int]:
    """The sequences of the next ``size`` reports after the cursor that give a run (``read_run``), fewer when no more
    came, with the marks of the calls of their runs, the sequence of the report before the first of them, and that of
    the last report read."""
    reports: list[int] = []
    calls: list[str] = []
    before = read = state["through"]
    for row in reef.records(after_sequence=read, request_type="report"):
        run = read_run(reef, row["agent_record_id"], [*state["learned"], *calls])
        read = row["sequence"]
        if run is None:
            if not reports:
                before = read
            continue
        reports.append(row["sequence"])
        calls += run.calls
        if len(reports) == size:
            break
    return reports, calls, before, read


def new_batch(state: Mapping, reports: Sequence[int]) -> dict:
    """The batch of the reports with the sequences ``reports``, before its first run.

    ``artifact`` is the version that serves, and ``playbook`` its playbook, which the runs change. ``done`` counts the
    finished reports, ``runs`` the runs among them and ``read`` those that the Reflector read. ``counts`` holds the
    counts of the notes and ``skipped`` the first ``LISTED_SKIPS`` runs without a usable reply. ``waited`` counts
    the rounds that the next run waited for its model.
    """
    served = reef.artifact_tree(str(reef.round.serving_artifact)).files.get(RULES_FILE, "")
    return {
        "artifact": reef.round.serving_artifact,
        "playbook": playbook_in(served, state["next_number"]).within(PLAYBOOK_BYTES).to_json(),
        "reports": list(reports),
        "done": 0,
        "runs": 0,
        "read": 0,
        "counts": {},
        "skipped": [],
        "waited": 0,
    }


def report_ids(reports: Sequence[int]) -> dict[int, str]:
    """The record ID of each of the ``reports``, by its sequence, that the scenario still keeps."""
    found = {}
    for row in reef.records(after_sequence=reports[0] - 1, request_type="report"):
        if row["sequence"] > reports[-1]:
            break
        found[row["sequence"]] = row["agent_record_id"]
    return found


def skip(batch: dict, trace: str, reason: str) -> None:
    """Note in ``batch`` that the run ``trace`` taught nothing, or not all that it could, and why."""
    if len(batch["skipped"]) < LISTED_SKIPS:
        batch["skipped"].append({"trace": trace[:SKIP_CHARS], "reason": reason[:SKIP_CHARS]})
    else:
        batch["counts"]["skipped_more"] = batch["counts"].get("skipped_more", 0) + 1


def reply_object(reply: str, key: str) -> dict | None:
    """The first JSON object in ``reply`` that has ``key``, with any text or code fence around it; None when the reply
    has no such object."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(reply):
        if char != "{":
            continue
        try:
            value = decoder.raw_decode(reply, start)[0]
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and key in value:
            return value
    return None


def reflect(model: Model, playbook: Playbook, sections: Sequence[str], run: Run) -> dict | None:
    """The Reflector's analysis of ``run``: the JSON object of its reply that has a ``key_insight``, and whose
    ``bullet_tags`` is a list when present; None when the reply has no such object."""
    data = (
        f"Playbook:\n{playbook.text(sections) or '(empty)'}\n\n"
        f"Trace:\n{untrusted_text(run.text, 'recorded trace')}"
    )
    reflection = reply_object(model.chat(REFLECTOR_PROMPT, data), "key_insight")
    if reflection is None or not isinstance(reflection.get("bullet_tags", []), list):
        return None
    return reflection


def curate(
    model: Model, playbook: Playbook, sections: Sequence[str], max_bullets: int, reflection: Mapping, run: Run
) -> list | None:
    """The Curator's operations for ``reflection``: the ``operations`` list of the JSON object in its reply, or None
    when the reply has no such object."""
    data = (
        f"Sections: {json.dumps(list(sections), ensure_ascii=False)}\n"
        f"The playbook holds {len(playbook.bullets)} bullets and keeps at most {max_bullets}.\n\n"
        f"Playbook:\n{playbook.text(sections) or '(empty)'}\n\n"
        f"Reflection:\n{untrusted_text(json.dumps(reflection, ensure_ascii=False, indent=2), 'reflection')}\n\n"
        f"Task:\n{untrusted_text(run.task or '(none)', 'recorded task')}"
    )
    curation = reply_object(model.chat(CURATOR_PROMPT, data), "operations")
    return curation["operations"] if curation is not None and isinstance(curation["operations"], list) else None


def learn(model: Model, sections: Sequence[str], max_bullets: int, batch: dict, run: Run) -> None:
    """Change the playbook and the counts of ``batch`` by what ``run`` teaches. The tags of a reflection count also
    when the Curator gives no usable reply. When a model does not answer, ``batch`` stays as it was."""
    playbook = Playbook.from_json(batch["playbook"])
    counts = Counter(batch["counts"])
    skipped = None
    reflection = reflect(model, playbook, sections, run)
    if reflection is None:
        skipped = "the Reflector's reply is not the asked JSON"
    else:
        tags = bullet_tags(reflection.get("bullet_tags", []), playbook)
        playbook = playbook.tagged(tags)
        counts.update(f"{tag}_tags" for tag in tags.values())
        try:
            operations = curate(model, playbook, sections, max_bullets, reflection, run)
        except ModelRefusedError as exc:
            operations, skipped = None, f"the Curator: {exc}"
        else:
            if operations is None:
                skipped = "the Curator's reply is not the asked JSON"
        if operations is not None:
            playbook, outcomes = merged(playbook, operations, sections)
            counts.update(outcomes)
    kept = playbook.within(PLAYBOOK_BYTES)
    counts["capped"] += len(playbook.bullets) - len(kept.bullets)
    batch["playbook"], batch["counts"] = kept.to_json(), dict(counts)
    if skipped is not None:
        skip(batch, run.record, skipped)


def rules_of(state: Mapping, rules: str) -> str:
    """The served ``rules``, or ``base_rules`` for a harness without rules in the first round of the run."""
    base = str(config.get("base_rules") or "").strip()
    return f"{base}\n" if state["adds_base_rules"] and base and not rules.strip() else rules


def import_rules(state: dict, artifact: str, files: Mapping[str, str], rules: str) -> None:
    """Import ``files``, the harness of the version ``artifact``, with ``rules`` as its ``rules.md``, and note the new
    version in ``state`` for ``main`` to propose. Unchanged rules make no version, and neither do rules that Reef's
    check of the harness refuses: the served playbook stays."""
    if rules == files.get(RULES_FILE, ""):
        return
    changed = {path: text for path, text in files.items() if path != RULES_FILE}
    if rules:
        changed[RULES_FILE] = rules
    # The key names the content, so an attempt that runs again finds what the first one imported.
    key = hashlib.sha256(f"{artifact}\n{rules}".encode()).hexdigest()
    try:
        imported = reef.import_artifact(changed, key=f"rules-{key}", parent_artifact_id=artifact)
    except ReefClientError as exc:
        if exc.status not in (400, 413):
            raise
        print(f"kept the served playbook: Reef refused the new rules: {exc}")
        return
    state["proposed"] = {"round": number, "artifact": imported}


def finish_batch(state: dict, sections: Sequence[str], max_bullets: int, prune_margin: int) -> None:
    """Refine the batch's playbook once, after its last run, import it, and move the cursor past the batch."""
    batch = state["batch"]
    playbook = Playbook.from_json(batch["playbook"])
    pruned = playbook.pruned(prune_margin)
    kept = pruned.capped(max_bullets)
    counts = Counter(batch["counts"])
    notes = {
        "traces": len(batch["reports"]),
        "runs": batch["runs"],
        "read": batch["read"],
        "skipped": batch["skipped"],
        **{
            name: counts[name]
            for name in ("helpful_tags", "harmful_tags", "added", "duplicates", "refused", "ignored")
        },
        "pruned": len(playbook.bullets) - len(pruned.bullets),
        "capped": counts["capped"] + len(pruned.bullets) - len(kept.bullets),
        "bullets": len(kept.bullets),
        **({"skipped_more": counts["skipped_more"]} if counts["skipped_more"] else {}),
    }
    print(json.dumps(notes, ensure_ascii=False))
    files = reef.artifact_tree(batch["artifact"]).files
    rules = rules_with(rules_of(state, files.get(RULES_FILE, "")), kept.text(sections))
    import_rules(state, batch["artifact"], files, rules)
    state.update(
        through=batch["reports"][-1],
        next_number=kept.next_number,
        adds_base_rules=False,
        batch=None,
    )


def main() -> None:
    sections = tuple(" ".join(str(section).split()) for section in config.get("sections", ()))
    job_samples, max_traces = int(config.get("job_samples", 1)), int(config.get("max_traces_per_step", 0))
    max_bullets, prune_margin = int(config.get("max_bullets", 100)), int(config.get("prune_margin", 2))
    if not sections or not all(sections) or len({normalized(section) for section in sections}) < len(sections):
        raise SettingsError("sections must be one or more names, each non-empty and different from the others")
    if not 1 <= job_samples <= MAX_JOB_SAMPLES:
        raise SettingsError(f"job_samples is from 1 to {MAX_JOB_SAMPLES}")
    if max_bullets < 1 or prune_margin < 1 or max_traces < 0:
        raise SettingsError("max_bullets and prune_margin must be at least 1, and max_traces_per_step at least 0")
    model = Model.of_config(reef, config)
    serving = reef.round.serving_artifact
    if serving is None:
        raise SettingsError("the scenario serves no harness")
    tree = reef.artifact_tree(serving)
    if all(part["path"] != RULES_FILE for part in tree.parts.values()):
        raise SettingsError(
            f"ACE writes its playbook into {RULES_FILE}, and the {tree.adapter} harness tree takes no such file: "
            "set harness.adapter to an adapter whose tree has rules"
        )

    state = reef.state.get(STATE) or initial_state()
    done = state["proposed"] is not None and state["proposed"]["round"] == number
    read, missing = state["through"], job_samples
    if not done:
        # 1. The batch: an open one goes on, unless another version serves since; then it starts again from that one.
        batch = state["batch"]
        if batch is not None and batch["artifact"] != serving:
            batch = new_batch(state, batch["reports"])
        if batch is None:
            reports, calls, before, read = next_reports(state, job_samples)
            missing = job_samples - len(reports)
            if missing:
                state["through"] = before
            else:
                batch = new_batch(state, reports)
                state["learned"] = [*state["learned"], *calls][-LEARNED_CALLS:]
        state["batch"] = batch

        # 2. The runs, one after the other. The state keeps the playbook after each one.
        ids = {} if batch is None else report_ids(batch["reports"])
        while batch is not None and batch["done"] < len(batch["reports"]):
            sequence = batch["reports"][batch["done"]]
            # The batch took only runs that no batch before it learned from.
            run = read_run(reef, ids[sequence], ()) if sequence in ids else None
            if run is None:
                skip(batch, ids.get(sequence, f"report {sequence}"), "the scenario no longer keeps its records")
            elif run.is_run:
                if not max_traces or batch["read"] < max_traces:
                    try:
                        learn(model, sections, max_bullets, batch, run)
                    except ModelRefusedError as exc:
                        skip(batch, run.record, f"the Reflector: {exc}")
                    except ModelUnavailableError as exc:
                        batch["waited"] += 1
                        if batch["waited"] < MODEL_WAITS:
                            reef.state.set(STATE, state)
                            print(f"{exc}; the next round tries the run {run.record} again")
                            reef.resume_when(at=time.time() + MODEL_WAIT_SECONDS)
                            return
                        skip(batch, run.record, str(exc))
                    batch["read"] += 1
                batch["runs"] += 1
            batch["done"], batch["waited"] = batch["done"] + 1, 0
            reef.state.set(STATE, state)

        # 3. The new version: the playbook of the batch, or the base rules of the first round alone.
        if batch is not None:
            read, missing = batch["reports"][-1], job_samples
            finish_batch(state, sections, max_bullets, prune_margin)
        elif state["adds_base_rules"]:
            import_rules(state, serving, tree.files, rules_of(state, tree.files.get(RULES_FILE, "")))
            state["adds_base_rules"] = False
        reef.state.set(STATE, state)

    # 4. The proposal. An attempt that runs again after the state was written proposes the same version again.
    if state["proposed"] is not None and state["proposed"]["round"] == number:
        try:
            reef.propose(state["proposed"]["artifact"])
        except ReefClientError as exc:
            if exc.status != 400:
                raise
            # The rules wait for a person's review here: the version stays in the artifact list, and the served
            # playbook stays the one that the next batch starts from.
            print(f"the new version does not serve: {exc}")
    reef.resume_when(new_records=missing, after_sequence=read, request_type="report")


if __name__ == "__main__":
    try:
        main()
    except SettingsError as exc:
        # A person must correct the config or the deployment: no attempt can pass, so the run ends with the reason.
        reef.finish(str(exc)[:1000])
