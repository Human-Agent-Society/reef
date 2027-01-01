#!/usr/bin/env python3
"""Learn from scored reports, checkpointing each run before moving to the next one.

A batch can span multiple rounds. While a comparison runs, the checkpoint holds the extractor's
answer and the library *before* that report. Repeating the comparisons by key reconstructs the
update without counting it twice. Only the final library can be proposed.
"""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from algorithm import INDUCE_PROMPT, SKILL_ROOT, LibraryStep, Settings, Skill, extraction
from models import Model, ModelUnavailableError, NoReplyError
from reef_client.recipe import Reef
from replay import Replays, WaitingError, digest
from runs import Run, kept_record, reported_run, untrusted_text

REMEMBERED_CALLS = 1000
ROUND_SECONDS = 1800
MAX_WAITS = 12


def library_key(artifact: str) -> str:
    return "library-" + digest(artifact)


def recover(files: Mapping[str, str]) -> list[Skill]:
    """A new run can read an earlier run's skills but cannot recover its verification history."""
    library = []
    for path, text in sorted(files.items()):
        if not (path.startswith(SKILL_ROOT) and path.endswith("/SKILL.md") and text.startswith("---\n")):
            continue
        import yaml

        header, _, body = text[4:].partition("\n---\n")
        title, _, rest = body.strip().partition("\n")
        procedure, _, tail = rest.partition("\n\n## Check before you trust the result\n\n")
        check, _, bad = tail.partition("\n\nThe check must fail on this known bad result: ")
        slug = path[len(SKILL_ROOT) : -len("/SKILL.md")]
        try:
            fields = yaml.safe_load(header)
            if isinstance(fields, dict) and title.startswith("# ") and fields.get("name") == "sl-" + slug:
                library.append(
                    Skill(slug, title[2:], fields.get("description"), procedure.strip(), check, bad, False, 0, 0, 1)
                )
        except (ValueError, yaml.YAMLError):
            continue
    return library


def prompt(run: Run, skills: Sequence[Skill], settings: Settings) -> str:
    listing = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills) or "(no skills yet)"
    return INDUCE_PROMPT.substitute(
        score=f"{run.score:g}",
        success_score=f"{settings.success_score:g}",
        library=untrusted_text(listing, "skill library"),
        trace=run.text(),
    )


def collect(reef: Reef, progress: dict, settings: Settings) -> None:
    """Keep a cursor even across invalid reports and rounds with an incomplete batch."""
    for row in reef.records(after_sequence=progress["through"], request_type="report"):
        progress["through"] = row["sequence"]
        report = kept_record(reef, row["agent_record_id"])
        if report is None:
            continue
        run = reported_run(reef, report, progress["taken"])
        if run is None:
            continue
        progress["waiting"].append([run.record, run.score])
        progress["taken"] = [*progress["taken"], *run.calls][-REMEMBERED_CALLS:]
        if len(progress["waiting"]) == settings.job_samples:
            break


def wait_for_reports(reef: Reef, progress: dict, settings: Settings) -> None:
    reef.state.set("progress", progress)
    reef.resume_when(
        new_records=settings.job_samples - len(progress["waiting"]),
        after_sequence=progress["through"],
        request_type="report",
    )


def main(reef: Reef) -> None:
    started = time.monotonic()
    settings = Settings(**reef.config)
    number, serving = reef.round.round, reef.round.serving_artifact
    if serving is None:
        raise SystemExit("SkillLibrary needs a serving harness")
    progress = reef.state.get("progress", {"through": 0, "waiting": [], "taken": [], "job": None})
    job = progress["job"]
    if job and job["finished"] is not None and job["finished"] != number:
        progress["job"] = job = None
    if job is None:
        collect(reef, progress, settings)
        if len(progress["waiting"]) < settings.job_samples:
            wait_for_reports(reef, progress, settings)
            return
        # Stable sort preserves report order inside each score. The limit applies after sorting.
        runs = sorted(progress["waiting"], key=lambda row: row[1])[: settings.max_runs_per_step or None]
    else:
        runs = job["runs"]

    # If a person changed the serving harness while a replay ran, compare again on that harness.
    if job is None or job["parent"] != serving:
        job = {
            "step": number + 1,
            "parent": serving,
            "runs": runs,
            "library": reef.state.get(library_key(serving)),
            "events": [],
            "pending": None,
            "started": [],
            "ablations": 0,
            "comparisons": 0,
            "refusal": None,
            "waits": 0,
            "finished": None,
        }
        progress.update(waiting=[], job=job)

    replay = Replays(reef, settings, serving, job["step"])
    replay.started = job["started"]
    replay.comparisons, replay.refusal = job["comparisons"], job["refusal"]
    if job["library"] is None:
        job["library"] = [asdict(skill) for skill in recover(replay.files)]
    library = [Skill(**row) for row in job["library"]]
    update = LibraryStep(settings, job["step"], library, replay, job["ablations"])
    reef.state.set("progress", progress)
    extractor = Model(reef, settings.extract_model, settings.model_timeout_s)
    for record, score in runs[len(job["events"]) :]:
        if time.monotonic() - started > ROUND_SECONDS:
            reef.resume_when(at=time.time())
            return
        if job["pending"] is None:
            report = kept_record(reef, record)
            run = reported_run(reef, report, ()) if report is not None else None
            reason = "the scenario no longer keeps the run"
            if run is not None:
                try:
                    reply = extractor.ask(prompt(run, update.library, settings))
                except ModelUnavailableError:
                    job["waits"] += 1
                    if job["waits"] < MAX_WAITS:
                        reef.state.set("progress", progress)
                        reef.resume_when(at=time.time() + 300)
                        return
                    reason = "the extractor remained unavailable"
                except NoReplyError:
                    reason = "the extractor gave no reply"
                else:
                    answer = extraction(reply)
                    task = None
                    if score < settings.success_score and ("fields" in answer or answer.get("implicated")):
                        task = replay.task_of(run.task)
                    job["pending"] = {"answer": answer, "task": task}
                    job["refusal"] = replay.refusal
                    reef.state.set("progress", progress)
        if job["pending"] is None:
            event: dict[str, Any] = {"score": score, "result": f"skipped: {reason}"}
        else:
            try:
                event = update.learn(score, **job["pending"])
            except WaitingError as wait:
                reef.state.set("progress", progress)
                reef.resume_when(done=str(wait))
                return
        replay.started = []
        job["events"].append({"record": record, **event})
        job.update(
            library=[asdict(skill) for skill in update.library],
            ablations=update.ablations,
            comparisons=replay.comparisons,
            refusal=replay.refusal,
            pending=None,
            started=replay.started,
            waits=0,
        )
        reef.state.set("progress", progress)

    retired = update.retire()
    dropped = update.drop()
    refusal = replay.validate(update.library)
    if refusal is None:
        artifact = replay.artifact(update.library)
        # Counter-only changes belong to the existing artifact. A retry uses the job snapshot above.
        reef.state.set(library_key(artifact), [asdict(skill) for skill in update.library])
        if artifact != serving:
            reef.propose(artifact)
    notes = {
        "runs": len(runs),
        "events": job["events"],
        "comparisons": replay.comparisons,
        "replay_refusal": replay.refusal,
        "retired": retired,
        "dropped": dropped,
        "skills": len(update.library),
        "verified": sum(skill.verified for skill in update.library),
        "refused": refusal,
    }
    print(json.dumps(notes))
    job["finished"] = number
    wait_for_reports(reef, progress, settings)


if __name__ == "__main__":
    main(Reef.from_env())
