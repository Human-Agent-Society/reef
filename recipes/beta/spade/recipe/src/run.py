#!/usr/bin/env python3
"""One round of the SPADE recipe.

The rounds go through generations of tasks. Each generation takes these steps, in this order:

1. ``propose``: ask the Designer for ``count`` tasks, one call for each, through the skills in turn. Each prompt holds
   what the agent did on the tasks of the generation before. A reply that holds no usable task, or a task that was
   there before, is refused. The others are registered without a split, so nothing trains on them yet.
2. ``check``: evaluate the tasks with Harbor's oracle agent, which must score 1, and then with the nop agent, which
   must score less. The accepted tasks get their split; those of the eval split end here.
3. ``train``: train the policy on the train tasks, ``job_tasks`` in each job, one job after the other, and propose the
   artifact of each job. A recipe without tests serves it.
4. ``hint``: run each trained task ``hint_plays`` more times with its hint after the instruction, on the model that the
   scenario then serves. These rollouts come from an evaluation, so nothing trains on them.
5. ``close``: keep the report of the generation: the fate of each proposal, and the regret of each trained task, its
   mean reward with the hint minus its mean reward without it. The next generation's prompts read it. The report in
   the state counts. The script also prints it, but a stop can lose that line.

A round goes through the steps until one has to wait for an evaluation, a job or a model, and the next round goes on
there. The state holds where the generation is in one value, ``progress``, the reply of each Designer call under a key
of its own before the script uses it, and the report of each generation. So an attempt after a stop repeats the same
requests to Reef with the same keys, and asks the Designer for no reply that the state holds. Only a stop between a
reply and its save asks once more for that reply.
"""

import hashlib
import json
import re
import statistics
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from designer import HINT_FILE, SYSTEM_PROMPT, ReplyRefusedError, content_hash, designer_prompt, task_files, write_task
from experience import INSTRUCTION_CHARS, experience_text, outcome_of, records_for, regret_of
from model import Model, ModelRefusedError, ModelUnavailableError, OversizeReplyError
from reef_client import ReefClientError
from reef_client.recipe import Reef

STEPS = ("propose", "check", "train", "hint", "close")
DIFFICULTIES = ("easy", "medium", "hard")
SKILL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
#: The most proposals of a generation, whose fates one state value holds, and the most rollouts of a task with its hint.
MAX_COUNT = 64
MAX_HINT_PLAYS = 64
#: The options that Reef lets a round set of its terminus-2 agent: the type of each one, and its lowest and highest
#: value. Reef refuses another value only after the training, when the plays with the hint start.
AGENT_OPTIONS: dict[str, tuple[type, float, float]] = {
    "max_turns": (int, 1, 1000),
    "temperature": (float, 0, 2),
    "enable_summarize": (bool, False, True),
    "enable_thinking": (bool, False, True),
    "max_reply_tokens": (int, 1, 131_072),
    "score_full_context": (bool, False, True),
}
#: The seconds after which a round starts no Designer call, and the longest that one call may take: together they end
#: before ``timeout_sec`` of ``recipe.yml``.
PROPOSE_SECONDS = 3600.0
MAX_CALL_SECONDS = 3000.0
#: The seconds before the next round asks a model that did not answer again, and the times in a row that it may not
#: answer. The generation then goes on with the tasks that it has; without a task, it waits on.
MODEL_RETRY_SECONDS = 60.0
MODEL_FAILURES = 30
#: The checks of one agent on a task that may give no score before the task is refused.
CHECK_ATTEMPTS = 3
#: The evaluations that may give a task no reward with its hint before the report says that it was not measured.
PLAY_ATTEMPTS = 3
#: The rounds in a row that the plays with the hint wait, ``MODEL_RETRY_SECONDS`` apart, until the version of the round
#: before has loaded. The generation then goes on without them.
VERSION_WAITS = 60
#: The most bytes of the JSON of one Designer reply that the state keeps (Reef's limit is 1 MiB for a value).
MAX_REPLY_BYTES = 1_000_000
#: The characters of an error that the state keeps, and the accepted tasks that a new one is compared with.
ERROR_CHARS = 400
REMEMBERED_TASKS = 2000
#: The file of a task whose text Reef gives the agent after the instruction.
EXTRA_INSTRUCTIONS_FILE = "extra_instructions.md"


def reef_refusal(refusal: ReefClientError) -> tuple[str, str]:
    """The code and the message of Reef's JSON error body ``{"error": {"code", "message", ...}, "request_id"}``.

    Recognizes the legacy ``model_not_ready:`` text prefix for rollback compatibility. Any other body gives an empty
    code and the whole body as the message.
    """
    try:
        body = json.loads(refusal.body)
    except ValueError:
        if refusal.body.startswith("model_not_ready:"):
            return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
        return "", refusal.body
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
        return error["code"], error["message"]
    if refusal.body.startswith("model_not_ready:"):
        return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
    return "", refusal.body


started_at = time.monotonic()
reef = Reef.from_env()
config = reef.config
number = reef.round.round
description = str(config["description"] or "")
generations = int(config["generations"])
count = int(config["count"])
skills = config["skills"]
difficulty = str(config["difficulty"])
turn_limit = int(config["turn_limit"])
hint_plays = int(config["hint_plays"])
hint_agent_options = config["hint_agent_options"]
eval_fraction = float(config["eval_fraction"])
job_tasks = int(config["job_tasks"])
if not description.strip():
    # A person must correct the config: no attempt can pass, so the run ends with the reason.
    reef.finish("config needs a description: what the tasks are about")
    raise SystemExit(0)
if not isinstance(skills, list) or not all(
    isinstance(skill, str) and SKILL_PATTERN.fullmatch(skill) for skill in skills
):
    raise SystemExit(f"skills lists names that match {SKILL_PATTERN.pattern}")
if difficulty not in DIFFICULTIES or turn_limit < 2:
    raise SystemExit(f"difficulty is one of {', '.join(DIFFICULTIES)}, and turn_limit at least 2")
if generations < 1:
    raise SystemExit("generations is at least 1")
if not 1 <= count <= MAX_COUNT or not 0 <= hint_plays <= MAX_HINT_PLAYS:
    raise SystemExit(f"count is from 1 to {MAX_COUNT}, and hint_plays from 0 to {MAX_HINT_PLAYS}")
if int(config["check_concurrency"]) < 1 or int(config["hint_concurrency"]) < 1:
    raise SystemExit("check_concurrency and hint_concurrency are at least 1")
if not isinstance(hint_agent_options, dict) or set(hint_agent_options) - set(AGENT_OPTIONS):
    raise SystemExit(f"hint_agent_options is an object of {', '.join(AGENT_OPTIONS)} alone")
for option, value in hint_agent_options.items():
    kind, lowest, highest = AGENT_OPTIONS[option]
    # JSON writes a whole temperature as an integer. A boolean is an integer in Python.
    is_kind = isinstance(value, (int, float) if kind is float else kind) and isinstance(value, bool) == (kind is bool)
    if not is_kind or not lowest <= value <= highest:
        rule = "true or false" if kind is bool else f"{kind.__name__} from {lowest} to {highest}"
        raise SystemExit(f"{option} of hint_agent_options is {rule}")
if hint_agent_options.get("score_full_context") and hint_agent_options.get("enable_summarize", True):
    raise SystemExit("score_full_context of hint_agent_options needs enable_summarize false")
if not 0 <= eval_fraction <= 1 or job_tasks < 1:
    raise SystemExit("eval_fraction is from 0 to 1, and job_tasks at least 1")
if not 0 < float(config["model_timeout_seconds"]) <= MAX_CALL_SECONDS:
    raise SystemExit(f"model_timeout_seconds is above 0 and at most {MAX_CALL_SECONDS:g}")


def new_generation(generation: int) -> dict[str, Any]:
    """The state of ``generation`` before its first proposal."""
    return {
        "generation": generation,
        "step": STEPS[0],
        # The first error that stopped the Designer or a hint play, and the calls in a row that no model answered.
        "error": "",
        "failures": 0,
        # Each proposal: {index, skill, name, item, hash, refusal, split, could_not_run, without_hint, with_hint,
        # rollouts, artifacts}. item is the ID of its registered task. rollouts has the number of plain and of hint
        # rollouts, and artifacts the version that each of the two ran on, None for one that Reef does not name.
        "proposals": [],
        # The check that runs: {agent, attempt, tasks}.
        "check": None,
        # The job that runs or is about to: {number, tasks, start}. start is the artifact that it trains from.
        "job": None,
        # The plays with the hint that run: {attempt, tasks, first_wait}. tasks has the item IDs of the tasks with their
        # hint. first_wait is the first of the rounds in a row that waited for the active version to load, or None.
        "play": None,
    }


progress: dict[str, Any] = reef.state.get("progress") or {
    **new_generation(0),
    # The number of the next job, the artifact of the last one with the round that proposes it, and the hashes of the
    # accepted tasks.
    "jobs": 0,
    "proposal": None,
    "accepted": [],
}


def save() -> None:
    reef.state.set("progress", progress)


def cut(text: object) -> str:
    """The start of ``text`` that the state keeps of an error, without the lone surrogates that no JSON store takes."""
    return str(text).encode("utf-8", "replace").decode("utf-8")[:ERROR_CHARS]


def key_of(kind: str, index: int | None = None) -> str:
    """The key of what a step writes: ``kind`` with the generation, and with the index of the proposal it is for."""
    key = f"{kind}-{progress['generation']:05d}"
    return key if index is None else f"{key}-{index:03d}"


def proposed_now() -> bool:
    """Whether this round proposes the artifact of a job, which serves only once the round is decided."""
    return progress["proposal"] is not None and progress["proposal"]["round"] == number


# -------------------------------------------------------------------------------------------------------- 1. propose


def propose_tasks() -> dict[str, Any] | None:
    """Make the proposals that the generation lacks. A model that does not answer ends the generation's proposals only
    when one of them is a usable task: without one, nothing else is left to do but to wait for the model."""
    proposals = progress["proposals"]
    last: list[Mapping[str, Any]] | None = None
    while len(proposals) < count and not progress["error"]:
        index = len(proposals)
        skill = skills[index % len(skills)] if skills else None
        reply = reef.state.get(key_of("reply", index))
        if reply is None:
            if time.monotonic() - started_at >= PROPOSE_SECONDS:
                return {}
            if last is None:
                last = last_records()
            prompt = designer_prompt(
                description,
                skill=skill,
                difficulty=difficulty,
                turn_limit=turn_limit,
                experience=experience_text(records_for(last, skill)),
                grounding=str(config["grounding"]),
            )
            try:
                reply = kept_reply(Model.of_config(reef, config).chat(SYSTEM_PROMPT, prompt))
            except OversizeReplyError as exc:
                reply = {"refusal": f"reply refused: {exc}"}
            except ModelUnavailableError as exc:
                progress["failures"] += 1
                print(f"proposal {index}: {exc}")
                if not open_tasks() or progress["failures"] < MODEL_FAILURES:
                    save()
                    return {"at": time.time() + MODEL_RETRY_SECONDS}
                progress["error"] = cut(exc)
                break
            except ModelRefusedError as exc:
                if not open_tasks():
                    raise SystemExit(str(exc)) from exc
                progress["error"] = cut(exc)
                break
            reef.state.set(key_of("reply", index), reply)
        proposals.append(proposal_of(index, skill, reply))
        progress["failures"] = 0
        save()
    progress["check"] = {"agent": "oracle", "attempt": 1, "tasks": open_tasks()}
    return None


def last_records() -> list[Mapping[str, Any]]:
    """The experience of the generation before this one; empty for the first."""
    report = reef.state.get(f"report-{progress['generation'] - 1:05d}") if progress["generation"] else None
    return [] if report is None else report["experience"]


def kept_reply(text: str) -> dict[str, str]:
    """A Designer reply as the state keeps it: ``{text}``, or ``{refusal}`` for one that a state value cannot hold."""
    reply = {"text": text.encode("utf-8", "replace").decode("utf-8")}
    if len(json.dumps(reply)) > MAX_REPLY_BYTES:
        return {"refusal": f"reply refused: it has more than {MAX_REPLY_BYTES} bytes of JSON"}
    return reply


def proposal_of(index: int, skill: str | None, reply: Mapping[str, str]) -> dict[str, Any]:
    """The proposal of ``reply``: its task, registered without a split, or why it is refused."""
    proposal: dict[str, Any] = {
        "index": index,
        "skill": skill,
        "name": None,
        "item": None,
        "hash": None,
        "refusal": reply.get("refusal", ""),
        "split": None,
        "could_not_run": False,
        "without_hint": None,
        "with_hint": None,
        "rollouts": [0, 0],
        "artifacts": [None, None],
    }
    if proposal["refusal"]:
        return proposal
    try:
        files = task_files(reply["text"])
        digest = content_hash(files)
        if digest in progress["accepted"] or any(digest == other["hash"] for other in progress["proposals"]):
            raise ReplyRefusedError("its task is a copy of an earlier one")
        proposal["name"], proposal["item"] = registered(proposal, files, key_of("task", index))
    except ReplyRefusedError as exc:
        proposal["refusal"] = cut(f"reply refused: {exc}")
        return proposal
    proposal["hash"] = digest
    return proposal


def registered(proposal: Mapping[str, Any], files: Mapping[str, str], key: str) -> tuple[str, str]:
    """Register the task of ``files`` for ``proposal`` as a benchmark of its own, and return its name and item ID.
    Reef refuses a whole benchmark for one task that Harbor cannot load, so each task has its own:
    ``ReplyRefusedError`` for such a task."""
    with tempfile.TemporaryDirectory(prefix="spade-") as work:
        directory = write_task(
            files,
            Path(work),
            generation=progress["generation"],
            index=proposal["index"],
            skill=proposal["skill"],
            difficulty=difficulty,
        )
        try:
            made = reef.register_tasks(key=key, directories=[directory])
        except ReefClientError as exc:
            if exc.status not in (400, 413):
                raise
            raise ReplyRefusedError(f"Reef does not take the task: {exc}") from exc
        return directory.name, made.tasks[directory.name]


def open_tasks() -> list[str]:
    """The item IDs of the tasks that nothing refused, in order."""
    return [proposal["item"] for proposal in progress["proposals"] if proposal["item"] and not proposal["refusal"]]


# ---------------------------------------------------------------------------------------------------------- 2. check


def check_tasks() -> dict[str, Any] | None:
    """Take the checks that ended and start the next one. Then give each accepted task its split."""
    check = progress["check"]
    # The benchmark holds each task that was registered, also one refused since: a repeated key has one request.
    items = [proposal["item"] for proposal in progress["proposals"] if proposal["item"]]
    if items:
        benchmark = reef.register_tasks(key=key_of("check"), tasks=items)
    while check["tasks"]:
        key = f"{key_of(check['agent'])}-{check['attempt']}"
        evaluation = reef.evaluate(
            key=key,
            harness=check["agent"],
            benchmark=benchmark,
            task_names=check["tasks"],
            max_concurrent_rollouts=int(config["check_concurrency"]),
        )
        if not evaluation.ended:
            return {"done": key}
        take_check(check, {row["task"]: row["rollouts"][0] for row in evaluation.tasks})
        save()
    held_out = []
    for proposal in progress["proposals"]:
        if proposal["item"] and not proposal["refusal"]:
            is_held_out = split_draw(proposal["name"]) < eval_fraction
            proposal["split"] = "eval" if is_held_out else "train"
            if is_held_out:
                held_out.append(proposal["item"])
    if held_out:
        reef.register_tasks(key=key_of("eval"), tasks=held_out, split="eval")
    return None


def take_check(check: dict[str, Any], rollouts: Mapping[str, Mapping[str, Any]]) -> None:
    """Take the ``rollouts`` of the agent of ``check`` by task. A rollout without a score says nothing about its task,
    so the check runs again, up to ``CHECK_ATTEMPTS`` times."""
    is_oracle = check["agent"] == "oracle"
    what = "the reference solution" if is_oracle else "doing nothing"
    unscored = []
    for proposal in progress["proposals"]:
        if proposal["item"] not in check["tasks"]:
            continue
        rollout = rollouts.get(proposal["item"], {"score": None, "error": "the evaluation did not run the task"})
        score = rollout["score"]
        if score is not None:
            # A verifier writes a number from 0 to 1. Reef itself takes any number.
            is_sound = score == 1 if is_oracle else 0 <= score < 1
            if not is_sound:
                rule = "not 1" if is_oracle else "below 0" if score < 0 else "not below 1"
                proposal["refusal"] = f"oracle check refused: {what} scored {score}, {rule}"
        elif check["attempt"] < CHECK_ATTEMPTS:
            unscored.append(proposal["item"])
        else:
            proposal["refusal"] = cut(f"oracle check refused: {what} got no score: {rollout['error']}")
    if unscored:
        check.update(attempt=check["attempt"] + 1, tasks=unscored)
    elif is_oracle:
        # A task that the reference solution does not solve needs no second sandbox.
        check.update(agent="nop", attempt=1, tasks=open_tasks())
    else:
        check["tasks"] = []


def split_draw(name: str) -> float:
    """The draw of the task ``name`` from 0 to 1: a hash of the split's seed and the name."""
    digest = hashlib.sha256(f"{int(config['split_seed'])}/{name}".encode()).digest()
    return int.from_bytes(digest, "big") / (1 << (8 * len(digest)))


# ---------------------------------------------------------------------------------------------------------- 3. train


def train_tasks() -> dict[str, Any] | None:
    """Take the end of the job that runs, and start the next one, until each train task has its rewards."""
    while True:
        if progress["job"] is None:
            left = [
                proposal["item"]
                for proposal in progress["proposals"]
                if proposal["split"] == "train" and proposal["without_hint"] is None and not proposal["could_not_run"]
            ]
            if not left:
                return None
            progress["job"] = {
                "number": progress["jobs"],
                "tasks": left[:job_tasks],
                "start": reef.round.start_artifact,
            }
            progress["jobs"] += 1
            save()
        job = progress["job"]
        key = f"job-{job['number']}"
        training = reef.train(
            key=key,
            sets=[reef.register_tasks(key=f"{key}-tasks", tasks=job["tasks"], split="train")],
            objective=str(config["objective"]),
            parameters=config["job_parameters"],
        )
        if not training.ended:
            return {"done": key}
        rewards = (training.metrics or {}).get("rollout_rewards") or {}
        for proposal in progress["proposals"]:
            if proposal["item"] not in job["tasks"]:
                continue
            own = rewards.get(proposal["item"]) or []
            if own:
                proposal["without_hint"], proposal["rollouts"][0] = statistics.fmean(own), len(own)
                proposal["artifacts"][0] = job["start"]
            else:
                # The task could not run: this says nothing about the Designer.
                proposal["could_not_run"] = True
                proposal["refusal"] = cut(training.error or "no rollout of the task ran")
        if training.state == "failed":
            print(f"job {job['number']} failed: {training.error}")
        elif training.artifact_id is None:
            print(f"job {job['number']} finished without an artifact: the version before serves on")
        else:
            progress["proposal"] = {"round": number, "artifact": training.artifact_id}
        progress["job"] = None
        save()
        if proposed_now():
            reef.propose(progress["proposal"]["artifact"])


# ----------------------------------------------------------------------------------------------------------- 4. hint


def play_with_hints() -> dict[str, Any] | None:
    """Run each trained task that has a hint with it, and take the rewards. A task whose reply has no hint keeps its
    reward without one, so its regret is 0. A task without a reward plays again, up to ``PLAY_ATTEMPTS`` times."""
    played = [proposal for proposal in progress["proposals"] if proposal["without_hint"] is not None]
    by_item: dict[str, dict[str, Any]] = {}
    for proposal in played:
        files = task_files(reef.state.get(key_of("reply", proposal["index"]))["text"])
        if HINT_FILE not in files:
            proposal["with_hint"] = proposal["without_hint"]
        elif hint_plays:
            files = {**files, EXTRA_INSTRUCTIONS_FILE: files[HINT_FILE]}
            try:
                item = registered(proposal, files, key_of("hint", proposal["index"]))[1]
            except ReplyRefusedError as exc:
                progress["error"] = progress["error"] or cut(f"no play of {proposal['name']} with its hint: {exc}")
            else:
                by_item[item] = proposal
    if progress["play"] is None:
        progress["play"] = {"attempt": 1, "tasks": list(by_item), "first_wait": None}
    play = progress["play"]
    while play["tasks"]:
        key = f"{key_of('hint')}-{play['attempt']}"
        is_last = play["attempt"] == PLAY_ATTEMPTS
        try:
            evaluation = reef.evaluate(
                key=key,
                model="active",
                harness="terminus-2",
                harness_kwargs=hint_agent_options,
                benchmark=reef.register_tasks(key=key_of("hint"), tasks=list(by_item)),
                task_names=play["tasks"],
                rollouts_per_task=hint_plays,
                max_concurrent_rollouts=int(config["hint_concurrency"]),
            )
        except ReefClientError as exc:
            code, message = reef_refusal(exc)
            if exc.status == 409 and code == "model_not_ready":
                # The wait is no attempt. The number of the round counts, so a round that runs again counts once.
                if play["first_wait"] is None:
                    play["first_wait"] = number
                waits = number - play["first_wait"] + 1
                if waits < VERSION_WAITS:
                    save()
                    print(f"the plays with the hint wait: {code}: {message}")
                    return {"at": time.time() + MODEL_RETRY_SECONDS}
                why = f"no plays with the hint, the active version did not load in {waits} rounds: {code}: {message}"
                progress["error"] = progress["error"] or cut(why)
                return None
            # Such as a scenario that serves no model.
            if exc.status not in (400, 404):
                raise
            print(f"Reef refused the plays with the hint: {exc}")
            if is_last:
                progress["error"] = progress["error"] or cut(f"no plays with the hint: {exc}")
                return None
            play.update(attempt=play["attempt"] + 1, first_wait=None)
            save()
            return {"at": time.time() + MODEL_RETRY_SECONDS}
        if not evaluation.ended:
            return {"done": key}
        unscored = []
        rollouts = {row["task"]: row["rollouts"] for row in evaluation.tasks}
        for item in play["tasks"]:
            proposal = by_item[item]
            own = rollouts.get(item) or [{"score": None, "error": "the evaluation did not run the task"}]
            scores = [rollout["score"] for rollout in own if rollout["score"] is not None]
            if scores:
                proposal["with_hint"], proposal["rollouts"][1] = statistics.fmean(scores), len(scores)
                proposal["artifacts"][1] = evaluation.model_artifact_id
                continue
            error = f"the plays of {proposal['name']} with its hint gave no reward: {own[0]['error']}"
            print(error)
            if is_last:
                progress["error"] = progress["error"] or cut(error)
            else:
                unscored.append(item)
        play.update(attempt=play["attempt"] + 1, tasks=unscored, first_wait=None)
        save()
    return None


# ---------------------------------------------------------------------------------------------------------- 5. close


def close_generation() -> dict[str, Any] | None:
    """Keep the report of the generation, and start the next one. An attempt after a stop finds the report."""
    generation, proposals = progress["generation"], progress["proposals"]
    if reef.state.get(key_of("report")) is None:
        report = generation_report(proposals)
        reef.state.set(key_of("report"), report)
        print(json.dumps(report))
    for proposal in proposals:
        reef.state.delete(key_of("reply", proposal["index"]))
    accepted = [proposal["hash"] for proposal in proposals if proposal["split"]]
    progress["accepted"] = [*progress["accepted"], *accepted][-REMEMBERED_TASKS:]
    progress.update(new_generation(generation + 1))
    save()
    return None


def generation_report(proposals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The report of the generation: ``proposals``, the fate of each one with the Designer's ``score``, and
    ``experience``, the records of the trained tasks for the next prompts.

    The score is the regret of the task, at least 0, and 0 for a refused proposal. It is null for a task of the eval
    split, for one that could not run, and, with the regret, for one whose plays with the hint gave no reward."""
    fates, experience = [], []
    for proposal in proposals:
        fate = {
            name: proposal[name]
            for name in (
                "index",
                "skill",
                "name",
                "item",
                "split",
                "refusal",
                "could_not_run",
                "rollouts",
                "artifacts",
            )
        }
        if proposal["without_hint"] is None:
            is_refused = bool(proposal["refusal"]) and not proposal["could_not_run"]
            fates.append({**fate, "score": 0.0 if is_refused else None})
            continue
        files = task_files(reef.state.get(key_of("reply", proposal["index"]))["text"])
        record = {
            "name": proposal["name"],
            "skill": proposal["skill"],
            "without_hint": proposal["without_hint"],
            "with_hint": proposal["with_hint"],
            "instruction": files["instruction.md"][:INSTRUCTION_CHARS],
        }
        experience.append(record)
        regret = regret_of(record)
        score = None if regret is None else max(regret, 0.0)
        fates.append({**fate, "score": score, "regret": regret, "outcome": outcome_of(record)})
    return {
        "generation": progress["generation"],
        "error": progress["error"],
        "proposals": fates,
        "experience": experience,
    }


# ------------------------------------------------------------------------------------------------- the round's order


run_step = dict(zip(STEPS, (propose_tasks, check_tasks, train_tasks, play_with_hints, close_generation), strict=True))
if proposed_now():
    # An attempt after a stop, whose round lost the proposal.
    reef.propose(progress["proposal"]["artifact"])
while progress["generation"] < generations:
    step = progress["step"]
    if step in ("propose", "hint") and proposed_now():
        # The Designer and the hint plays take the version that this round makes serve: the next round goes on.
        break
    condition = run_step[step]()
    if condition is not None:
        if condition:
            reef.resume_when(**condition)
        break
    if step != "close":
        progress["step"] = STEPS[STEPS.index(step) + 1]
        save()
else:
    reef.finish(f"{generations} generations ended")
