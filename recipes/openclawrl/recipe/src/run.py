#!/usr/bin/env python3
"""One round of the OpenClaw-RL recipe (arXiv:2603.10165): the served model learns from what follows each turn.

The agent uses Reef as its inference endpoint and sends no report. The feedback on a turn is its next state: the last
message of the request of the turn that follows it, such as the user's next message or the result of a tool. A judge
model, the process reward model (PRM), reads the reply and the next state. Its votes give the turn a score of +1, -1
or 0, and hindsight hints: what the next state shows would have improved the reply.

Each round does four things, in this order:

1. When the round before started a training job, wait for it to end, and propose its artifact once it finished. A
   recipe without tests serves the last candidate of a round once the round ends, so a round with a proposal ends
   here, and the next one reads on with the new version.
2. Read the model calls after the cursor, in their order, and find the turn that each call follows (``link``). A
   main turn is a call that ships its tools, or that the harness declares main (``x-reef-tag-turn-type``). The turn
   that a call follows is, in this order: the turn that it names in ``x-reef-parent``; the newest turn of its
   ``x-reef-tag-session`` session; the turn whose messages it continues (the record's ``trajectory``). A call is the
   next state of that turn when it comes at most ``session_ttl_s`` after it, does not repeat the turn's request, and
   does not only add the turn's own reply; else the turn waits on. In a tagged session, a call that repeats the
   newest turn's request is a client retry: the first turn keeps its place, and the retry is never judged. So a turn
   gets at most one next state, and a call is the next state of at most one turn.
3. Judge each turn with its next state (``prm.py``), ``prm_concurrency`` turns at a time, and keep each judgment in
   the state before anything uses it. A turn trains when the score is +1 or -1, or a hint is accepted. Its teacher
   candidates are its request with each accepted hint after the last user message; a turn with a score and no hint
   has one candidate without a hint, whose teacher reads the student's own sequence. Its reward is the score, 0 for a
   turn with hints only. Register each turn that trains as its own trajectory set at once, and keep its set in the
   pending list.
4. When ``job_samples`` pending turns are fresh, train the built-in ``openclawrl`` objective on them. A turn is
   fresh when the version that answered it is the serving one, or one of the ``max_artifact_lag`` versions that served
   before it. The next round opens when the job ends. Without a job, it opens when the calls that a job is missing
   came after the cursor, or at once when the round stopped reading after ``judge_budget_s``.

The state value ``progress`` holds what the next step needs: the cursor, the open tagged sessions, the turns that wait
for their next state (each for at most ``session_ttl_s``), the pending sets, the served versions, the job and
counters. It is one value, so each step writes all of its progress or none. A round that fails runs again as its next
attempt: it goes on from the last ``progress``, the judgments are kept before they are used, and each action has a
key that its repeat reuses.
"""

import hashlib
import json
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from prm import PRMClient, append_hint_to_messages, load_tokenizer, render_response, render_response_fallback
from reef_client import ReefClientError
from reef_client.recipe import Reef

#: The most teacher candidates of one record of register_set.
MAX_TEACHERS = 16
#: The most bytes of ``progress`` as JSON, below the 1 MiB that a state value holds. Above it, the oldest links go.
MAX_PROGRESS_BYTES = 900_000
#: The most calls that one batch links: one page of the records route.
PAGE_CALLS = 100

reef = Reef.from_env()
config = reef.config
job_samples = int(config.get("job_samples", 16))
max_artifact_lag = int(config.get("max_artifact_lag", 0))
session_ttl_s = float(config.get("session_ttl_s", 900.0))
max_open_sessions = int(config.get("max_open_sessions", 4096))
judge_budget_s = float(config.get("judge_budget_s", 1800.0))
prm_url = str(config.get("prm_url") or "").strip()
prm_tokenizer_path = str(config.get("prm_tokenizer_path", "")).strip()
prm_m = int(config.get("prm_m", 3))
prm_temperature = float(config.get("prm_temperature", 0.6))
prm_max_tokens = int(config.get("prm_max_tokens", 8192))
prm_timeout_s = float(config.get("prm_timeout_s", 3600.0))
prm_concurrency = int(config.get("prm_concurrency", 8))
prm_max_hint_candidates = int(config.get("prm_max_hint_candidates", 3))
job_parameters = dict(config.get("job_parameters", {}))
number = reef.round.round
if not (
    job_samples >= 1
    and max_artifact_lag >= 0
    and session_ttl_s > 0
    and max_open_sessions >= 1
    and judge_budget_s > 0
    and prm_m >= 1
    and prm_temperature >= 0
    and prm_max_tokens >= 1
    and prm_timeout_s > 0
    and prm_concurrency >= 1
    and 1 <= prm_max_hint_candidates <= MAX_TEACHERS
):
    raise SystemExit(
        "job_samples, max_open_sessions, prm_m, prm_max_tokens and prm_concurrency are from 1; session_ttl_s, "
        "judge_budget_s and prm_timeout_s above 0; max_artifact_lag and prm_temperature from 0; "
        f"prm_max_hint_candidates from 1 to {MAX_TEACHERS}"
    )
if not prm_url:
    # Without the PRM, no turn is judged, so nothing would train. A person must correct the config: no attempt can pass.
    reef.finish("config needs prm_url, the URL of the PRM's SGLang server: without it, nothing trains")
    raise SystemExit(0)
if not prm_tokenizer_path:
    raise SystemExit("prm_url needs prm_tokenizer_path, the PRM's tokenizer")


def kept_record(record_id: str) -> dict | None:
    """The record ``record_id`` with its ``call`` and ``trajectory``, or None when the scenario no longer keeps it."""
    try:
        return reef.record(record_id)
    except ReefClientError as exc:
        if exc.status == 404:
            return None
        raise


def digest(value: Any) -> str:
    """A short hash of the JSON value ``value``: it names a record in a key, and compares two requests."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def is_main_turn(row: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Whether the call ``record`` (listed as ``row``) is a main turn with a reply. A harness declares a call ``main``
    or ``side`` with ``x-reef-tag-turn-type``; without it, a call that ships its tools is main, and a call without
    tools, such as a title or a compaction summary, is a side call."""
    call = record.get("call")
    declared = str(row["tags"].get("turn-type") or "").strip().lower()
    return call is not None and declared != "side" and (declared == "main" or bool(call["tools"]))


def request_key(messages: list[dict[str, Any]]) -> list[list[Any]]:
    """The matching identity of a request: for each message its role, its text and its tool calls' (name, arguments).
    It leaves out tool call IDs, which a client may rewrite between turns."""
    return [
        [
            message["role"],
            message.get("content") or "",
            [
                [call["function"].get("name"), call["function"].get("arguments")]
                for call in message.get("tool_calls") or []
            ],
        ]
        for message in messages
    ]


class Links:
    """The linking of the calls after the cursor: the open tagged sessions and the turns that wait for their next
    state, as the state keeps them between rounds.

    Values: ``sessions`` maps the hash of each open tag to ``[turn, request hash, created_at]`` of its newest turn,
    least recently active first, at most ``max_open_sessions``. ``waiting`` maps each turn that may still get its next
    state to ``[created_at, request hash]``, oldest first. ``counts`` counts what linking and
    judging did.
    Purpose: ``link`` reads each call in order and answers the turn that it is the next state of.
    """

    def __init__(self, progress: Mapping[str, Any]) -> None:
        self.sessions: dict[str, list[Any]] = {tag: rest for tag, *rest in progress.get("sessions", [])}
        self.waiting: dict[str, list[Any]] = {turn: rest for turn, *rest in progress.get("waiting", [])}
        self.counts: dict[str, int] = dict(progress.get("counts", {}))

    def document(self) -> dict[str, Any]:
        """The part of ``progress`` that the constructor reads."""
        return {
            "sessions": [[tag, *rest] for tag, rest in self.sessions.items()],
            "waiting": [[turn, *rest] for turn, rest in self.waiting.items()],
            "counts": self.counts,
        }

    def count(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    def forget_oldest(self) -> None:
        """Forget the oldest tenth of the open sessions and of the waiting turns, and at least one of each."""
        for links in (self.sessions, self.waiting):
            for name in list(links)[: len(links) // 10 + 1]:
                links.pop(name)
                self.count("forgotten")

    def link(self, row: Mapping[str, Any], record: Mapping[str, Any]) -> str | None:
        """The turn whose next state is the call ``record`` (listed as ``row``), or None. That turn waits no more; the
        call, when it is a main turn, waits for its own next state."""
        if not is_main_turn(row, record):
            return None
        record_id, created_at = row["agent_record_id"], float(row["created_at"])
        messages = request_key(record["call"]["messages"])
        key = digest(messages)
        # A request that only adds a turn's own reply to its request is no next state of that turn.
        echo = digest(messages[:-1]) if messages and messages[-1][0] == "assistant" else None
        # The turn that the call names, else the newest turn of its session, else the turn that its messages continue.
        followed = row.get("parent")
        tag = str(row["tags"].get("session") or "").strip()
        self.count("tagged" if tag else "untagged")
        if tag:
            tag = digest(tag)
            for open_tag, (_, _, active_at) in list(self.sessions.items()):
                if created_at - active_at > session_ttl_s:
                    self.sessions.pop(open_tag)
            previous = self.sessions.pop(tag, None)
            if previous is not None and previous[1] == key:
                # A client retry: the first turn keeps its place, and the retry is never judged.
                self.sessions[tag] = previous
                self.count("retries")
                return None
            # A call that only adds the newest turn's reply leaves that turn in place: it still waits.
            extends = previous is not None and previous[1] == echo
            self.sessions[tag] = previous if extends else [record_id, key, created_at]
            if len(self.sessions) > max_open_sessions:
                self.sessions.pop(next(iter(self.sessions)))
                self.count("evicted")
            if followed is None and previous is not None:
                followed = previous[0]
        if followed is None and len(record["trajectory"]) >= 2:
            followed = record["trajectory"][-2]["record"]

        for turn, (waited_at, _) in list(self.waiting.items()):
            if created_at - waited_at > session_ttl_s:
                self.waiting.pop(turn)
        is_next_state = followed in self.waiting and self.waiting[followed][1] not in (key, echo)
        if is_next_state:
            self.waiting.pop(followed)
            self.count("bound")
        self.waiting[record_id] = [created_at, key]
        return followed if is_next_state else None


def served_versions(known: list[str]) -> list[str]:
    """The versions that served, oldest first, and last the one that serves now: at most ``max_artifact_lag + 1``.
    ``known`` holds those of the round before."""
    versions, serving = list(known), reef.round.serving_artifact
    if serving is not None and (not versions or versions[-1] != serving):
        versions.append(serving)
    return versions[-(max_artifact_lag + 1) :]


def fresh(pending: list[list[Any]], versions: list[str]) -> list[list[Any]]:
    """The pending ``[set, version]`` entries whose turn is fresh: its version is one of ``versions``. Without a known
    version, every turn is fresh."""
    return [entry for entry in pending if not versions or entry[1] in versions]


def read_batch(links: Links, cursor: int) -> tuple[list[tuple[dict, dict]], int]:
    """Link the calls after ``cursor`` in order, until ``prm_concurrency`` turns have their next state or
    ``PAGE_CALLS`` calls were read. Return each turn with the call of its next state, and
    the sequence of the last call read (``cursor`` when none came)."""
    batch: list[tuple[dict, dict]] = []
    through = cursor
    calls: dict[str, dict] = {}
    for read, row in enumerate(reef.records(after_sequence=cursor, request_type="inference"), start=1):
        through = row["sequence"]
        call = kept_record(row["agent_record_id"])
        if call is not None:
            calls[row["agent_record_id"]] = call
            turn_id = links.link(row, call)
            turn = None if turn_id is None else calls.get(turn_id) or kept_record(turn_id)
            if turn is not None:
                batch.append((turn, call))
        if len(batch) >= prm_concurrency or read >= PAGE_CALLS:
            break
    return batch, through


def judge_turn(prm: PRMClient, tokenizer: Any, turn: Mapping[str, Any], next_call: Mapping[str, Any]) -> dict:
    """The judgment of the turn ``turn`` by the call ``next_call``, ``{score, hints}``, kept in the state before it
    is returned: the PRM reads the whole reply, as the chat template renders it, and the last message of the next
    call's request."""
    call = turn["call"]
    reply = call["reply_message"]
    response_text = render_response(tokenizer, call["messages"], reply, call["tools"])
    response_text = response_text or render_response_fallback(reply)
    following = next_call["call"]["messages"]
    trailing = following[-1] if following else {}
    score, hints = prm.judge(response_text, trailing.get("content") or "", trailing.get("role", "user"))
    judgment = {"score": score, "hints": hints}
    reef.state.set(f"judgment-{digest(turn['agent_record_id'])}", judgment)
    return judgment


def teacher_record(turn: Mapping[str, Any], judgment: Mapping[str, Any]) -> dict | None:
    """The record of ``register_set`` for a judged turn, with its reward and teacher candidates, or None for a turn
    that does not train: a score of 0 and no accepted hint."""
    request, tools = turn["call"]["messages"], turn["call"]["tools"]
    score = judgment["score"]
    teachers: list[dict[str, Any]] = []
    if judgment["hints"] and request:
        teachers = [{"hint": hint, "messages": append_hint_to_messages(request, hint)} for hint in judgment["hints"]]
    if not teachers and score in (1.0, -1.0):
        # The un-enhanced anchor: its teacher reads the student's own sequence.
        teachers = [{"hint": "", "messages": None}]
    if not teachers:
        return None
    return {
        "agent_record_id": turn["agent_record_id"],
        "reward": score if score in (1.0, -1.0) else 0.0,
        "teachers": [{**teacher, "tools": tools} for teacher in teachers],
    }


# 1. The start of the round, kept the first time: wait for the job, or propose its artifact.
progress = dict(reef.state.get("progress", {}))
started = progress.get("training")
plan = reef.state.get(f"round-{number}")
if plan is None:
    plan = {"propose": None, "wait": None, "ended": None}
    training_key = started
    if training_key is not None:
        training = reef.training(training_key)
        if not training.ended:
            plan["wait"] = training_key
        else:
            plan["ended"] = training_key
            if training.state == "finished" and training.artifact_id is not None:
                plan["propose"] = training.artifact_id
    plan["versions"] = served_versions(progress.get("versions", []))
    reef.state.set(f"round-{number}", plan)
if plan["wait"] is not None:
    reef.resume_when(done=plan["wait"])
    raise SystemExit(0)
if started is not None and started != plan["ended"]:
    # An earlier attempt of this round started a job: the next round opens when it ends.
    reef.resume_when(done=started)
    raise SystemExit(0)
versions = plan["versions"]

try:
    tokenizer = load_tokenizer(prm_tokenizer_path)
except Exception as exc:  # The tokenizer is the deployment's: name it, and stop the round.
    raise SystemExit(f"the PRM tokenizer {prm_tokenizer_path!r} does not load: {exc!r}") from exc
prm = PRMClient(
    prm_url.rstrip("/") + "/generate",
    tokenizer,
    m=prm_m,
    temperature=prm_temperature,
    max_tokens=prm_max_tokens,
    timeout_s=prm_timeout_s,
    max_hint_candidates=prm_max_hint_candidates,
)

deadline = time.monotonic() + judge_budget_s
cursor = int(progress.get("cursor", 0))
pending = fresh(list(progress.get("pending", [])), versions)
jobs = int(progress.get("jobs", 0))
links = Links(progress)
stopped = False


def save(training: str | None = None) -> None:
    """Keep the progress of the round in one write. ``training`` is the key of the job that it started, or None."""
    values = {"cursor": cursor, "pending": pending, "versions": versions, "jobs": jobs, "training": training}
    while len(json.dumps(links.document())) > MAX_PROGRESS_BYTES - len(json.dumps(values)) and (
        links.sessions or links.waiting
    ):
        links.forget_oldest()
    reef.state.set("progress", {**values, **links.document()})


save()
if plan["propose"] is not None:
    # The candidate serves once Reef decides this round: end it now, and read on in the next one.
    reef.propose(plan["propose"])
    if len(pending) >= job_samples:
        # The turns that wait can fill the next job without another call.
        reef.resume_when(at=time.time())
    else:
        reef.resume_when(new_records=1, after_sequence=cursor, request_type="inference")
    raise SystemExit(0)
while True:
    # 4. Train once job_samples pending turns are fresh. A repeat of the round repeats the same train call.
    if len(pending) >= job_samples:
        key = f"job-{jobs}"
        reef.train(
            key=key,
            sets=[entry[0] for entry in pending[:job_samples]],
            objective="openclawrl",
            parameters=job_parameters,
        )
        jobs, pending = jobs + 1, pending[job_samples:]
        save(training=key)
        reef.resume_when(done=key)
        raise SystemExit(0)
    if time.monotonic() >= deadline:
        stopped = True
        break
    # 2. Link the next calls after the cursor.
    batch, through = read_batch(links, cursor)
    if through == cursor:
        break
    # 3. Judge the turns, prm_concurrency at a time. A judgment that an earlier attempt kept is not judged again.
    judgments: dict[str, Mapping[str, Any] | None] = {}
    to_judge = []
    for turn, next_call in batch:
        turn_id = turn["agent_record_id"]
        kept = reef.state.get(f"judgment-{digest(turn_id)}")
        if versions and turn.get("artifact_id") not in versions:
            # A turn of a version that no longer serves never trains: it is not judged.
            links.count("stale")
            judgments[turn_id] = None
        elif kept is not None:
            judgments[turn_id] = kept
        else:
            to_judge.append((turn, next_call))
    if to_judge:
        with ThreadPoolExecutor(max_workers=prm_concurrency) as workers:
            made = workers.map(lambda pair: judge_turn(prm, tokenizer, *pair), to_judge)
            judgments.update(zip((turn["agent_record_id"] for turn, _ in to_judge), made, strict=True))
    # Register each turn that trains as its own set, in the order of the calls.
    for turn, _ in batch:
        judgment = judgments[turn["agent_record_id"]]
        if judgment is None:
            continue
        links.count("judged")
        record = teacher_record(turn, judgment)
        if record is None:
            links.count("declined")
            continue
        trajectories = reef.register_set([record], key=f"turn-{digest(turn['agent_record_id'])}")
        if trajectories.trajectory_count > 0:
            links.count("registered")
            pending.append([trajectories.name, turn.get("artifact_id")])
    cursor = through
    save()
    for turn, _ in batch:
        reef.state.delete(f"judgment-{digest(turn['agent_record_id'])}")

# The next round opens at once when this one stopped reading, else when the calls that a job is missing came: each
# call gives at most one turn its next state.
reef.resume_when(
    new_records=1 if stopped else job_samples - len(pending), after_sequence=cursor, request_type="inference"
)
