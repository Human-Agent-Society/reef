"""Reefine's text answer: the served model answers a request with files, or learns one skill from failures.

A request is answered design first: the served model restates it, names what
triggers the behavior, what state the harness must know and what only the
user can provide, then writes the files; a second call reviews the files
against the request. What only the user can provide is declared as a
``requires`` item with a prompt sentence, never asked for by the change at
run time. A review that finds the answer short sends the request back, up to
``REQUEST_ATTEMPTS`` answers in all. Without a request the job learns
one skill from its failing traces. The prompts, their sections and the
words they take for each kind of harness are in ``prompts/``; the functions
here fill them in and build the short parts that depend on the request and
the adapter, such as the list of files a request may write. The backend owns
validation, evaluation, publication and review.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef.core.prompts import untrusted_text
from reef.core.training_request import TrainingRequest
from reef.harness.adapters import get_adapter
from reef.harness.adapters.parts import TreeLayout
from reef.harness.gateway import ModelCalls
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.train.harness_backend.contract import Services

#: The one adapter whose extension API Reefine knows; the others take rules, skills and commands from it.
from reef.train.harness_backend.methods.reefine.answer_formatting import (
    API_SECTION,
    DECLINED,
    ENV_WORDS,
    EXTENSION_ADAPTER,
    EXTENSIONS_SECTION,
    FAILURES_PROMPT,
    NO_TEXT_HINT,
    PI_EXTENSION_API,
    PLAN_NO_TOOL_SECTION,
    PLAN_PROMPT,
    PLAN_TOOLS_SECTION,
    PLATFORMS_SENTENCE,
    REQUEST_ATTEMPTS,
    REQUEST_PROMPT,
    RETRY_EARLIER_ANSWER,
    RETRY_REVIEWED_SECTION,
    RETRY_UNDELIVERED,
    RETRY_UNUSABLE_SECTION,
    REVIEW_AGAIN,
    REVIEW_PROMPT,
    UNRESTRICTED_AGENT,
    client_text,
    covers_more,
    design_text,
    failures_section,
    failures_text,
    file_lines,
    files_in_short,
    files_view,
    harness_section,
    json_object_in,
    json_values,
    kept_design,
    parse_answer,
    parse_answer_requires,
    parse_review,
    request_config_keys,
    request_parts,
    review_commands,
    slipped_json,
    undeclared_env,
    unrestricted_agents,
    widened_permissions,
)
from reef.train.harness_backend.methods.reefine.harness_facts import harness_facts
from reef.train.harness_backend.workspace import Trace


@dataclass(frozen=True)
class Answer:
    """What a request job answers: the change, what it needs, and what the job records.

    Values: ``patch`` changes the head tree, or is the empty patch when the
    job changes nothing. ``requires`` are the requires items the change
    adds, each through the screens of ``screened_requires``; the empty patch
    adds none. ``notes`` are what the job records (``metrics.method_notes``,
    shown on the job page): ``design``, as ``kept_design`` cuts it;
    ``review``, or ``review_failure`` when the review did not run;
    ``refused_requires`` and ``undeclared_env``, the ``requires``
    items refused and the variables an extension reads that no item names;
    ``attempts``, ``kept_attempt`` and ``dropped_attempts`` of the request
    loop; and, for the agent, ``agent`` (its run) and ``unread`` (the files
    it left that the candidate leaves out). They hold ``failure`` (or
    ``declined``, for a design that says no file can deliver the request),
    why nothing changes, exactly when the patch is empty.
    Purpose: ``answer_request`` and the agent make it; ``ReefineMethod``
    writes ``patch`` into the job's tree and returns the rest.
    """

    patch: TreePatch
    requires: tuple[Mapping[str, Any], ...] = ()
    notes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        empty = not self.patch.changes
        if empty != ("failure" in self.notes or "declined" in self.notes):
            raise ValueError("an Answer's notes say why under failure or declined exactly when its patch is empty")
        if empty and self.requires:
            raise ValueError("an Answer with the empty patch adds no requires item")


@dataclass(frozen=True)
class WrittenAnswer:
    """An answer whose files pass validation.

    Values: ``patch`` is the change, and the patched head tree passes
    validation; ``added`` are the requires items the reply added; ``notes``
    are what the job records (the design, the review, what was refused or
    undeclared).
    Purpose: ``answer_once`` makes one per usable answer; the loop keeps
    the one with the fewest uncovered points, and the job answers with it.
    """

    patch: TreePatch
    added: list[dict[str, Any]]
    notes: dict[str, Any]


@dataclass(frozen=True)
class UnusableAnswer:
    """An answer the loop may ask again.

    Values: ``reason`` is why it could not be used; ``design`` is
    the design it carried, if any; ``files`` shows, when its files parsed and
    something refused them, those files in short, for the retry to start
    from; ``dropped`` names why the parser dropped each file, for the retry
    alone (the job's failure keeps the reason).
    Purpose: ``answer_once`` makes it; the loop writes the next retry
    section from it.
    """

    reason: str
    design: str | None = None
    files: str | None = None
    dropped: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeclinedAnswer:
    """A design that says no file of the parts this harness takes can deliver the request.

    Values: ``notes`` hold the design, ``declined`` and the review that
    names what is out of reach.
    Purpose: ``declined_answer`` makes it; the job records the notes
    with the empty patch.
    """

    notes: dict[str, Any]


@dataclass(frozen=True)
class FailedCall:
    """A call that ended the loop: a failed request, or a reply with nothing to apply.

    Values: ``notes`` say why, under ``failure``, with the design when the
    reply held one.
    Purpose: ``answer_once`` makes it; the loop stops and the job
    records the notes with the empty patch.
    """

    notes: dict[str, Any]


@dataclass
class RequestAnswers:
    """What the answers to one request have left so far, and the retry section each one asks for next.

    ``kept`` is the delivering answer with the fewest uncovered points and
    ``kept_attempt`` the answer it was; ``undelivered`` the notes of the last
    answer whose review found it only put a substitute in the behavior's
    place; ``declined`` the notes of the last design that said no file can
    deliver the request; ``unusable`` the last answer that could not be used
    and ``failed`` the call that ended the loop. ``dropped_attempts`` says
    why each unusable answer was dropped, and ``reviewed`` holds the last
    review's findings, which stay in every later retry.
    Purpose: the request loop updates one per request and makes the
    answer from it when the loop ends."""

    kept: WrittenAnswer | None = None
    kept_attempt: int = 0
    undelivered: dict[str, Any] | None = None
    declined: dict[str, Any] | None = None
    unusable: UnusableAnswer | None = None
    failed: FailedCall | None = None
    dropped_attempts: list[str] = field(default_factory=list)
    reviewed: str = ""

    def take_unusable(self, answer: UnusableAnswer, attempt: int, calls: ModelCalls) -> str:
        """A slip in the answer's form: the retry that names it, asked while attempts remain, and a line on
        ``calls``'s activity."""
        self.unusable = answer
        why = answer.reason if not answer.dropped else f"{answer.reason}: {'; '.join(answer.dropped)}"
        self.dropped_attempts.append(f"answer {attempt}: {why}")
        if attempt < REQUEST_ATTEMPTS:
            # The request page shows it while the job runs, not only once the job settles.
            calls.note("check", f"answer {attempt} written again: {why}", failed=True)
        retry = f"{self.reviewed}{RETRY_UNUSABLE_SECTION.format(reason=why)}\n\n"
        if answer.files is not None:
            earlier = RETRY_EARLIER_ANSWER.format(design=answer.design or "(none written)", files=answer.files)
            retry += f"{earlier}\n\n"
        return retry

    def take_declined(self, answer: DeclinedAnswer, attempt: int) -> str:
        """A design with no file: asked again when its review found points a file could deliver and nothing is
        kept yet (the design gave up early); otherwise the loop ends."""
        self.declined = answer.notes
        review = answer.notes.get("review")
        if review is None or not review["uncovered"] or attempt >= REQUEST_ATTEMPTS or self.kept is not None:
            return ""
        findings = "\n".join(f"- {point}" for point in review["uncovered"])
        design = answer.notes.get("design", "(none written)")
        self.reviewed = f"{RETRY_REVIEWED_SECTION.format(design=design, findings=findings, delivered='')}\n\n"
        return self.reviewed

    def take_written(self, answer: WrittenAnswer, attempt: int) -> str:
        """An answer with files: kept when it delivers with fewer uncovered points than the one kept, and the retry
        its review asks for; empty once the review finds nothing another answer could close."""
        review = answer.notes.get("review")
        if review is not None and review.get("delivers") is False:
            reason = review["uncovered"][0] if review["uncovered"] else "the files only imitate the behavior"
            self.undelivered = {
                **answer.notes,
                "failure": f"the change does not deliver the request: {reason}",
                "attempts": attempt,
            }
        elif self.kept is None or covers_more(answer.notes, self.kept.notes):
            self.kept = answer
            self.kept_attempt = attempt
        if review is None or (review["result"] == "complete" and review.get("delivers") is not False):
            return ""
        if review.get("limits") and not review["uncovered"] and review.get("delivers") is not False:
            # What remains is what the harness notes say no answer here can deliver: another answer changes nothing.
            return ""
        findings = [*review["uncovered"], *answer.notes.get("dropped", ())]
        section = RETRY_REVIEWED_SECTION.format(
            design=answer.notes.get("design", "(none written)"),
            findings="\n".join(f"- {point}" for point in findings) or "- (the review named no point)",
            delivered="" if review.get("delivers") is not False else f" {RETRY_UNDELIVERED}",
        )
        self.reviewed = f"{section}\n\n"
        return self.reviewed

    def unanswered(self, attempt: int) -> dict[str, Any]:
        """The job's notes when no answer was kept, with the reasons earlier answers were dropped. After a failed
        call an earlier substitute says more about the request than the failure does; otherwise a design that
        declined, then a substitute, then the last unusable answer's reason with its design."""
        if self.failed is not None:
            notes = dict(self.undelivered or self.failed.notes)
        elif self.declined is not None:
            notes = dict(self.declined)
        elif self.undelivered is not None:
            notes = dict(self.undelivered)
        else:
            failure = "no answer was written" if self.unusable is None else self.unusable.reason
            design = None if self.unusable is None else self.unusable.design
            notes = {**({} if design is None else {"design": kept_design(design)}), "failure": failure}
        if attempt > 1 and "attempts" not in notes:
            notes["attempts"] = attempt
        if self.dropped_attempts:
            notes["dropped_attempts"] = list(self.dropped_attempts)
        return notes


def answer_request(
    tree: HarnessTree,
    request: TrainingRequest,
    traces: Sequence[Trace],
    services: Services,
    adapter: str = EXTENSION_ADAPTER,
) -> Answer:
    """The served model's answer to one request: the files of the kept answer, with the notes the job records.

    A review that finds the answer short (partial, or not delivering the
    behavior at all) sends the request back with what it found, up to
    ``REQUEST_ATTEMPTS`` answers in all; a complete review ends the loop at
    once. The answer kept is the delivering one with the fewest uncovered
    points, and ``attempts`` in the notes counts the answers written when
    there was more than one. When no answer delivers the behavior, the
    answer has the empty patch and its notes say why under ``failure``.
    ``services`` are the job's: its models answer, its check validates each
    answer's files, and its activity names each answer written again.
    """
    prompt_text = request_prompt(tree, request, traces, services.models, adapter)
    answers = RequestAnswers()
    retry = ""
    attempt = 0
    while attempt < REQUEST_ATTEMPTS:
        attempt += 1
        asked = prompt_text if not retry else prompt_text.rstrip("\n") + "\n\n" + retry
        answer = answer_once(asked, tree, request, services, adapter)
        if isinstance(answer, UnusableAnswer):
            retry = answers.take_unusable(answer, attempt, services.calls)
        elif isinstance(answer, DeclinedAnswer):
            retry = answers.take_declined(answer, attempt)
        elif isinstance(answer, FailedCall):
            # A failed call or an empty reply ends the loop.
            answers.failed = answer
            retry = ""
        else:
            retry = answers.take_written(answer, attempt)
        if not retry:
            break
    written = answers.kept
    if written is None:
        return Answer(TreePatch({}), notes=answers.unanswered(attempt))
    notes = written.notes
    if attempt > 1:
        notes["attempts"] = attempt
        if answers.kept_attempt != attempt:
            # An earlier answer covered more than the later ones: the notes say which one the job kept.
            notes["kept_attempt"] = answers.kept_attempt
    if answers.dropped_attempts:
        notes["dropped_attempts"] = answers.dropped_attempts
    return Answer(written.patch, requires=tuple(written.added), notes=notes)


def answer_once(
    asked: str, tree: HarnessTree, request: TrainingRequest, services: Services, adapter: str
) -> WrittenAnswer | UnusableAnswer | DeclinedAnswer | FailedCall:
    """One answer and its review: the patch, the requires items the reply added and the notes; an
    ``UnusableAnswer`` the loop asks again (JSON that does not parse, every file dropped, files that change
    nothing, files ``services.check`` refuses); a ``DeclinedAnswer`` design that says no file can deliver the
    request; or a ``FailedCall`` whose notes say why there is nothing to apply (a failed call, a provider
    refusal)."""
    models = services.models
    # An extension is longer than a skill, and a thinking model reasons for tens of thousands of tokens before
    # it writes one, answering with no text when the budget ends inside that reasoning; the request path pays
    # for the room and the minutes, the failure path and the review keep their shorter budgets.
    reply, failure = ask(models, asked, max_tokens=max_tokens(65536), timeout_s=timeout_s(600.0))
    if reply is None:
        return FailedCall({"failure": failure})
    slipped = slipped_json(reply)
    layout = get_adapter(adapter).layout
    parsed = (
        None if slipped else parse_answer(reply, tree, layout, request_parts(adapter), request_config_keys(adapter))
    )
    design = design_text(reply)
    if parsed is None or not parsed.patch.changes:
        refusal = provider_refusal(models)
        if refusal is not None:
            return nothing_to_apply(reply, f"the provider refused the reply ({refusal})")
        if slipped is not None:
            return UnusableAnswer(slipped, design)
        if parsed is not None and parsed.dropped:
            # Files the parser dropped, one and all: an answer to write again, never a design that declined.
            return UnusableAnswer("the reply holds no usable file", design, dropped=parsed.dropped)
        if parsed is None and reply.strip():
            return UnusableAnswer("the reply holds no JSON object with files", design)
        if design is not None and adapter != EXTENSION_ADAPTER and harness_facts(adapter) is not None:
            return declined_answer(models, request, design, adapter)
        return nothing_to_apply(reply, "the reply holds no usable file")
    patch = parsed.patch
    written = files_in_short(patch, layout)
    candidate = tree.apply(patch)
    if candidate == tree:
        # The job skips a tree it left unchanged, so such an answer is written again instead.
        return UnusableAnswer("the files change nothing in the tree", design, written)
    validation = services.check(candidate)
    if not validation.passed:
        # The validation the job meets next, run here so a refused file is written again instead of losing the job.
        return UnusableAnswer(f"the harness refused the files: {validation.message()}", design, written)
    unrestricted = unrestricted_agents(tree, patch)
    if unrestricted:
        return UnusableAnswer(
            "; ".join(UNRESTRICTED_AGENT.format(name=name) for name in unrestricted), design, written
        )
    widened = widened_permissions(patch) if adapter == "claude" else []
    if widened:
        return UnusableAnswer("; ".join(widened), design, written)
    added, refused = parse_answer_requires(reply)
    own = [dict(item) for item in request.requires]
    notes: dict[str, Any] = {}
    if design is not None:
        notes["design"] = kept_design(design)
    if parsed.dropped:
        notes["dropped"] = list(parsed.dropped)
    # The review reads the whole design; the job records it cut to the record's size.
    review, review_failure = review_answer(models, request.text, design, patch, [*own, *added], adapter=adapter)
    if review is not None:
        notes["review"] = review
    else:
        notes["review_failure"] = review_failure or "the review did not run"
    if refused:
        notes["refused_requires"] = refused
    undeclared = undeclared_env(patch, [*own, *added], layout)
    if undeclared:
        notes["undeclared_env"] = undeclared
    return WrittenAnswer(patch, added, notes)


def declined_answer(models: ModelBindings, request: TrainingRequest, design: str, adapter: str) -> DeclinedAnswer:
    """A design that writes no file, on a harness whose notes name what no answer there can deliver: an answer with
    no change, reviewed like one, so those limits reach the pages and a point a file could still deliver sends the
    request back. On pi such a reply stays an answer with nothing to apply."""
    notes: dict[str, Any] = {"design": kept_design(design), "declined": DECLINED}
    own = [dict(item) for item in request.requires]
    review, review_failure = review_answer(models, request.text, design, TreePatch({}), own, adapter=adapter)
    if review is not None:
        notes["review"] = review
    else:
        notes["review_failure"] = review_failure or "the review did not run"
    return DeclinedAnswer(notes)


def nothing_to_apply(reply: str, reason: str) -> FailedCall:
    """A request job's notes when the reply gave no file: the reason, and the design when the model wrote one."""
    notes: dict[str, Any] = {}
    design = design_text(reply)
    if design is not None:
        notes["design"] = kept_design(design)
    notes["failure"] = reason if reply.strip() else "the reply is empty"
    return FailedCall(notes)


def request_prompt(
    tree: HarnessTree,
    request: TrainingRequest,
    traces: Sequence[Trace],
    models: ModelBindings,
    adapter: str = EXTENSION_ADAPTER,
) -> str:
    """The request prompt: the request fenced as data, the failures beside it when the job has any traces, every
    file of the tree, the steps the plan call found need a tool, and the extension API reference on pi."""
    request_text = untrusted_text(request.text, "user request")
    view = files_view(tree, get_adapter(adapter).layout)
    extensions = "extension" in request_parts(adapter)
    facts = harness_facts(adapter)
    # The plan call first: the steps the harness cannot perform get a tool written beside their rule on pi, and
    # off pi the harness's own tools, which the plan call is told about, before the step is called undone.
    steps_found = tool_steps(models, request_text, view, None if facts is None else facts.tools)
    steps = "\n".join(f"- {step}" for step in steps_found)
    words = ENV_WORDS["extension" if extensions else "files"]
    if not steps_found:
        plan = ""
    elif extensions:
        plan = f"{PLAN_TOOLS_SECTION.format(steps=steps)}\n\n"
    else:
        plan = f"{PLAN_NO_TOOL_SECTION.format(steps=steps)}\n\n"
    return REQUEST_PROMPT.format(
        request=request_text,
        env_value=words["env_value"],
        env_reader=words["env_reader"],
        means=words["means"],
        asker=words["asker"],
        # A harness that runs away from the person's machine says where; the client's report is not that place.
        machine="" if facts is not None and facts.machine else client_text(request),
        paths=file_lines(adapter),
        extensions=EXTENSIONS_SECTION if extensions else harness_section(adapter),
        platforms=(
            facts.machine
            if facts is not None and facts.machine
            else PLATFORMS_SENTENCE.format(platform="branch on process.platform, " if extensions else "")
        ),
        failures=failures_section(traces),
        files=view,
        plan=plan,
        api=f"{API_SECTION.format(text=PI_EXTENSION_API.read_text(encoding='utf-8'))}\n\n" if extensions else "",
    )


def review_answer(
    models: ModelBindings,
    request_text: str,
    design: str | None,
    patch: TreePatch,
    requires: Sequence[Mapping[str, Any]],
    *,
    adapter: str = EXTENSION_ADAPTER,
) -> tuple[dict[str, Any] | None, str | None]:
    """The served model's reading of its files against the request, ``{result, covered, uncovered}``, and no
    reason; or ``None`` and the reason the job has no review, which the job records so the page says the one
    check of whether the files deliver the request did not run. New commands are judged by ``adapter``'s own
    command surface."""
    # A check of the candidate, which is near the publication policy's concern, and it stays in the method: its
    # points go into the prompt of the next answer, and it selects one answer among the job's own. A publication
    # policy gets the scores of evaluation runs alone: no model, no request text and no second answer.
    written: dict[str, Any] = {"files": patch.to_json()}
    if requires:
        written["requires"] = [dict(item) for item in requires]
    notes_harness = adapter != EXTENSION_ADAPTER and harness_facts(adapter) is not None
    words = ENV_WORDS["extension" if "extension" in request_parts(adapter) else "files"]
    review_prompt = REVIEW_PROMPT.format(
        request=untrusted_text(request_text, "user request"),
        design="(none written)" if design is None else design,
        files=json.dumps(written, indent=2, ensure_ascii=False),
        env_check=words["env_check"],
        commands=review_commands(adapter),
        # The harness notes send a point no answer can deliver to limits: the object has the key for it.
        limits_key=', "limits": ["<one point per item>"]' if notes_harness else "",
    )
    # A reasoning model spends the budget on its reasoning first; a reply the reasoning ate is asked once more
    # with room for both.
    reply, reason = ask(models, review_prompt, max_tokens=max_tokens(16384), timeout_s=timeout_s(120.0))
    if reply is None and reason is not None and "non-text content" in reason:
        reply, reason = ask(models, review_prompt, max_tokens=max_tokens(16384) * 2, timeout_s=timeout_s(240.0))
    if reply is None:
        return None, reason
    review = parse_review(reply)
    if review is None and not json_object_in(reply, "result") and '"result"' in reply:
        # The model wrote the object but a stray quote broke its JSON: asked once more before the job records that
        # no review ran.
        reply, reason = ask(
            models, f"{review_prompt}\n\n{REVIEW_AGAIN}", max_tokens=max_tokens(16384), timeout_s=timeout_s(120.0)
        )
        if reply is None:
            return None, reason
        review = parse_review(reply)
    if review is None:
        return None, "the review reply carried no result object"
    return review, None


def tool_steps(models: ModelBindings, request_text: str, files_text: str, tools: str | None = None) -> list[str]:
    """The steps of a request the harness cannot perform, as the served model lists them in a first, short call;
    ``tools`` names the harness's own tools where Reefine knows them (off pi).

    A call that fails or answers without the JSON shape yields no steps: the request is then answered without
    the plan section."""
    plan_prompt = PLAN_PROMPT.format(
        request=request_text, files=files_text, tools="" if tools is None else f"Its own tools: {tools}.\n\n"
    )
    reply, _ = ask(models, plan_prompt, max_tokens=max_tokens(4096), timeout_s=timeout_s(60.0))
    if reply is None:
        return []
    # A model can also answer with one step alone, or with an object that holds the list.
    found = [value for _, value in json_values(reply)]
    listed = [
        items
        for value in found
        for items in ([value], *(value.values() if isinstance(value, dict) else [value]))
        if isinstance(items, list)
    ]
    plans = [items for items in listed if any(isinstance(item, dict) and "needs_tool" in item for item in items)]
    steps: list[str] = []
    for item in plans[-1] if plans else ():
        if not isinstance(item, dict) or item.get("needs_tool") is not True:
            continue
        step = item.get("step")
        if isinstance(step, str) and step.strip():
            steps.append(step.strip()[:200])
    return steps


def timeout_s(default: float) -> float:
    """The budget of one model call: ``REEF_REEFINE_CALL_TIMEOUT_S`` when set, else the caller's default."""
    raw = os.environ.get("REEF_REEFINE_CALL_TIMEOUT_S", "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        logging.getLogger(__name__).warning("REEF_REEFINE_CALL_TIMEOUT_S=%r is not a number; using %s", raw, default)
        return default


def max_tokens(default: int) -> int:
    """The reply budget of one model call: ``REEF_REEFINE_CALL_MAX_TOKENS`` when set, else the caller's default.

    A thinking model spends the budget on its reasoning first, and a reply cut there has no text: the defaults are
    sized for that, and a local model may still need more."""
    raw = os.environ.get("REEF_REEFINE_CALL_MAX_TOKENS", "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        logging.getLogger(__name__).warning("REEF_REEFINE_CALL_MAX_TOKENS=%r is not a number; using %s", raw, default)
        return default


def ask(
    models: ModelBindings, text: str, *, max_tokens: int, timeout_s: float = 60.0
) -> tuple[str | None, str | None]:
    """One served model call: the reply and no reason, or ``None`` and a one-line reason when the endpoint failed.

    The reason names how long the call took and the reply budget, then the exception's text; it goes to the log,
    and a request job records it so the person sees why nothing changed."""
    started = time.monotonic()
    try:
        reply = models.served.chat([{"role": "user", "content": text}], timeout_s=timeout_s, max_tokens=max_tokens)
    except Exception as exc:
        elapsed = time.monotonic() - started
        reason = f"model call failed after {elapsed:.1f} s (max_tokens={max_tokens}): {exc}"
        if "non-text content" in str(exc):
            reason += NO_TEXT_HINT
        logging.getLogger(__name__).warning("reefine: served %s", reason)
        return None, reason
    return reply, None


def provider_refusal(models: ModelBindings) -> str | None:
    """Why the provider cut the last reply short, when its response says a filter or a refusal stopped it: an
    OpenAI ``finish_reason``, a Responses ``incomplete_details.reason`` or an Anthropic ``stop_reason``."""
    response = models.served.last_response()
    if not isinstance(response, Mapping):
        return None
    details = response.get("incomplete_details")
    reasons = [
        *(choice.get("finish_reason") for choice in response.get("choices") or () if isinstance(choice, Mapping)),
        details.get("reason") if isinstance(details, Mapping) else None,
        response.get("stop_reason"),
    ]
    return next((str(reason) for reason in reasons if reason in ("content_filter", "refusal")), None)


def learn_from_failures(
    tree: HarnessTree, traces: Sequence[Trace], models: ModelBindings, layout: TreeLayout
) -> TreePatch | None:
    """One improved or new skill from the job's failing traces; ``None`` when the call fails or the reply holds
    no skill, and the reason goes to the log alone."""
    skills = {
        path: text
        for path, text in tree.files.items()
        if (location := layout.locate(path)) and location.part.name == "skill"
    }
    # The requests and their feedback are client text: fenced as data so nothing inside them can speak as this prompt.
    failures_prompt = FAILURES_PROMPT.format(
        failures=untrusted_text(failures_text(traces)), skills=json.dumps(skills, indent=2, ensure_ascii=False)
    )
    reply, _ = ask(models, failures_prompt, max_tokens=max_tokens(8192), timeout_s=timeout_s(60.0))
    if reply is None:
        return None
    parsed = parse_answer(reply, tree, layout, ("skill",), ())
    if parsed is None:
        return None
    first = next(((path, text) for path, text in parsed.patch.changes.items() if text is not None), None)
    if first is None:
        return None
    return TreePatch(dict([first]))


__all__ = [
    "Answer",
    "answer_request",
    "learn_from_failures",
    "review_answer",
]
