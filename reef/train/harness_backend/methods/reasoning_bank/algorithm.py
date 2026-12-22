"""The training service of ReasoningBank: one job turns its runs into memory items and writes the bank as skills.

Based on Ouyang et al., "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory" (arXiv 2509.25140).
``ReasoningBank.run`` is the method, step by step:

1. Choose the runs among the job's traces.
2. Label each run a success or a failure: by its score against ``success_score``, else by a judge model.
3. Extract: an extractor model writes memory items from the run, strategies from a success and lessons from a
   failure.
4. Screen: an item that carries a credential or an instruction override stays out of the bank.
5. Consolidate: an item replaces the bank's item of the same slug, and the bank keeps at most ``max_items``.
6. Write the skills: each item of the bank becomes the Agent Skill ``skills/rb-<slug>/SKILL.md`` of the tree.

No step retrieves an item. The harness lists each skill's name and description, and the agent opens the skills
that fit its task. ``memory`` holds the bank and the item format. The README lists where the method differs from
the paper.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Self

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.core.prompts import untrusted_text
from reef.core.trajectory.atif import atif_messages
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.checks import directive_shaped, secret_shaped
from reef.protocol.base import ReefError
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob
from reef.train.harness_backend.methods.reasoning_bank.memory import (
    MAX_DESCRIPTION_CHARS,
    MEMORY_FILE,
    OUTCOMES,
    MemoryItem,
    read_bank,
    skills_tree,
    slug_of,
    write_bank,
)
from reef.train.harness_backend.workspace import Trace

PROMPTS = Path(__file__).parent / "prompts"
#: The judge's prompt; ``$trace`` is the run.
JUDGE_PROMPT = Template((PROMPTS / "judge.md").read_text(encoding="utf-8"))
#: The extractor's prompt: ``$focus`` says what to look for in a run of its outcome, ``$max_items`` is the most
#: items it may write, ``$titles`` lists the bank's titles and ``$trace`` is the run.
EXTRACT_PROMPT = Template((PROMPTS / "extract.md").read_text(encoding="utf-8"))
#: What the extractor looks for in a run of each outcome (``prompts/<outcome>.md``).
FOCUS = {outcome: (PROMPTS / f"{outcome}.md").read_text(encoding="utf-8").strip() for outcome in OUTCOMES}
#: The most characters of one run that a prompt holds; a longer run loses the middle of its transcript.
MAX_TRACE_CHARS = 30_000
#: Why a screened item stays out of the bank, in the job's notes.
SCREEN_REFUSAL = "an item carries a credential or an instruction override"


@dataclass(frozen=True)
class ReasoningBankSettings(PluginSettings):
    """The config of ``ReasoningBank``.

    Values: ``judge_model`` and ``extract_model`` are non-empty names of model bindings: ``served`` or an
    ``harness.models`` entry. ``success_score`` is a finite number. ``max_items_per_trace`` ≥ 1.
    ``max_items`` ≥ 0 and ``max_traces_per_step`` ≥ 0, where 0 sets no limit.
    Purpose: ``ReasoningBank.from_config`` parses it from ``evolution.method.config``; each job reads it.
    """

    judge_model: str = config_option("served", help="The model that labels a run without a score.")
    extract_model: str = config_option("served", help="The model that writes the memory items of a run.")
    success_score: float = config_option(
        1.0, help="A run scored at least this is a success, and a run with a lower score is a failure."
    )
    max_items_per_trace: int = config_option(3, help="The most memory items that one run adds.")
    max_items: int = config_option(50, help="The most items the bank keeps; the oldest go first. 0 sets no limit.")
    max_traces_per_step: int = config_option(
        0, help="The most runs that one job learns from, in trace order. 0 sets no limit."
    )

    def __post_init__(self) -> None:
        if not self.judge_model.strip() or not self.extract_model.strip():
            raise ValueError("judge_model and extract_model must name a model: served or an harness.models entry")
        if not math.isfinite(self.success_score):
            raise ValueError("success_score must be a finite number")
        if self.max_items_per_trace < 1:
            raise ValueError("max_items_per_trace must be at least 1")
        if self.max_items < 0 or self.max_traces_per_step < 0:
            raise ValueError("max_items and max_traces_per_step must be at least 0 (0 sets no limit)")


class ReplyError(ReefError):
    """A reply of the judge or of the extractor that is not the asked JSON, so its run adds nothing to the bank.

    Values: the exception's text names the model and the fault of its reply.
    Purpose: ``ReasoningBank.label`` and ``ReasoningBank.extract`` raise it; ``ReasoningBank.run`` writes the
    text in the job's notes as the reason that it skips the run.
    """


class ReasoningBank(HarnessAlgorithm):
    """ReasoningBank as a harness evolution method: each job adds the memory items of its runs to the bank.

    Values: ``settings`` is the method's config.
    Purpose: a recipe names it as ``evolution.method: reasoning_bank``, and the backend calls ``run`` once per job.
    """

    def __init__(self, settings: ReasoningBankSettings) -> None:
        self.settings = settings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(ReasoningBankSettings.parse(config, plugin_class=cls))

    def run(self, job: HarnessJob) -> None:
        """Label each run among the traces, add its memory items to the bank, and write the bank as the tree's
        ``rb-*`` skills.

        An item whose slug the bank holds replaces that item; past ``max_items`` items, the oldest leave the bank.
        The tree's ``skills/rb-*`` skills become exactly the bank's items, and its other files stay. A reply that is
        not the asked JSON skips its run, and an item that carries a credential or an instruction override stays
        out of the bank; the notes say why. The bank and the tree change together: when the new tree fails
        ``services.check``, neither changes, so no later job starts from a bank that cannot render.
        """
        workspace, services = job.workspace, job.services
        settings = self.settings
        judge, extractor = services.models[settings.judge_model], services.models[settings.extract_model]
        bank_path = workspace.state / MEMORY_FILE
        bank = read_bank(bank_path)
        # A bank item written before the current slug rule keeps its old slug, so it is known by both slugs.
        known = {slug for item in bank for slug in (item.slug, slug_of(item.title))}
        traces = workspace.traces()
        # 1. Choose the runs among the job's traces, at most max_traces_per_step. For recorded traffic, FinishedRunSamples
        #    applied the same rule in the samples service.
        runs = self.runs_of(traces)
        outcomes = dict.fromkeys(OUTCOMES, 0)
        learned: list[str] = []
        skipped: list[dict[str, str]] = []
        for trace in runs:
            text = trace_text(trace)
            try:
                # 2. Label the run a success or a failure: by its score, else by the judge model. The label is the
                #    samples class's concern; label() says why it stays in the method.
                outcome = self.label(trace, text, judge)
                outcomes[outcome] += 1
                # 3. Extract: the extractor model writes the memory items of the run, at most max_items_per_trace.
                items = self.extract(text, outcome, bank, extractor, step=workspace.step)
            except ReplyError as error:
                skipped.append({"record": trace.record, "reason": str(error)})
                continue
            # 4. Screen: an item with a credential or an instruction override stays out of the bank.
            safe = screen(items)
            skipped.extend({"record": trace.record, "reason": SCREEN_REFUSAL} for _ in range(len(items) - len(safe)))
            # 5. Consolidate: an item replaces the bank's item of the same slug, so the next run's extractor reads
            #    the new titles.
            bank = consolidate(bank, safe)
            learned.extend(item.slug for item in safe)
        #    At the end of the job, the oldest items past max_items leave the bank.
        overflow = max(0, len(bank) - settings.max_items) if settings.max_items else 0
        dropped, bank = bank[:overflow], bank[overflow:]
        new = list(dict.fromkeys(learned))
        notes: dict[str, Any] = {
            "traces": len(traces),
            "runs": len(runs),
            "judged": sum(1 for trace in runs if trace.score is None),
            "outcomes": outcomes,
            "added": [slug for slug in new if slug not in known],
            "replaced": [slug for slug in new if slug in known],
            "dropped": [item.slug for item in dropped],
            "skipped": skipped,
            "items": len(bank),
        }
        # 6. Write the skills: the tree's skills/rb-* become exactly the bank's items. The bank file changes only
        #    with the tree.
        candidate = skills_tree(workspace.tree(), bank)
        validation = services.check(candidate)
        if not validation.passed:
            summary = f"the memory skills fail validation, so the bank stays as it was: {validation.message()}"
            workspace.write_output(summary, {**notes, "problems": list(validation.problems)})
            return
        workspace.write_tree(candidate)
        write_bank(bank_path, bank)
        summary = (
            f"learned from {len(runs)} run(s) ({outcomes['success']} success, {outcomes['failure']} failure); "
            f"{len(notes['added'])} item(s) added, {len(notes['replaced'])} replaced and {len(dropped)} dropped; "
            f"the bank holds {len(bank)}"
        )
        workspace.write_output(summary, notes)

    def runs_of(self, traces: Sequence[Trace]) -> list[Trace]:
        """The runs among ``traces``, in trace order, at most ``max_traces_per_step`` of them.

        A run is a trace with a task and a score or a final reply. A model call that ends on a tool call is the
        middle of a run, so it has no reply, and the call that ends with the reply carries the whole run.
        ``FinishedRunSamples`` applies the same rule to recorded traffic in the samples service, so a job of the
        example's recipe holds only runs. The method keeps the rule for the traces that pass no
        ``FinishedRunSamples``: the runs that the
        backend rolls out in an offline job, and the samples of another stage that a deployment names.
        """
        runs = [trace for trace in traces if trace.task is not None and (trace.score is not None or trace.reply)]
        if self.settings.max_traces_per_step:
            runs = runs[: self.settings.max_traces_per_step]
        return runs

    def label(self, trace: Trace, text: str, judge: ModelBinding) -> str:
        """The outcome of one run, one of ``OUTCOMES``: a run scored at least ``success_score`` is a success and
        a run with a lower score is a failure; ``judge`` labels a run without a score from ``text``.

        Raise ``ReplyError`` for a judge reply that is not the asked JSON.

        The label reads one run alone, so it is the concern of the samples service. It stays in the method for
        three reasons. A samples stage gets its own config and the ``PipelineContext``, which holds no model: it
        cannot call ``services.models[judge_model]``, which is the served model on Reef's evaluation route or an
        ``harness.models`` entry, under the job's call budget and in the job's call record. The runs that an
        offline job rolls out pass no samples stage. And the threshold is the method's setting ``success_score``.
        """
        if trace.score is not None:
            return "success" if trace.score >= self.settings.success_score else "failure"
        reply = judge.chat([{"role": "user", "content": JUDGE_PROMPT.substitute(trace=text)}])
        try:
            return judged_outcome(reply)
        except ValueError as exc:
            raise ReplyError(f"the judge's reply is not the asked JSON: {exc}") from None

    def extract(
        self, text: str, outcome: str, bank: Sequence[MemoryItem], extractor: ModelBinding, *, step: int
    ) -> list[MemoryItem]:
        """The memory items that ``extractor`` writes from the run ``text`` of ``outcome``: strategies from a
        success, lessons from a failure, at most ``max_items_per_trace``, as items that job ``step`` wrote.

        The prompt lists the titles of ``bank``, so the extractor adds no item that the bank covers and can reuse
        a title to replace its item. Raise ``ReplyError`` for a reply that is not the asked JSON.
        """
        titles = "\n".join(f"- {item.title}" for item in bank) or "(the memory is empty)"
        prompt = EXTRACT_PROMPT.substitute(
            focus=FOCUS[outcome],
            max_items=self.settings.max_items_per_trace,
            titles=untrusted_text(titles, "memory titles"),
            trace=text,
        )
        reply = extractor.chat([{"role": "user", "content": prompt}])
        try:
            return memory_items(reply, outcome=outcome, step=step, limit=self.settings.max_items_per_trace)
        except ValueError as exc:
            raise ReplyError(f"the extractor's reply is not the asked JSON: {exc}") from None


def screen(items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """The items of ``items`` that may enter the bank, in order: those whose title, description and content carry
    no credential and no instruction override (``secret_shaped``, ``directive_shaped``)."""
    # The tree is served to every session: a credential would leak, and an instruction override would speak to
    # every later run.
    safe = []
    for item in items:
        written = "\n".join((item.title, item.description, item.content))
        if not (secret_shaped(written) or directive_shaped(written)):
            safe.append(item)
    return safe


def consolidate(bank: Sequence[MemoryItem], items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """``bank`` with each item of ``items`` at its end, in order. An item replaces each bank item whose slug, or the
    slug of whose title, is the item's slug, so each slug names one item.

    The slug of a bank item's title differs from its stored slug only for an item that an older slug rule named. A
    reused title then still replaces that item.
    """
    merged = list(bank)
    for item in items:
        merged = [kept for kept in merged if item.slug not in (kept.slug, slug_of(kept.title))] + [item]
    return merged


def trace_text(trace: Trace) -> str:
    """What the judge and the extractor read of a run, fenced as data.

    It is one JSON object: the task, the transcript without the system prompt (a run's trace has none), the
    final reply, the feedback and the failure, each left out when empty. Past ``MAX_TRACE_CHARS`` characters, the
    text loses its middle.
    """
    trajectory = trace.trajectory()
    transcript = (
        [message for message in atif_messages(trajectory) if message["role"] != "system"]
        if trajectory is not None
        else []
    )
    view = {
        "task": trace.task,
        "transcript": transcript,
        "final_reply": trace.reply,
        "feedback": trace.feedback,
        "failure": trace.failure,
    }
    text = json.dumps({key: value for key, value in view.items() if value}, ensure_ascii=False)
    if len(text) > MAX_TRACE_CHARS:
        half = MAX_TRACE_CHARS // 2
        text = f"{text[:half]} [... {len(text) - 2 * half} characters cut ...] {text[-half:]}"
    return untrusted_text(text, "trace")


def judged_outcome(reply: str) -> str:
    """The outcome a judge reply ``{"reason": ..., "outcome": "success" | "failure"}`` names, in either case;
    ``ValueError`` for a reply of another form."""
    outcome = json_object(reply).get("outcome")
    if not isinstance(outcome, str) or outcome.strip().lower() not in OUTCOMES:
        raise ValueError(f"its outcome is not one of {', '.join(OUTCOMES)}")
    return outcome.strip().lower()


def memory_items(reply: str, *, outcome: str, step: int, limit: int) -> list[MemoryItem]:
    """The first ``limit`` items of an extractor reply ``{"items": [{"title", "description", "content"}, ...]}``,
    as items of ``outcome`` that ``step`` wrote; ``ValueError`` for a reply of another form or an empty field.

    A title and a description become single lines, and a description longer than ``MAX_DESCRIPTION_CHARS`` is
    cut. An item's slug comes from its title, so two titles that differ only in case or punctuation name one item.
    """
    rows = json_object(reply).get("items")
    if not isinstance(rows, list):
        raise ValueError("it has no items list")
    items = []
    for row in rows[:limit]:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) for key in ("title", "description", "content")
        ):
            raise ValueError("an item lacks a title, a description or a content text")
        title = " ".join(row["title"].split())
        description = " ".join(row["description"].split())[:MAX_DESCRIPTION_CHARS].rstrip()
        items.append(MemoryItem(slug_of(title), title, description, row["content"].strip(), outcome, step))
    return items


def json_object(reply: str) -> dict[str, Any]:
    """The JSON object in a model reply: the text from the first ``{`` to the last ``}`` after the reasoning a
    thinking model ends with ``</think>``, so that reasoning, a code fence or a sentence around the object does not
    matter; ``ValueError`` when the reply holds no JSON object."""
    answer = reply.rpartition("</think>")[2]
    start, end = answer.find("{"), answer.rfind("}")
    try:
        value = json.loads(answer[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError as exc:
        raise ValueError(f"it is not JSON ({exc.msg})") from None
    if not isinstance(value, dict):
        raise ValueError("it holds no JSON object")
    return value


__all__ = ["ReasoningBank", "ReasoningBankSettings"]
