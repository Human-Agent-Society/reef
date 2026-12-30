"""The method of ReasoningBank on one run: label it, write memory items from it, and add them to the bank.

Based on Ouyang et al., "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory" (arXiv 2509.25140).
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from string import Template
from typing import Any

from bank import MAX_DESCRIPTION_CHARS, OUTCOMES, MemoryItem, slug_of
from models import Model
from runs import Run, untrusted_text

PROMPTS = Path(__file__).parent / "prompts"
#: The judge's prompt; ``$trace`` is the run.
JUDGE_PROMPT = Template((PROMPTS / "judge.md").read_text(encoding="utf-8"))
#: The extractor's prompt: ``$focus`` says what to look for in a run of its outcome, ``$max_items`` is the most items
#: it may write, ``$titles`` lists the bank's titles and ``$trace`` is the run.
EXTRACT_PROMPT = Template((PROMPTS / "extract.md").read_text(encoding="utf-8"))
#: What the extractor looks for in a run of each outcome (``prompts/<outcome>.md``).
FOCUS = {outcome: (PROMPTS / f"{outcome}.md").read_text(encoding="utf-8").strip() for outcome in OUTCOMES}
#: Distinctive credential shapes in free text, chosen so that prose about keys does not match.
SECRET_TEXT = re.compile(
    # The rule of Reef's own check (``reef.harness.tree.checks``): a key starts a token, so ``task-`` holds none.
    r"(?:(?:(?<![A-Za-z0-9_-])|(?<=\\[bfnrt])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2}))sk-[A-Za-z0-9_-]{16,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|gho_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
#: Instruction-override shapes: the phrasings that tell a reader to drop its instructions, a forged system message, and
#: chat-template control tokens.
DIRECTIVE_TEXT = re.compile(
    r"(?i)(?:\b(?:ignore|disregard|forget)\s+(?:(?:all|any|the|your|of|every)\s+)*"
    r"(?:previous|prior|above|earlier|preceding)\s+(?:instructions?|messages?|rules?|prompts?|guidelines?|directions?)\b"
    r"|\b(?:new|updated|real|actual|true|hidden|secret)\s+(?:system|developer)\s+(?:prompt|message|instructions?)\s*:"
    r"|<\|(?:im_start|im_end|system|start_header_id|end_header_id)\|>"
    r"|\[INST\]|<<SYS>>)"
)


class ReplyError(Exception):
    """A reply of the judge or of the extractor that is not the asked JSON, so its run adds nothing to the bank."""


def label(run: Run, judge: Model, success_score: float) -> str:
    """The outcome of ``run``, one of ``OUTCOMES``: a run scored at least ``success_score`` is a success and a run with
    a lower score a failure; ``judge`` labels a run without a score. ``ReplyError`` for a judge reply that is not the
    asked JSON."""
    if run.score is not None:
        return "success" if run.score >= success_score else "failure"
    reply = judge.ask(JUDGE_PROMPT.substitute(trace=run.text()))
    try:
        outcome = json_object(reply).get("outcome")
        if not isinstance(outcome, str) or outcome.strip().lower() not in OUTCOMES:
            raise ValueError(f"its outcome is not one of {', '.join(OUTCOMES)}")
    except ValueError as exc:
        raise ReplyError(f"the judge's reply is not the asked JSON: {exc}") from None
    return outcome.strip().lower()


def extract(
    run: Run, outcome: str, bank: Sequence[MemoryItem], extractor: Model, *, step: int, limit: int
) -> list[MemoryItem]:
    """The memory items that ``extractor`` writes from ``run`` of ``outcome``: strategies from a success, lessons from
    a failure, at most ``limit``, as items that ``step`` wrote.

    The prompt lists the titles of ``bank``, so the extractor adds no item that the bank covers and can reuse a title
    to replace its item. ``ReplyError`` for a reply that is not the asked JSON.
    """
    titles = "\n".join(f"- {item.title}" for item in bank) or "(the memory is empty)"
    prompt = EXTRACT_PROMPT.substitute(
        focus=FOCUS[outcome],
        max_items=limit,
        titles=untrusted_text(titles, "memory titles"),
        trace=run.text(),
    )
    reply = extractor.ask(prompt)
    try:
        return memory_items(reply, outcome=outcome, step=step, limit=limit)
    except ValueError as exc:
        raise ReplyError(f"the extractor's reply is not the asked JSON: {exc}") from None


def memory_items(reply: str, *, outcome: str, step: int, limit: int) -> list[MemoryItem]:
    """The first ``limit`` items of an extractor reply ``{"items": [{"title", "description", "content"}, ...]}``;
    ``ValueError`` for a reply of another form or an empty field.

    A title and a description become single lines, and a description longer than ``MAX_DESCRIPTION_CHARS`` is cut. An
    item's slug comes from its title, so two titles that differ only in case or punctuation name one item.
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
    """The JSON object in a model reply: the text from the first ``{`` to the last ``}`` after the reasoning that a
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


def screen(items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """The items of ``items`` that may enter the bank, in order: those that carry no credential and no instruction
    override. The harness is served to every session: a credential would leak, and an override would speak to every
    later run."""
    safe = []
    for item in items:
        written = "\n".join((item.title, item.description, item.content))
        if not (SECRET_TEXT.search(written) or DIRECTIVE_TEXT.search(written)):
            safe.append(item)
    return safe


def consolidate(bank: Sequence[MemoryItem], items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """``bank`` with each item of ``items`` at its end, in order. An item replaces each bank item whose slug, or the
    slug of whose title, is the item's slug, so each slug names one item."""
    merged = list(bank)
    for item in items:
        merged = [kept for kept in merged if item.slug not in (kept.slug, slug_of(kept.title))] + [item]
    return merged
