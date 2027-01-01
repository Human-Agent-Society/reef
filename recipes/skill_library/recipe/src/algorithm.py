"""Skills, extractor replies and the learning rules of one batch of scored reports."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from string import Template
from typing import Any

PROMPTS = Path(__file__).parent / "prompts"
#: The extractor's prompt: ``$score`` and ``$success_score`` say how the run did, ``$library`` lists the library's
#: skills and ``$trace`` is the run.
INDUCE_PROMPT = Template((PROMPTS / "induce.md").read_text(encoding="utf-8"))
#: The tree directory of the method's skills; the method leaves every other file of the tree as it is.
SKILL_PREFIX = "sl-"
SKILL_ROOT = f"skills/{SKILL_PREFIX}"
#: The Agent Skills format allows a skill name of at most 64 characters and a description of at most 1024.
MAX_SLUG_CHARS = 64 - len(SKILL_PREFIX)
MAX_DESCRIPTION_CHARS = 1024
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
#: The text fields of a skill that the extractor writes.
SKILL_FIELDS = ("name", "description", "procedure", "check", "known_bad")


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


def require(condition: bool, message: str) -> None:
    """Raise ``ValueError(message)`` when ``condition`` is False; return ``None`` when it is True."""
    if not condition:
        raise ValueError(message)


def check_line(label: str, line: object) -> None:
    """Refuse a skill ``label`` that is not a non-empty line without leading, trailing or repeated whitespace."""
    require(
        isinstance(line, str) and bool(line) and line == " ".join(line.split()),
        f"a skill {label} must be one non-empty line",
    )


def check_text(label: str, text: object) -> None:
    """Refuse a skill ``label`` that is not a non-empty text without leading or trailing whitespace."""
    require(
        isinstance(text, str) and bool(text) and text == text.strip(),
        f"a skill {label} must be non-empty text without leading or trailing whitespace",
    )


def check_count(label: str, count: object, least: int) -> None:
    """Refuse a skill ``label`` that is not an integer (a bool is not one) of at least ``least``."""
    require(
        not isinstance(count, bool) and isinstance(count, int) and count >= least,
        f"a skill's {label} must be an integer of at least {least}",
    )


@dataclass(frozen=True)
class Skill:
    """One procedural skill of the library.

    Values: ``slug`` matches ``SLUG`` in at most ``MAX_SLUG_CHARS`` characters. ``name`` and ``description`` are
    non-empty single lines without leading, trailing or repeated whitespace; the description has at most
    ``MAX_DESCRIPTION_CHARS`` characters. ``procedure``, ``check`` and ``known_bad`` are non-empty texts without
    leading or trailing whitespace. Every text encodes as UTF-8. ``verified`` is True when a replay of a task showed
    that the skill's current text scores higher than the library without it. ``wins`` ≥ 0 and ``losses`` ≥ 0 count
    the replays that the skill won and lost. ``step`` ≥ 1 is the step that wrote its current text.
    Purpose: The round state holds the library, oldest first. Each step writes each skill into the tree as the
    skill at ``path``, with the text ``skill()``.
    """

    slug: str
    name: str
    description: str
    procedure: str
    check: str
    known_bad: str
    verified: bool
    wins: int
    losses: int
    step: int

    def __post_init__(self) -> None:
        require(
            isinstance(self.slug, str) and SLUG.fullmatch(self.slug) is not None and len(self.slug) <= MAX_SLUG_CHARS,
            f"a skill slug must match {SLUG.pattern} in at most {MAX_SLUG_CHARS} characters",
        )
        check_line("name", self.name)
        check_line("description", self.description)
        require(
            len(self.description) <= MAX_DESCRIPTION_CHARS,
            f"a skill description has at most {MAX_DESCRIPTION_CHARS} characters",
        )
        check_text("procedure", self.procedure)
        check_text("check", self.check)
        check_text("known_bad", self.known_bad)
        # A JSON escape can make a lone surrogate, which has no UTF-8 form: UnicodeEncodeError is a ValueError.
        "".join((self.name, self.description, self.procedure, self.check, self.known_bad)).encode("utf-8")
        require(isinstance(self.verified, bool), "a skill's verified flag must be a bool")
        check_count("wins", self.wins, 0)
        check_count("losses", self.losses, 0)
        check_count("step", self.step, 1)

    @property
    def path(self) -> str:
        """The tree path of the skill: ``skills/sl-<slug>/SKILL.md``."""
        return f"{SKILL_ROOT}{self.slug}/SKILL.md"

    def skill(self) -> str:
        """The skill's ``SKILL.md``: ``name`` and ``description`` frontmatter, then the procedure and the check."""
        # A JSON string is a quoted YAML scalar. Escape the remaining non-printable YAML characters too.
        description = json.dumps(self.description, ensure_ascii=False)
        description = re.sub(r"[\x7f-\x9f\ufffe\uffff]", lambda match: json.dumps(match[0])[1:-1], description)
        header = f"name: {SKILL_PREFIX}{self.slug}\ndescription: {description}\n"
        return (
            f"---\n{header}---\n\n# {self.name}\n\n{self.procedure}\n\n"
            f"## Check before you trust the result\n\n{self.check}\n\n"
            f"The check must fail on this known bad result: {self.known_bad}\n"
        )


@dataclass(frozen=True)
class Settings:
    """The config of recipe.yml. One learning step can span several rounds waiting for evaluations."""

    job_samples: int = 1
    extract_model: str = "active"
    model_timeout_s: float = 600
    success_score: float = 1.0
    benchmark: str = ""
    repeats: int = 0
    min_margin: float = 0.0
    keep_unverified: bool = True
    max_runs_per_step: int = 0
    max_ablations_per_step: int = 2
    max_losses: int = 2
    max_skills: int = 30

    def __post_init__(self) -> None:
        for key in (
            "job_samples",
            "repeats",
            "max_runs_per_step",
            "max_ablations_per_step",
            "max_losses",
            "max_skills",
        ):
            value = getattr(self, key)
            least = 1 if key in ("job_samples", "max_losses") else 0
            require(type(value) is int and value >= least, f"{key} must be an integer of at least {least}")
        require(self.job_samples <= 1000, "job_samples must be at most 1000")
        require(self.repeats <= 64, "repeats must be at most 64")
        require(isinstance(self.keep_unverified, bool), "keep_unverified must be a boolean")
        require(isinstance(self.benchmark, str), "benchmark must be a string")
        require(isinstance(self.extract_model, str) and bool(self.extract_model.strip()), "extract_model needs a name")
        for key in ("model_timeout_s", "min_margin", "success_score"):
            value = getattr(self, key)
            require(type(value) in (int, float) and math.isfinite(value), f"{key} must be a finite number")
        require(self.min_margin >= 0, "min_margin must be at least 0")
        require(0 < self.model_timeout_s <= 1500, "model_timeout_s must be above 0 and at most 1500")


@dataclass(frozen=True)
class ReplayOutcome:
    """The result of replaying one task on two trees, a challenger and a reference.

    Values: ``challenger`` and ``reference`` are the mean scores of the completed runs of each tree, ``None`` when no
    run of that tree completed or the replay was refused. ``decided`` is True exactly when both means exist.
    ``better`` is True exactly when ``decided`` and ``challenger`` beats ``reference`` by more than the replay's
    margin.
    Purpose: ``Replay.compare`` makes one; the step reads it to keep a candidate or to count a skill's win or loss.
    """

    challenger: float | None
    reference: float | None
    decided: bool
    better: bool

    def __post_init__(self) -> None:
        require(
            self.decided == (self.challenger is not None and self.reference is not None),
            "a replay is decided exactly when both trees have a mean score",
        )
        require(self.decided or not self.better, "an undecided replay cannot be better")

    @classmethod
    def of_means(cls, challenger: float | None, reference: float | None, margin: float) -> ReplayOutcome:
        """The outcome of two mean scores: undecided when either is ``None``, else better when ``challenger`` beats
        ``reference`` by more than ``margin``."""
        if challenger is None or reference is None:
            return cls(challenger, reference, decided=False, better=False)
        return cls(challenger, reference, decided=True, better=challenger > reference + margin)

    def notes(self) -> dict[str, float | bool | None]:
        """The outcome for the step's notes."""
        return {"challenger": self.challenger, "reference": self.reference, "better": self.better}


class Replay(ABC):
    """The two operations on skill sets that require the harness API."""

    @abstractmethod
    def validate(self, skills: Sequence[Skill]) -> str | None:
        """Return the reason the harness refused the proposed skills, or None if it accepted them."""

    @abstractmethod
    def compare(self, task: str, challenger: Sequence[Skill], reference: Sequence[Skill]) -> ReplayOutcome:
        """Replay the same task with both skill sets and compare their scores."""


def extraction(reply: str) -> dict[str, Any]:
    """Keep only the requested fields for a retry. Never checkpoint reasoning or a screened skill."""
    try:
        fields, implicated = induced(reply)
    except ValueError as exc:
        return {"result": f"skipped: the extractor's reply is not the asked JSON: {exc}"}
    # Store bounded slugs instead of arbitrary text from the model.
    result: dict[str, Any] = {"implicated": list(dict.fromkeys(slug_of(name) for name in implicated))}
    if fields is None:
        result["result"] = "no skill: the run teaches nothing new"
        return result
    text = "\n".join(fields.values())
    try:
        text.encode("utf-8")
    except UnicodeError as exc:
        result["result"] = f"refused: {exc}"
        return result
    if SECRET_TEXT.search(text) or DIRECTIVE_TEXT.search(text):
        result["result"] = "refused: the skill carries a credential or an instruction override"
    else:
        result["fields"] = fields
    return result


class LibraryStep:
    """Update a library in score order. Retire and cap only after the last report."""

    def __init__(
        self, settings: Settings, step: int, library: list[Skill], replay: Replay, ablations: int = 0
    ) -> None:
        self.settings, self.step, self.library = settings, step, library
        self.replay, self.ablations = replay, ablations

    def prior(self, slug: str) -> Skill | None:
        """The library's skill ``slug``; ``None`` when it has none."""
        return next((skill for skill in self.library if skill.slug == slug), None)

    def without(self, slug: str) -> list[Skill]:
        """The library without its skill ``slug``, in library order."""
        return [skill for skill in self.library if skill.slug != slug]

    def learn(self, score: float, task: str | None, answer: dict[str, Any]) -> dict[str, Any]:
        """A failed run can implicate existing skills even when its proposed skill is refused."""
        event: dict[str, Any] = {"score": score}
        failed = score < self.settings.success_score
        replay_task = task if failed else None
        if replay_task is not None:
            for blamed in answer.get("implicated", []):
                self.ablate_one(replay_task, blamed, event)
        if "result" in answer:
            event["result"] = answer["result"]
        elif failed and replay_task is None:
            event["result"] = "rejected: the task cannot be replayed and the run is not a success"
        elif not failed and not self.settings.keep_unverified:
            event["result"] = "not kept: only verified skills are kept, and a successful run is not replayed"
        else:
            self.offer(answer["fields"], replay_task, event)
        return event

    def ablate_one(self, task: str, blamed: str, event: dict[str, Any]) -> None:
        """Replay ``task`` without the skill ``blamed`` and count the replay as its loss, its win or neither.

        Nothing runs when the library has no skill ``blamed`` or the step has used its ablations.
        """
        if self.prior(blamed) is None or self.ablations >= self.settings.max_ablations_per_step:
            return
        self.ablations += 1
        outcome = self.replay.compare(task, self.without(blamed), self.library)
        event.setdefault("ablations", []).append({"skill": blamed, **outcome.notes()})
        self.credit(blamed, outcome)

    def credit(self, blamed: str, outcome: ReplayOutcome) -> None:
        """Count an ablation of ``blamed``: a loss when the library did better without it, a win when it did better
        with it, each by more than the replay's margin. An undecided replay or a tie counts for neither."""
        # A tie, most often a task that fails with and without the skill, shows nothing about the skill. Counted as a
        # win, it hid later losses, so a skill that tied often could not leave after the policy it states changed.
        helped = ReplayOutcome.of_means(outcome.reference, outcome.challenger, self.settings.min_margin).better
        if not (outcome.better or helped):
            return
        self.library = [
            replay_counted(skill, lost=outcome.better) if skill.slug == blamed else skill for skill in self.library
        ]

    def offer(self, fields: dict[str, str], task: str | None, event: dict[str, Any]) -> None:
        """Validate an eligible skill. A revision inherits the counts after this run's ablations."""
        slug = slug_of(fields["name"])
        prior = self.prior(slug)
        try:
            candidate = Skill(
                **fields,
                slug=slug,
                verified=False,
                wins=prior.wins if prior else 0,
                losses=prior.losses if prior else 0,
                step=self.step,
            )
        except ValueError as exc:
            event["result"] = f"refused: {exc}"
            return
        proposed = [*self.without(slug), candidate]
        refusal = self.replay.validate(proposed)
        if refusal is not None:
            event["result"] = refusal
            return
        event["skill"] = slug
        if task is not None:
            outcome = self.replay.compare(task, proposed, self.library)
            event["replay"] = outcome.notes()
            if not outcome.better:
                event["result"] = "rejected: the replay did not score higher with the skill"
                return
            candidate = replace(candidate, verified=True, wins=candidate.wins + 1)
        action = "revised" if prior else "added"
        event["result"] = f"{action}, verified" if candidate.verified else f"{action}, unverified"
        self.library = [*self.without(slug), candidate]

    def retire(self) -> list[str]:
        """Remove the skills whose losses pass their wins by ``max_losses``; return their slugs."""
        retired = [skill.slug for skill in self.library if skill.losses - skill.wins >= self.settings.max_losses]
        self.library = [skill for skill in self.library if skill.slug not in retired]
        return retired

    def drop(self) -> list[str]:
        """Remove the weakest skills past ``max_skills``; return their slugs."""
        limit = self.settings.max_skills or len(self.library)
        # The weakest leave first: unverified before verified, then by wins minus losses, then the oldest.
        ranked = sorted(self.library, key=lambda skill: (skill.verified, skill.wins - skill.losses, skill.step))
        dropped = [skill.slug for skill in ranked[: max(0, len(self.library) - limit)]]
        self.library = [skill for skill in self.library if skill.slug not in dropped]
        return dropped


def replay_counted(skill: Skill, lost: bool) -> Skill:
    """``skill`` with one more loss when ``lost``, else with one more win."""
    return replace(skill, losses=skill.losses + 1) if lost else replace(skill, wins=skill.wins + 1)


def induced(reply: str) -> tuple[dict[str, str] | None, list[str]]:
    """The skill fields and the implicated skill names of an extractor reply
    ``{"skill": {...} | null, "implicated": [...]}``; ``ValueError`` for a reply of another form.

    The fields are the ``SKILL_FIELDS`` texts, stripped; a list of non-empty strings becomes one Markdown bullet
    per string. A name and a description become single lines, and a description longer than
    ``MAX_DESCRIPTION_CHARS`` is cut. A skill that lacks a field, its check or its known bad
    case included, is a reply of another form. A missing ``implicated`` is an empty list.
    """
    value = json_object(reply)
    implicated = value.get("implicated", [])
    require(
        isinstance(implicated, list) and all(isinstance(name, str) for name in implicated),
        "implicated is not a list of skill names",
    )
    return skill_fields(value.get("skill")), implicated


def skill_fields(row: object) -> dict[str, str] | None:
    """The ``SKILL_FIELDS`` texts of the reply's skill object, as ``induced`` describes; ``None`` for a null skill."""
    if row is None:
        return None
    if not isinstance(row, dict):
        raise ValueError("the skill is not an object")
    fields = {key: field_text(row.get(key)) for key in SKILL_FIELDS}
    missing = [key for key in SKILL_FIELDS if not fields[key]]
    require(not missing, f"the skill lacks {', '.join(missing)}")
    fields["name"] = " ".join(fields["name"].split())
    fields["description"] = " ".join(fields["description"].split())[:MAX_DESCRIPTION_CHARS].rstrip()
    return fields


def field_text(written: object) -> str:
    """A field the extractor wrote, stripped: a text, or a list of bullets (``bullet_text``); empty for another
    value."""
    # A model may write the procedure as a list of bullets instead of one Markdown text.
    text = bullet_text(written) if isinstance(written, list) else written
    return text.strip() if isinstance(text, str) else ""


def bullet_text(lines: list[Any]) -> str | None:
    """One Markdown bullet per line of a non-empty list of non-empty strings; ``None`` for another list."""
    if not lines or not all(isinstance(line, str) and line.strip() for line in lines):
        return None
    return "\n".join(bullet(line) for line in lines)


def bullet(line: str) -> str:
    """``line`` stripped, as a Markdown bullet: kept when it starts with ``-``, else prefixed with ``- ``."""
    return line.strip() if line.lstrip().startswith("-") else f"- {line.strip()}"


def json_object(reply: str) -> dict[str, Any]:
    """The JSON object in a model reply, from the first ``{`` to the last ``}`` after the reasoning, which ends at the
    reply's first ``</think>``; ``ValueError`` when the reply holds no JSON object."""
    # Reasoning comes first and ends at its first closing tag; a later "</think>" is text inside the answer.
    _, tag, after = reply.partition("</think>")
    answer = after if tag else reply
    start = answer.find("{")
    if start < 0:
        raise ValueError("it holds no JSON object")
    # The text runs from a "{" to a "}", so it parses only as an object; without a "}" after the "{" it is empty.
    try:
        value: dict[str, Any] = json.loads(answer[start : answer.rfind("}") + 1])
    # A reply nested past the interpreter's recursion limit cannot parse: it is a reply of another form.
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"it is not JSON ({exc})") from None
    return value


def slug_of(name: str) -> str:
    """The slug of a skill name: its letters and digits as lowercase ASCII, in groups joined by hyphens and cut to
    ``MAX_SLUG_CHARS``; a name without any is named by the start of the SHA-256 digest of its UTF-8 bytes, where a
    lone surrogate (a JSON escape can make one) passes through."""
    letters = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    slug = "-".join(re.findall(r"[a-z0-9]+", letters))[:MAX_SLUG_CHARS].strip("-")
    return slug or hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:16]
