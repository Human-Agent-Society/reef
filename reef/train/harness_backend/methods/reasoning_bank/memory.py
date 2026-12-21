"""The bank of ReasoningBank: the memory items, the file that keeps them, and the skills that serve them.

The bank is the method's state, ``state/memory.json``: the items, oldest first. Each item is served as the Agent
Skill ``skills/rb-<slug>/SKILL.md`` of the harness tree. ``ReasoningBank.run`` (``algorithm``) reads the bank, adds
the items of the job's runs, and writes the bank and the skills together.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from reef.harness.tree.tree import HarnessTree

#: The outcomes of a run: an item is a strategy from a success, or a lesson from a failure.
OUTCOMES = ("success", "failure")
#: The bank's file in ``state/``.
MEMORY_FILE = "memory.json"
#: The tree directory of the method's skills; the method leaves every other file of the tree as it is.
SKILL_PREFIX = "rb-"
SKILL_ROOT = f"skills/{SKILL_PREFIX}"
#: The Agent Skills format allows a skill name of at most 64 characters and a description of at most 1024.
MAX_SLUG_CHARS = 64 - len(SKILL_PREFIX)
MAX_DESCRIPTION_CHARS = 1024
#: A slug is lowercase ASCII letters and digits in groups joined by single hyphens, as a skill name must be.
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class MemoryItem:
    """One item of the bank: a strategy from a successful run, or a lesson from a failed one.

    Values: ``slug`` matches ``SLUG`` and has at most ``MAX_SLUG_CHARS`` characters. ``title`` and
    ``description`` are non-empty single lines without leading, trailing or repeated whitespace; the description
    has at most ``MAX_DESCRIPTION_CHARS`` characters. ``content`` is non-empty text without leading or trailing
    whitespace. Every text encodes as UTF-8. ``outcome`` is one of ``OUTCOMES``, the outcome of the run the item
    came from, and ``step`` ≥ 1 is the number of the job that wrote it.
    Purpose: ``state/memory.json`` holds the bank's items, oldest first. Each job adds the items the extractor
    writes and writes each item into the tree as the skill at ``path``, with the text ``skill()``.
    """

    slug: str
    title: str
    description: str
    content: str
    outcome: str
    step: int

    def __post_init__(self) -> None:
        if not isinstance(self.slug, str) or not SLUG.fullmatch(self.slug) or len(self.slug) > MAX_SLUG_CHARS:
            raise ValueError(f"an item slug must match {SLUG.pattern} in at most {MAX_SLUG_CHARS} characters")
        for name, line in (("title", self.title), ("description", self.description)):
            if not isinstance(line, str) or not line or line != " ".join(line.split()):
                raise ValueError(f"an item {name} must be one non-empty line")
        if len(self.description) > MAX_DESCRIPTION_CHARS:
            raise ValueError(f"an item description has at most {MAX_DESCRIPTION_CHARS} characters")
        if not isinstance(self.content, str) or not self.content or self.content != self.content.strip():
            raise ValueError("an item content must be non-empty text without leading or trailing whitespace")
        # A JSON escape can make a lone surrogate, which has no UTF-8 form: UnicodeEncodeError is a ValueError.
        "".join((self.title, self.description, self.content)).encode("utf-8")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"an item outcome must be one of {', '.join(OUTCOMES)}")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 1:
            raise ValueError("an item step must be a positive integer")

    @property
    def path(self) -> str:
        """The tree path of the item's skill: ``skills/rb-<slug>/SKILL.md``."""
        return f"{SKILL_ROOT}{self.slug}/SKILL.md"

    def skill(self) -> str:
        """The item's ``SKILL.md``: ``name`` and ``description`` frontmatter, then the title as a heading and the
        content.

        The harness lists each skill's name and description to the agent, and the agent opens the skills that fit
        its task. The description is thus the key by which the agent retrieves the item.
        """
        # The width keeps the longest description on one line.
        header = yaml.safe_dump(
            {"name": SKILL_PREFIX + self.slug, "description": self.description},
            sort_keys=False,
            allow_unicode=True,
            width=4096,
        )
        return f"---\n{header}---\n\n# {self.title}\n\n{self.content}\n"


def slug_of(title: str) -> str:
    """The slug of an item title, which names the item in the bank.

    The words of a title are its groups of letters and digits, without case and accents. The ASCII form is the
    words in lowercase ASCII, joined by hyphens. The ASCII form drops each letter that has no ASCII form, such as a
    Chinese character, and it can be longer than ``MAX_SLUG_CHARS``. When the ASCII form keeps all the words and
    fits, it is the slug. Otherwise the slug is a cut prefix of the ASCII form, a hyphen, and the first 8 hex digits
    of the SHA-256 digest of the words, so titles with other words get other slugs. A title without an ASCII letter
    or digit gets the first 16 hex digits of the SHA-256 digest of the title. Two titles with an ASCII letter or
    digit that differ only in case, accents or punctuation get one slug.
    """
    unaccented = "".join(
        char for char in unicodedata.normalize("NFKD", title) if not unicodedata.combining(char)
    ).casefold()
    ascii_form = "-".join(re.findall(r"[a-z0-9]+", unaccented.encode("ascii", "ignore").decode("ascii")))
    if not ascii_form:
        return hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    words = "-".join(re.findall(r"[^\W_]+", unaccented))
    if ascii_form == words and len(ascii_form) <= MAX_SLUG_CHARS:
        return ascii_form
    digest = hashlib.sha256(words.encode("utf-8")).hexdigest()[:8]
    return f"{ascii_form[: MAX_SLUG_CHARS - len(digest) - 1].rstrip('-')}-{digest}"


def read_bank(path: Path) -> list[MemoryItem]:
    """The items of the bank file ``path``, oldest first; no item when the file does not exist."""
    if not path.is_file():
        return []
    return [MemoryItem(**row) for row in json.loads(path.read_text(encoding="utf-8"))]


def write_bank(path: Path, bank: list[MemoryItem]) -> None:
    """Write ``bank`` to the bank file ``path``: a JSON list with one object for each item, oldest first."""
    rows = [asdict(item) for item in bank]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def skills_tree(tree: HarnessTree, bank: list[MemoryItem]) -> HarnessTree:
    """``tree`` with exactly the items of ``bank`` as its ``skills/rb-*`` skills; its other files stay."""
    others = {path: text for path, text in tree.files.items() if not path.startswith(SKILL_ROOT)}
    return HarnessTree({**others, **{item.path: item.skill() for item in bank}})


__all__ = ["MEMORY_FILE", "OUTCOMES", "MemoryItem", "read_bank", "skills_tree", "slug_of", "write_bank"]
