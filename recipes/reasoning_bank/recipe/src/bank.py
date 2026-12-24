"""The bank of ReasoningBank: the memory items, and the skills that serve them.

Each item is served as the Agent Skill ``skills/rb-<slug>/SKILL.md`` of the harness. ``run`` keeps the items of the
bank in the state of the script, oldest first, for the artifact that serves them.
"""

import hashlib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import yaml

#: The outcomes of a run: an item is a strategy from a success, or a lesson from a failure.
OUTCOMES = ("success", "failure")
#: The outcome of an item that the script read from a skill, which does not say it.
UNKNOWN = "unknown"
#: The directory of the method's skills; the method leaves every other file of the harness as it is.
SKILL_PREFIX = "rb-"
SKILL_ROOT = f"skills/{SKILL_PREFIX}"
SKILL_FILE = "/SKILL.md"
#: The Agent Skills format allows a skill name of at most 64 characters and a description of at most 1024.
MAX_SLUG_CHARS = 64 - len(SKILL_PREFIX)
MAX_DESCRIPTION_CHARS = 1024
#: A slug is lowercase ASCII letters and digits in groups joined by single hyphens, as a skill name must be.
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class MemoryItem:
    """One item of the bank: a strategy from a successful run, or a lesson from a failed one.

    Values: ``slug`` matches ``SLUG`` and has at most ``MAX_SLUG_CHARS`` characters. ``title`` and ``description`` are
    non-empty single lines without leading, trailing or repeated whitespace; the description has at most
    ``MAX_DESCRIPTION_CHARS`` characters. ``content`` is non-empty text without leading or trailing whitespace. Every
    text encodes as UTF-8. ``outcome`` is one of ``OUTCOMES``, the outcome of the run that the item came from, and
    ``step`` from 1 is the number of the round that wrote it, counted from 1. An item that ``items_of_skills`` read has
    the outcome ``UNKNOWN`` and the step 0. Purpose: ``algorithm`` makes it from a model's reply; the state keeps it,
    and the harness has it as the file ``path`` with the text ``skill()``.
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
        if isinstance(self.step, bool) or not isinstance(self.step, int):
            raise ValueError("an item step must be an integer")
        if not ((self.outcome in OUTCOMES and self.step >= 1) or (self.outcome == UNKNOWN and self.step == 0)):
            raise ValueError(f"an item has an outcome of {', '.join(OUTCOMES)} and a step from 1")

    @property
    def path(self) -> str:
        """The path of the item's skill in the harness: ``skills/rb-<slug>/SKILL.md``."""
        return f"{SKILL_ROOT}{self.slug}{SKILL_FILE}"

    def skill(self) -> str:
        """The item's ``SKILL.md``: ``name`` and ``description`` frontmatter, then the title as a heading and the
        content.

        The harness lists each skill's name and description to the agent, and the agent opens the skills that fit its
        task. The description is thus the key by which the agent retrieves the item.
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

    The words of a title are its groups of letters and digits, without case and accents. The ASCII form is the words in
    lowercase ASCII, joined by hyphens. When the ASCII form keeps all the words and fits ``MAX_SLUG_CHARS``, it is the
    slug. Otherwise the slug is a cut prefix of the ASCII form, a hyphen, and the first 8 hex digits of the SHA-256
    digest of the words, so titles with other words get other slugs. A title without an ASCII letter or digit gets the
    first 16 hex digits of the SHA-256 digest of the title.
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


def with_skills(files: Mapping[str, str], bank: Sequence[MemoryItem]) -> dict[str, str]:
    """The harness ``files`` with exactly the items of ``bank`` as its ``skills/rb-*`` skills; its other files stay."""
    others = {path: text for path, text in files.items() if not path.startswith(SKILL_ROOT)}
    return {**others, **{item.path: item.skill() for item in bank}}


def items_of_skills(files: Mapping[str, str]) -> list[MemoryItem]:
    """The items of the ``skills/rb-*`` skills of the harness ``files``, by path: the bank of a harness that this run
    did not make, such as one of an earlier run. A skill that is not in the form of ``MemoryItem.skill`` gives none."""
    items = []
    for path, text in sorted(files.items()):
        if not (path.startswith(SKILL_ROOT) and path.endswith(SKILL_FILE) and text.startswith("---\n")):
            continue
        header, _, body = text.removeprefix("---\n").partition("\n---\n")
        heading, _, content = body.strip().partition("\n")
        try:
            fields = yaml.safe_load(header)
            if not isinstance(fields, dict) or not heading.startswith("# "):
                continue
            slug = path[len(SKILL_ROOT) : -len(SKILL_FILE)]
            title = heading.removeprefix("# ")
            items.append(MemoryItem(slug, title, fields.get("description"), content.strip(), UNKNOWN, 0))
        except (ValueError, yaml.YAMLError):
            continue
    return items
