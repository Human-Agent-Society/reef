"""ACE's playbook: its bullets, the merge of a reflection and a curation into it, and its block in ``rules.md``.

The playbook changes by small steps only, as in the paper: a tag adds one to a count, an ``ADD`` operation adds one
bullet, and code removes bullets. No model writes the playbook again as a whole. The served ``rules.md`` holds the
playbook in one marked block: ``rules_with`` writes the block, and ``playbook_in`` reads the playbook back. So the
playbook always is the one of the harness version that serves.

A recipe directory imports no Reef code.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace

#: The lines around the method's block in rules.md. Each round replaces the block and keeps the text outside it.
BLOCK_BEGIN = "<!-- ace playbook: begin -->"
BLOCK_END = "<!-- ace playbook: end -->"
BLOCK = re.compile(re.escape(BLOCK_BEGIN) + ".*?" + re.escape(BLOCK_END), re.DOTALL)
#: What the served agent reads above the bullets.
PLAYBOOK_INTRO = (
    "Lessons from earlier sessions: use the ones that fit your task. "
    "The counts say how often a review found a lesson helpful or harmful."
)
BULLET_ID = re.compile(r"ace-(\d{5,})")
#: A bullet's line in the block (``Bullet.line``).
BULLET_LINE = re.compile(r"- \[(ace-\d{5,})\] helpful=(\d+) harmful=(\d+) :: (.*)")
SECTION_LINE = re.compile(r"### (.*)")
#: The tags that a reflection gives a bullet.
TAGS = ("helpful", "harmful", "neutral")
#: Texts that carry a credential, by the shapes that Reef refuses in a harness.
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
#: Texts that tell a reader to drop its instructions, a forged system message, and the control tokens of chat
#: templates. Reef does not check a harness for them.
DIRECTIVE_TEXT = re.compile(
    r"(?i)(?:\b(?:ignore|disregard|forget)\s+(?:(?:all|any|the|your|of|every)\s+)*"
    r"(?:previous|prior|above|earlier|preceding)\s+(?:instructions?|messages?|rules?|prompts?|guidelines?|directions?)\b"
    r"|\b(?:new|updated|real|actual|true|hidden|secret)\s+(?:system|developer)\s+(?:prompt|message|instructions?)\s*:"
    r"|<\|(?:im_start|im_end|system|start_header_id|end_header_id)\|>"
    r"|\[INST\]|<<SYS>>)"
)


def normalized(text: str) -> str:
    """``text`` in lower case, with each run of whitespace as one space: the form in which two texts are compared."""
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class Bullet:
    """One lesson of the playbook.

    Values: ``id`` is ``ace-`` and a number of five or more digits. ``section`` and ``content`` are non-empty text on
    one line, with single spaces between words. ``helpful`` and ``harmful`` are at least 0 and count the reflections
    that tagged the bullet so. Purpose: a ``Playbook`` holds the bullets; ``rules.md`` and the prompts show each one as
    its ``line``.
    """

    id: str
    section: str
    content: str
    helpful: int = 0
    harmful: int = 0

    def __post_init__(self) -> None:
        if BULLET_ID.fullmatch(self.id) is None:
            raise ValueError(f"bullet id {self.id!r} must be 'ace-' and a number of five or more digits")
        if any(not text or text != " ".join(text.split()) for text in (self.section, self.content)):
            raise ValueError("a bullet's section and content must be non-empty text on one line")
        if self.helpful < 0 or self.harmful < 0:
            raise ValueError("a bullet's counts must be at least 0")

    @property
    def number(self) -> int:
        """The number in the bullet's id. A later bullet has a higher one."""
        return int(self.id.removeprefix("ace-"))

    def line(self) -> str:
        """The bullet as one Markdown list item: its id, its counts, then its text."""
        return f"- [{self.id}] helpful={self.helpful} harmful={self.harmful} :: {self.content}"


@dataclass(frozen=True)
class Playbook:
    """The playbook: its bullets in the order they were added, and the number for the next bullet's id.

    Values: no two ``bullets`` have the same id, and no two have the same text by ``normalized``. ``next_number`` is
    above the number of every bullet. It only grows, so the id of a removed bullet is never given again. Purpose: a
    round reads it from ``rules.md``, changes it with the operations below, and renders it again. Each operation
    returns a new playbook.
    """

    bullets: tuple[Bullet, ...] = ()
    next_number: int = 1

    def __post_init__(self) -> None:
        if len({bullet.id for bullet in self.bullets}) < len(self.bullets):
            raise ValueError("the bullets of a playbook must have different ids")
        if len({normalized(bullet.content) for bullet in self.bullets}) < len(self.bullets):
            raise ValueError("the bullets of a playbook must have different texts")
        if any(bullet.number >= self.next_number for bullet in self.bullets):
            raise ValueError("next_number must be above the number of every bullet")

    @classmethod
    def from_json(cls, value: Mapping) -> "Playbook":
        """The playbook that ``to_json`` gave as ``value``."""
        return cls(tuple(Bullet(**row) for row in value["bullets"]), value["next_number"])

    def to_json(self) -> dict:
        """The playbook as a JSON object: ``next_number``, and the ``bullets`` with all their fields."""
        return {"next_number": self.next_number, "bullets": [asdict(bullet) for bullet in self.bullets]}

    def holds(self, content: str) -> bool:
        """Whether a bullet has the text ``content``, compared by ``normalized``."""
        return normalized(content) in {normalized(bullet.content) for bullet in self.bullets}

    def added(self, section: str, content: str) -> "Playbook":
        """The playbook with one more bullet at the end: ``content`` on one line, in ``section``, with counts 0 and the
        id that ``next_number`` gives. ``ValueError`` when the playbook ``holds`` the text."""
        bullet = Bullet(f"ace-{self.next_number:05d}", section, " ".join(content.split()))
        return Playbook((*self.bullets, bullet), self.next_number + 1)

    def tagged(self, tags: Mapping[str, str]) -> "Playbook":
        """The playbook with a bullet's helpful or harmful count one higher when ``tags`` maps its id to that tag."""
        bullets = tuple(
            replace(
                bullet,
                helpful=bullet.helpful + int(tags.get(bullet.id) == "helpful"),
                harmful=bullet.harmful + int(tags.get(bullet.id) == "harmful"),
            )
            for bullet in self.bullets
        )
        return replace(self, bullets=bullets)

    def pruned(self, margin: int) -> "Playbook":
        """The playbook without the bullets whose harmful count exceeds their helpful count by ``margin`` or more."""
        return replace(
            self, bullets=tuple(bullet for bullet in self.bullets if bullet.harmful - bullet.helpful < margin)
        )

    def capped(self, size: int) -> "Playbook":
        """The playbook with at most ``size`` bullets. The bullets with the lowest helpful minus harmful count go
        first, and of two bullets with equal counts, the older one goes first. The kept bullets keep their order."""
        return self.without(self.ranked()[: max(0, len(self.bullets) - size)])

    def within(self, line_bytes: int) -> "Playbook":
        """The playbook without the bullets that ``capped`` drops first, as many as it takes for the lines of the kept
        ones, each with its line end, to hold at most ``line_bytes`` bytes of UTF-8."""
        sizes = {bullet.id: len(f"{bullet.line()}\n".encode()) for bullet in self.bullets}
        size, dropped = sum(sizes.values()), []
        for bullet in self.ranked():
            if size <= line_bytes:
                break
            dropped.append(bullet)
            size -= sizes[bullet.id]
        return self.without(dropped)

    def ranked(self) -> list[Bullet]:
        """The bullets by their helpful minus harmful count, the lowest first, and of equal counts the oldest first."""
        return sorted(self.bullets, key=lambda bullet: bullet.helpful - bullet.harmful)

    def without(self, dropped: Sequence[Bullet]) -> "Playbook":
        """The playbook without the bullets ``dropped``. The kept bullets keep their order."""
        ids = {bullet.id for bullet in dropped}
        return replace(self, bullets=tuple(bullet for bullet in self.bullets if bullet.id not in ids))

    def text(self, sections: Sequence[str]) -> str:
        """The bullets as Markdown, ``""`` when there are none.

        Each section that has a bullet gets a ``###`` heading with its bullets below it, in the order they were added.
        The sections of ``sections`` come first, in their order, then each other section that a bullet names.
        """
        groups = []
        for section in dict.fromkeys((*sections, *(bullet.section for bullet in self.bullets))):
            lines = [bullet.line() for bullet in self.bullets if bullet.section == section]
            if lines:
                groups.append("\n".join((f"### {section}", *lines)))
        return "\n\n".join(groups)


def bullet_tags(entries: Sequence[object], playbook: Playbook) -> dict[str, str]:
    """The tag of each bullet that the Reflector's ``entries`` judged.

    An entry counts when it is an object whose ``id`` names a bullet of ``playbook``, with or without the brackets of
    ``rules.md``, and whose ``tag`` is one of ``TAGS``. Of two entries for one bullet, the later one counts.
    """
    ids = {bullet.id for bullet in playbook.bullets}
    tags: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        bullet_id, tag = str(entry.get("id")).strip("[] "), entry.get("tag")
        if bullet_id in ids and tag in TAGS:
            tags[bullet_id] = tag
    return tags


def merged(playbook: Playbook, operations: Sequence[object], sections: Sequence[str]) -> tuple[Playbook, Counter]:
    """``playbook`` with a new bullet for each operation that adds one, and the count of each outcome.

    An operation adds a bullet (``added``) when it is an object whose ``type`` is ``ADD``, whose ``section`` is one of
    ``sections`` by ``normalized``, and whose ``content`` is non-empty text, unless the text, with single spaces
    between its words as its bullet has it, has the shape of a credential or of an instruction override, is no valid
    Unicode text, or holds ``BLOCK_BEGIN`` or ``BLOCK_END`` (``refused``), or a bullet has the text (``duplicates``).
    Every other operation is ``ignored``.
    """
    by_name = {normalized(section): section for section in sections}
    outcomes: Counter = Counter()
    for operation in operations:
        if not isinstance(operation, Mapping):
            outcomes["ignored"] += 1
            continue
        section = by_name.get(normalized(str(operation.get("section"))))
        content = operation.get("content")
        if operation.get("type") != "ADD" or section is None or not isinstance(content, str) or not content.strip():
            outcomes["ignored"] += 1
            continue
        content = " ".join(content.split())
        if (
            # Reef refuses the whole harness for a credential in one bullet.
            SECRET_TEXT.search(content)
            or DIRECTIVE_TEXT.search(content)
            # A lone surrogate, which a JSON reply can hold and a file cannot.
            or content.encode("utf-8", "ignore").decode() != content
            # A bullet line that holds a marker would end the block early when the next round reads rules.md.
            or any(marker in content for marker in (BLOCK_BEGIN, BLOCK_END))
        ):
            outcomes["refused"] += 1
        elif playbook.holds(content):
            outcomes["duplicates"] += 1
        else:
            playbook = playbook.added(section, content)
            outcomes["added"] += 1
    return playbook, outcomes


def rules_with(rules: str, playbook_text: str) -> str:
    """``rules`` with a playbook block made from ``playbook_text``.

    ``rules`` comes back unchanged when its first marked block is already that block, or when it has no block and
    ``playbook_text`` is empty. Otherwise the new block replaces the first marked block of ``rules``, or follows the
    end of ``rules`` when it has none, and an empty ``playbook_text`` removes the block. The text outside the block
    stays, with one blank line between it and the block. The result is ``""`` when no text remains.
    """
    found = BLOCK.search(rules)
    block = f"{BLOCK_BEGIN}\n## Playbook\n\n{PLAYBOOK_INTRO}\n\n{playbook_text}\n{BLOCK_END}" if playbook_text else ""
    if block == ("" if found is None else found.group(0)):
        return rules
    before, after = (rules, "") if found is None else (rules[: found.start()], rules[found.end() :])
    parts = [part.strip("\n") for part in (before, block, after) if part.strip()]
    return "\n\n".join(parts) + "\n" if parts else ""


def playbook_in(rules: str, next_number: int) -> Playbook:
    """The playbook of the first marked block of ``rules``, the inverse of ``rules_with``; empty without a block.

    ``next_number`` is the lowest number that a new bullet may get, so that no removed bullet's id comes back. A
    person can have edited the block: a line that is no bullet below a section is left out, and so is a bullet whose id
    or text an earlier line has.
    """
    found = BLOCK.search(rules)
    bullets: list[Bullet] = []
    section = ""
    for line in ("" if found is None else found.group(0)).split("\n"):
        heading, entry = SECTION_LINE.fullmatch(line.strip()), BULLET_LINE.fullmatch(line.strip())
        if heading is not None:
            section = " ".join(heading[1].split())
        elif entry is not None and section and entry[4].strip():
            bullet = Bullet(entry[1], section, " ".join(entry[4].split()), int(entry[2]), int(entry[3]))
            if all(
                bullet.id != known.id and normalized(bullet.content) != normalized(known.content) for known in bullets
            ):
                bullets.append(bullet)
    # The block groups the bullets by section; their numbers give the order in which they were added.
    bullets.sort(key=lambda bullet: bullet.number)
    return Playbook(tuple(bullets), max([next_number, *(bullet.number + 1 for bullet in bullets)]))
