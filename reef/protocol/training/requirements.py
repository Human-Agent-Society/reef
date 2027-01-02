"""The requirements a client can attach to a training request. Parsing a check never executes it."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

#: What a ``requires`` item asks of the person: an OS permission to grant, a variable to set, a service to
#: connect, a program to install. A ``binary`` item's name is the program, looked for on PATH.
REQUIRE_KINDS = ("permission", "env", "service", "binary")
#: A snapshot names a handful of things to set up; a longer list is a request that should be split.
MAX_REQUIRES = 8
#: A prompt is one sentence saying what to enter or grant; the listings show it beside the item, so it stays short.
MAX_REQUIRE_PROMPT = 200
#: An item's name is shown, checked off and matched by name, so it keeps to the entry name pattern.
REQUIRE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
#: An env item names a variable the harness reads from the environment, so it is an identifier.
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: A half of a surrogate pair: a JSON string can hold it as an escape, and UTF-8 cannot.
LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")


def parse_requires(value: object, *, limit: int | None = MAX_REQUIRES) -> list[dict[str, Any]]:
    """Read ``requires`` as ``{name, kind, check?, prompt?}`` records. A ValueError names the first bad item.

    ``value`` is the list as the route or a proposer gave it: at most
    ``limit`` objects (``MAX_REQUIRES`` for one request; ``None`` for a
    chain union, which the cap never bounds), each with a ``name`` matching
    the entry name pattern, a ``kind`` from ``REQUIRE_KINDS``, an optional
    non empty ``check`` and an optional ``prompt``, one sentence telling the
    person what to enter or grant, stripped, at most ``MAX_REQUIRE_PROMPT``
    characters and dropped when blank; for kind ``env`` the variable named
    (the check, else the name) is a shell identifier. A ``binary`` item's
    name is the program to look for on PATH, so the entry name pattern,
    which admits no separator, is the whole of its constraint. Unknown keys
    are dropped; ``None`` means no items."""
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("requires must be a list of {name, kind, check, prompt} objects")
    if limit is not None and len(value) > limit:
        raise ValueError(f"requires must have at most {limit} items")
    items: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"requires[{index}] must be an object with a name and a kind")
        name, kind, check, prompt = item.get("name"), item.get("kind"), item.get("check"), item.get("prompt")
        if not isinstance(name, str) or not REQUIRE_NAME.fullmatch(name):
            raise ValueError(f"requires[{index}].name must be a non-empty string matching {REQUIRE_NAME.pattern}")
        if kind not in REQUIRE_KINDS:
            raise ValueError(f"requires[{index}].kind must be one of {REQUIRE_KINDS}")
        if check is not None and (not isinstance(check, str) or not check.strip()):
            raise ValueError(f"requires[{index}].check must be a non-empty string when present")
        if kind == "env" and not ENV_NAME.fullmatch(name if check is None else check):
            field = "name" if check is None else "check"
            raise ValueError(
                f"requires[{index}].{field} must be a variable name matching {ENV_NAME.pattern} for kind env"
            )
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError(f"requires[{index}].prompt must be a string when present")
        for field, text in (("check", check), ("prompt", prompt)):
            if text is not None and LONE_SURROGATE.search(text):
                raise ValueError(f"requires[{index}].{field} must be text that UTF-8 can hold")
        prompt = prompt.strip() if isinstance(prompt, str) else ""
        if len(prompt) > MAX_REQUIRE_PROMPT:
            raise ValueError(f"requires[{index}].prompt must be at most {MAX_REQUIRE_PROMPT} characters")
        parsed: dict[str, Any] = {"name": name, "kind": kind}
        if check is not None:
            parsed["check"] = check
        if prompt:
            parsed["prompt"] = prompt
        items.append(parsed)
    return items
