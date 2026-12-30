"""Extractor replies shared by the SkillLibrary tests."""

import json
from collections.abc import Sequence


def proposed(
    name: str | None,
    *,
    implicated: Sequence[str] = (),
    check: str = "Recompute the total.",
    procedure: str | list[str] | None = None,
) -> str:
    """An extractor reply that proposes the skill ``name`` (none for ``None``) and implicates ``implicated``."""
    skill = (
        None
        if name is None
        else {
            "name": name,
            "description": f"Use when {name.lower()} matters.",
            "procedure": f"- Do {name.lower()}." if procedure is None else procedure,
            "check": check,
            "known_bad": "A total that differs from the sum of its rows.",
        }
    )
    return json.dumps({"skill": skill, "implicated": list(implicated)})
