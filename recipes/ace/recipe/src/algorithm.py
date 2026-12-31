"""The method of ACE on one run: the Reflector analyses it, and the Curator writes new bullets for the playbook.

Based on Zhang et al., "Agentic Context Engineering" (arXiv 2510.04618). ``playbook`` merges what the two replies say.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from models import Model
from playbook import Playbook
from runs import Run, untrusted_text

PROMPTS = Path(__file__).parent / "prompts"
REFLECTOR_PROMPT = (PROMPTS / "reflector.md").read_text(encoding="utf-8")
CURATOR_PROMPT = (PROMPTS / "curator.md").read_text(encoding="utf-8")


class ReplyError(Exception):
    """A reply of the Reflector or of the Curator that is not the asked JSON."""


def reflect(model: Model, playbook: Playbook, sections: Sequence[str], run: Run) -> dict[str, Any]:
    """The Reflector's analysis of ``run``: the JSON object of its reply that has a ``key_insight``, and whose
    ``bullet_tags`` is a list when present. ``ReplyError`` for a reply without such an object."""
    prompt = (
        f"Playbook:\n{playbook.text(sections) or '(empty)'}\n\n"
        f"Trace:\n{untrusted_text(run.text(), 'recorded trace')}"
    )
    reflection = json_object(model.ask(REFLECTOR_PROMPT, prompt), "key_insight")
    if reflection is None or not isinstance(reflection.get("bullet_tags", []), list):
        raise ReplyError("the Reflector's reply is not the asked JSON")
    return reflection


def curate(
    model: Model,
    playbook: Playbook,
    sections: Sequence[str],
    max_bullets: int,
    reflection: Mapping[str, Any],
    run: Run,
) -> list[Any]:
    """The Curator's operations for ``reflection``: the ``operations`` list of the JSON object in its reply.
    ``ReplyError`` for a reply without such an object."""
    prompt = (
        f"Sections: {json.dumps(list(sections), ensure_ascii=False)}\n"
        f"The playbook holds {len(playbook.bullets)} bullets and keeps at most {max_bullets}.\n\n"
        f"Playbook:\n{playbook.text(sections) or '(empty)'}\n\n"
        f"Reflection:\n{untrusted_text(json.dumps(reflection, ensure_ascii=False, indent=2), 'reflection')}\n\n"
        f"Task:\n{untrusted_text(run.task or '(none)', 'recorded task')}"
    )
    curation = json_object(model.ask(CURATOR_PROMPT, prompt), "operations")
    if curation is None or not isinstance(curation["operations"], list):
        raise ReplyError("the Curator's reply is not the asked JSON")
    return curation["operations"]


def json_object(reply: str, key: str) -> dict[str, Any] | None:
    """The first JSON object in the answer, the text after the last ``</think>``, that has ``key``, with any text or code
    fence around it; None when the answer has no such object."""
    reply = reply.rpartition("</think>")[2]
    decoder = json.JSONDecoder()
    for start, char in enumerate(reply):
        if char != "{":
            continue
        try:
            value = decoder.raw_decode(reply, start)[0]
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and key in value:
            return value
    return None
