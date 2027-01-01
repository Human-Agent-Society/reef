"""GEPA's reflection prompt, and the new text in the reply.

``reflection_prompt.md`` is ``InstructionProposalSignature.default_prompt_template`` of GEPA 0.1.2, word for word;
``render_prompt`` reproduces that class's ``format_samples``, and ``extract_new_text`` its ``output_extractor``.

    Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
    https://github.com/gepa-ai/gepa - MIT License

The texts of the runs go in as they are, as upstream does it, so run GEPA on tasks that you trust.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

#: The file ends with a newline that the template does not have.
PROMPT_TEMPLATE = Path(__file__).with_name("reflection_prompt.md").read_text(encoding="utf-8").removesuffix("\n")
#: Upstream's cap of the header level of nested values.
MAX_HEADER_LEVEL = 6


def render_value(value: object, level: int = 3) -> str:
    """``value`` as markdown: a mapping or a list as headers at ``level``, anything else as its text."""
    if isinstance(value, Mapping):
        parts = [(str(key), item) for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        parts = [(f"Item {number}", item) for number, item in enumerate(value, start=1)]
    else:
        return f"{str(value).strip()}\n\n"
    below = min(level + 1, MAX_HEADER_LEVEL)
    return "".join(f"{'#' * level} {title}\n{render_value(item, below)}" for title, item in parts) or "\n"


def render_prompt(current_text: str, records: Sequence[Mapping[str, object]]) -> str:
    """The reflection prompt: the component's text, then ``records``, one for each run, as numbered examples."""
    side_info = "\n\n".join(
        f"# Example {number}\n" + "".join(f"## {key}\n{render_value(value)}" for key, value in record.items())
        for number, record in enumerate(records, start=1)
    )
    return PROMPT_TEMPLATE.replace("<curr_param>", current_text).replace("<side_info>", side_info)


def extract_new_text(reply: str) -> str:
    """The text between the first and the last fence of the answer, the text after the last ``</think>``, without the
    language tag. A reply that opens a fence and never closes it, or closes one that it never opened, gives the rest,
    and a reply without a fence all of it."""
    reply = reply.rpartition("</think>")[2]
    start = reply.find("```") + 3
    end = reply.rfind("```")
    if start >= end:
        stripped = reply.strip()
        if stripped.startswith("```"):
            opening = re.match(r"^```\S*\n?", reply)
            if opening is not None:
                return reply[opening.end() :].strip()
        elif stripped.endswith("```"):
            return stripped[:-3].strip()
        return stripped
    content = reply[start:end]
    language = re.match(r"^\S*\n", content)
    if language is not None:
        content = content[language.end() :]
    return content.strip()
