"""The student's call of a trajectory, as chat messages that a chat template takes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reef.core.trajectory.atif import atif_messages
from reef.core.trajectory.rendering import flatten_content, normalize_messages_for_template, trajectory_tools
from reef.protocol.samples import TrajectorySample


@dataclass(frozen=True)
class StudentCall:
    """The student's call of a distillation sample, as chat messages that a chat template takes.

    Values: ``messages`` is the request of the call, normalized for a chat template
    (``normalize_messages_for_template``); ``tools`` its tools, or None; ``reply`` the text of its reply;
    ``reply_message`` the reply as an assistant message normalized for a chat template, with its reasoning and tool
    calls.
    Purpose: ``student_call`` makes it from the sample's ATIF trajectory; a recipe composes the teacher's request
    from it.
    """

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    reply: str
    reply_message: dict[str, Any]


def student_call(sample: TrajectorySample) -> StudentCall:
    """The student's call of ``sample``, a trajectory whose last step is the student's reply.

    ``ValueError``: the trajectory does not end with an agent reply.
    """
    conversation = normalize_messages_for_template(atif_messages(sample.trajectory, fold_replies=True))
    if not conversation or conversation[-1]["role"] != "assistant":
        raise ValueError("a distillation sample ends with the student's reply")
    return StudentCall(
        conversation[:-1],
        trajectory_tools(sample.trajectory),
        flatten_content(conversation[-1].get("content")),
        conversation[-1],
    )
