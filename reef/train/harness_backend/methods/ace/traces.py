"""What ACE reads of one run: which traces of a job are runs, and the text of a run that the Reflector reads.

Both functions read one trace alone, so by the standard form of a recipe they are the concern of the samples
service. They stay in the training service, and ``ACE.run`` calls them, for two reasons found in the code:

- A job's traces do not all come from the samples service. On an offline job (``TrainTaskJobData``) the harness
  backend rolls the train tasks out in the training service and writes each run as a trace
  (``reef.train.harness_backend.workspace.write_run_trace``). No samples stage sees those runs.
- A samples stage has no field for a text of its own. The backend writes the fixed fields of ``Trace`` and the
  trajectory of each sample (``write_traffic_trace``), and a method reads only those.
"""

from __future__ import annotations

from collections.abc import Mapping

from reef.core.trajectory.atif import atif_messages
from reef.train.harness_backend.workspace import Trace

#: The characters of one trace that the Reflector reads; a longer trace keeps its start and its end.
TRACE_CHARS = 30_000


def is_run(trace: Trace) -> bool:
    """Whether ``trace`` is a run: it has a score or a reply.

    A model call that ends on a tool call is the middle of a run. It has no reply, and the call that ends with
    the reply carries the whole run. Such a trace comes from ``InferenceSamples``, which makes one unscored
    sample of each model call. A rolled-out run that could not run and gave no reply is no run here either.
    """
    return trace.score is not None or bool(trace.reply)


def trace_text(trace: Trace) -> str:
    """What the Reflector reads of ``trace``.

    The text starts with the trace's score, feedback and failure, each when the trace has one. Then it has the
    conversation without the system prompt: one line per message, and one line per tool call. A run, whose
    trace has no trajectory, shows its task and its reply instead. A text longer than ``TRACE_CHARS`` keeps its
    first and its last ``TRACE_CHARS // 2`` characters.
    """
    lines = [
        f"{name}: {value}"
        for name, value in (("score", trace.score), ("feedback", trace.feedback), ("failure", trace.failure))
        if value is not None
    ]
    trajectory = trace.trajectory()
    if trajectory is None:
        lines.extend((f"[user] {trace.task or ''}", f"[assistant] {trace.reply or ''}"))
    else:
        for message in atif_messages(trajectory):
            if message["role"] == "system":
                continue
            text = content_text(message["content"])
            if text:
                lines.append(f"[{message['role']}] {text}")
            lines.extend(
                f"[tool call] {call['function']['name']} {call['function']['arguments']}"
                for call in message.get("tool_calls", ())
            )
    text = "\n".join(lines)
    if len(text) <= TRACE_CHARS:
        return text
    half = TRACE_CHARS // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"


def content_text(content: object) -> str:
    """The text of a message's content: the text itself, or the text of each part, with ``[<type>]`` for a part
    without text, such as an image."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", f"[{part.get('type')}]")) for part in content if isinstance(part, Mapping)
        )
    return ""


__all__ = ["is_run", "trace_text"]
