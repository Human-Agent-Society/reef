"""What a Meta-Harness prompt shows of the evaluation runs: which runs, and an excerpt of the records of each.

Choosing what of a run a later step reads is the concern of the samples service in the standard form of a recipe.
These functions stay in the training service, and ``MetaHarness.run`` calls them, for a reason found in the code:
the runs are evaluation runs of candidates, which the run workers of the evaluation make and the history keeps
(``History.runs_of``, ``History.run_dir``). They are not reported runs, so no samples stage sees them. The choice
also reads all members together: it takes turns over the population, so it is not a function of one run alone.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.evaluation.harness.history import History
from reef.harness.tree.checks import redact_secret_shaped
from reef.train.harness_backend.methods.meta_harness.population import Member


def run_excerpts(
    history: History, members: Sequence[Member], task_ids: Mapping[str, str], *, max_runs: int, run_chars: int
) -> list[dict[str, Any]]:
    """The evaluation runs a prompt shows, each with an excerpt of its records: at most ``max_runs``.

    The members take turns, the served member first and the others newest
    first, and each gives its failed runs and then its lowest scores
    first, so the prompt shows where every candidate falls short. One
    excerpt, and one failure text, has at most ``run_chars`` characters.
    """
    served = [member for member in members if member.outcome == "served"]
    others = [member for member in reversed(members) if member.outcome != "served"]
    worst_first = (
        sorted(member.runs, key=lambda task_run: (not task_run.score.is_failed, task_run.score.value or 0.0))
        for member in (*served, *others)
    )
    shown = (task_run for turn in itertools.zip_longest(*worst_first) for task_run in turn if task_run is not None)
    return [
        {
            "candidate_id": task_run.tree,
            "task": task_ids[task_run.task],
            "repeat": task_run.repeat,
            "score": task_run.score.to_json(),
            "failure": (
                None
                if task_run.failure is None
                else clipped(f"{task_run.failure.stage}: {task_run.failure.cause}", run_chars)
            ),
            "record": excerpt(history.run_dir(task_run.run_id), run_chars),
        }
        for task_run in itertools.islice(shown, max_runs)
    ]


def excerpt(directory: Path, limit: int) -> str:
    """The text files under ``directory``, each after a line that names it, cut to ``limit`` characters.

    Links and files that are not UTF-8 text are left out, and
    credential-shaped literals are redacted. A missing directory has no files.
    """
    parts = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        parts.append(f"--- {path.relative_to(directory).as_posix()} ---\n{text}")
    return clipped(redact_secret_shaped("\n".join(parts)), limit)


def clipped(text: str, limit: int) -> str:
    """``text`` when it has at most ``limit`` characters; otherwise its first and last characters, ``limit`` in
    all, around a line that says how many were left out."""
    if len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n[... {len(text) - limit} characters left out ...]\n{text[len(text) - (limit - head) :]}"


__all__ = ["run_excerpts"]
