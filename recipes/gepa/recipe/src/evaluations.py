"""The evaluations of one iteration: start them, start one again that gave nothing, and read what the runs left.

Each entry of the step's ``evaluations`` is ``{"artifact", "tries", "started"}``. The key of an evaluation follows from
the iteration, the entry's name and the number of tries, so an attempt that runs again finds what the first one started.
"""

import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from example import Example
from feedback import feedback
from model import SettingsError
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef

#: The evaluations that one entry starts before its version counts as one that Reef cannot run.
TRIES = 3
#: The seconds that ``read_examples`` waits for the replies of the runs, which can arrive after the evaluation ended.
REPLY_WAIT_SECONDS = 60.0


class NoScoresError(Exception):
    """``TRIES`` evaluations of a version ended without a score."""


def entry_of(artifact: str) -> dict:
    """A new entry of the step's ``evaluations``, for the version ``artifact``."""
    return {"artifact": artifact, "tries": 1, "started": False}


def ended_evaluation(
    reef: Reef, key: str, entry: dict, benchmark: str, tasks: Sequence[str], rollouts: int
) -> Evaluation | str:
    """The evaluation of ``entry`` when it finished, or the key of one that still runs, for ``resume_when``.

    It starts the evaluation when the entry has none yet, and another one when the last one failed or was cancelled, or
    when Reef no longer keeps it. ``NoScoresError`` after ``TRIES`` of them. The caller saves ``entry``.
    ``SettingsError`` when Reef refuses to evaluate these tasks.
    """
    while entry["tries"] <= TRIES:
        name = f"{key}-{entry['tries']}"
        evaluation = None
        try:
            if entry["started"]:
                evaluation = reef.evaluation(name)
            else:
                evaluation = reef.evaluate(
                    key=name,
                    artifact_id=entry["artifact"],
                    model="active",
                    benchmark=benchmark,
                    task_names=tasks,
                    rollouts_per_task=rollouts,
                )
                entry["started"] = True
        except ReefClientError as exc:
            if entry["started"] and exc.status == 404:
                print(f"the evaluation {name} is gone")
            elif not entry["started"] and exc.status in (400, 404):
                raise SettingsError(f"Reef does not evaluate the benchmark {benchmark!r}: {exc}") from exc
            else:
                raise
        if evaluation is not None:
            if not evaluation.ended:
                return name
            if evaluation.state == "finished":
                return evaluation
            print(f"the evaluation {name} failed: {evaluation.error}")
        entry["tries"], entry["started"] = entry["tries"] + 1, False
    raise NoScoresError(f"{TRIES} evaluations of the version {entry['artifact']} gave no score")


def places(minibatch: Sequence[int], tasks: Sequence[str]) -> tuple[list[str], int, list[tuple[str, int]]]:
    """How an evaluation runs ``minibatch``, whose indexes of ``tasks`` can repeat: the distinct tasks, the rollouts of
    each, and for each index its task and the rollout that is its run."""
    seen: Counter[int] = Counter()
    runs = []
    for index in minibatch:
        runs.append((tasks[index], seen[index]))
        seen[index] += 1
    return [tasks[index] for index in seen], max(seen.values()), runs


def rollouts_of(evaluation: Evaluation, runs: Sequence[tuple[str, int]]) -> list[Mapping]:
    """The rollout of each of ``runs`` (``places``), with the ``task_index`` of its task."""
    tasks = {task["task"]: task for task in evaluation.tasks}
    return [{**tasks[task]["rollouts"][repeat], "task_index": tasks[task]["task_index"]} for task, repeat in runs]


def score_of(rollout: Mapping) -> float:
    """The score of ``rollout`` for GEPA: 0 for a failed one."""
    return 0.0 if rollout["score"] is None else float(rollout["score"])


def read_examples(
    reef: Reef, evaluation: Evaluation, runs: Sequence[tuple[str, int]], names: Mapping[str, str]
) -> list[dict[str, str]]:
    """GEPA's reflective dataset: the prompt, the reply and the feedback of each of ``runs``. ``names`` maps the ID of
    each task to its name. The error of a failed run is its feedback."""
    records = []
    waits_until = time.monotonic() + REPLY_WAIT_SECONDS
    for (task, repeat), rollout in zip(runs, rollouts_of(evaluation, runs), strict=True):
        read = reef.evaluation_rollout(evaluation.key, rollout["task_index"], repeat)
        while read["reply"] is None and read["state"] == "scored" and time.monotonic() < waits_until:
            time.sleep(1.0)
            read = reef.evaluation_rollout(evaluation.key, rollout["task_index"], repeat)
        with tempfile.TemporaryDirectory() as root:
            directory = reef.download_task(task, root)
            instruction = (Path(directory) / "instruction.md").read_text(encoding="utf-8")
            example = Example(
                task_id=task,
                name=names[task],
                instruction=instruction,
                directory=directory,
                reply=read["reply"] or "",
                score=score_of(rollout),
                rewards=dict(rollout["rewards"] or {}),
                verifier_calls=list(read["verifier_calls"]),
            )
            text = str(rollout["error"] or "") if rollout["state"] == "failed" else ""
            records.append(
                {
                    "Inputs": instruction,
                    "Generated Outputs": example.reply,
                    "Feedback": text or feedback(example),
                }
            )
    return records
