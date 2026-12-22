"""The evaluations of one iteration: start them, and start one again that gave nothing.

Each entry of the step's ``evaluations`` is ``{"tries", "started"}``. The key of an evaluation follows from the
iteration, the entry's name and the number of tries, so an attempt that runs again finds what the first one started.
"""

from collections.abc import Sequence

from models import SettingsError
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef

#: The evaluations that one entry starts before its tree counts as one that Reef cannot run.
TRIES = 3


class NoScoresError(Exception):
    """``TRIES`` evaluations of a tree failed."""


def new_entry() -> dict:
    """A new entry of the step's ``evaluations``."""
    return {"tries": 1, "started": False}


def ended_evaluation(
    reef: Reef, name: str, entry: dict, artifact: str, benchmark: str, tasks: Sequence[str], rollouts: int
) -> Evaluation | str:
    """The evaluation of the harness ``artifact`` when it finished, or the key of one that still runs, for
    ``resume_when``.

    It starts the evaluation when ``entry`` has none yet, and another one when the last one failed or was cancelled, or
    when Reef no longer keeps it. ``NoScoresError`` after ``TRIES`` of them. The caller saves ``entry``.
    ``SettingsError`` when Reef refuses to evaluate the tasks: it checked the tree when it was imported.
    """
    while entry["tries"] <= TRIES:
        key = f"{name}-{entry['tries']}"
        evaluation = None
        try:
            if entry["started"]:
                evaluation = reef.evaluation(key)
            else:
                evaluation = reef.evaluate(
                    key=key,
                    artifact_id=artifact,
                    model="active",
                    benchmark=benchmark,
                    task_names=tasks,
                    rollouts_per_task=rollouts,
                )
                entry["started"] = True
        except ReefClientError as exc:
            if entry["started"] and exc.status == 404:
                print(f"the evaluation {key} is gone")
            elif not entry["started"] and exc.status in (400, 404):
                raise SettingsError(f"Reef does not evaluate the benchmark {benchmark!r}: {exc.body}") from exc
            else:
                raise
        if evaluation is not None:
            if not evaluation.ended:
                return key
            if evaluation.state == "finished":
                return evaluation
            print(f"the evaluation {key} failed: {evaluation.error}")
        entry.update(tries=entry["tries"] + 1, started=False)
    raise NoScoresError(f"{TRIES} evaluations of the tree failed")
