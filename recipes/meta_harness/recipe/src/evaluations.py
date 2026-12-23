"""The evaluations of one iteration: start them, and start one again that gave nothing.

Each entry of the step's ``evaluations`` is ``{"tries", "started", "first_wait"}``. ``first_wait`` is the first of the
rounds in a row that waited for the scenario's model to load, or None. The key of an evaluation follows from the
iteration, the entry's name and the number of tries, so an attempt that runs again finds what the first one started.
"""

import json
import time
from collections.abc import Iterable, Sequence

from models import SettingsError
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef

#: The evaluations that one entry starts before its tree counts as one that Reef cannot run.
TRIES = 3
#: The seconds until the next round while the scenario loads the model that the harness runs on, and the rounds in a row
#: that wait for it before the run ends.
WAIT_SECONDS = 300.0
MAX_WAITS = 12


class NoScoresError(Exception):
    """``TRIES`` evaluations of a tree failed."""


def new_entry() -> dict:
    """A new entry of the step's ``evaluations``."""
    return {"tries": 1, "started": False, "first_wait": None}


def ended_evaluation(
    reef: Reef, name: str, entry: dict, artifact: str, benchmark: str, tasks: Sequence[str], rollouts: int
) -> Evaluation | dict:
    """The evaluation of the harness ``artifact`` when it finished, or the condition of the next round for
    ``resume_when``: while the evaluation runs, or while the scenario loads its model.

    It starts the evaluation when ``entry`` has none yet, and another one when the last one failed or was cancelled, or
    when Reef no longer keeps it. ``NoScoresError`` after ``TRIES`` of them. The caller saves ``entry``.
    ``SettingsError`` when Reef refuses to evaluate the tasks: it checked the tree when it was imported. A wait for the
    model is no try; ``SettingsError`` after ``MAX_WAITS`` rounds of it.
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
            code, message = reef_refusal(exc)
            if exc.status == 409 and code == "model_not_ready":
                # The number of the round counts, so a round that runs again counts once.
                if entry["first_wait"] is None:
                    entry["first_wait"] = reef.round.round
                waits = reef.round.round - entry["first_wait"] + 1
                if waits < MAX_WAITS:
                    print(f"the evaluation {key} waits: {code}: {message}")
                    return {"at": time.time() + WAIT_SECONDS}
                raise SettingsError(f"the scenario's model did not load in {waits} rounds: {code}: {message}") from exc
            if entry["started"] and exc.status == 404:
                print(f"the evaluation {key} is gone")
            elif not entry["started"] and exc.status in (400, 404):
                raise SettingsError(f"Reef does not evaluate the benchmark {benchmark!r}: {message}") from exc
            else:
                raise
        if evaluation is not None:
            if not evaluation.ended:
                return {"done": key}
            if evaluation.state == "finished":
                return evaluation
            print(f"the evaluation {key} failed: {evaluation.error}")
        entry.update(tries=entry["tries"] + 1, started=False, first_wait=None)
    raise NoScoresError(f"{TRIES} evaluations of the tree failed")


def evaluated_model(evaluation: Evaluation) -> dict:
    """The model that answered ``evaluation``: ``{"artifact_id", "name"}``. ``artifact_id`` is the artifact with its
    weights, None for a provider's model, and ``name`` the name that it was served under. An older Reef gives
    neither."""
    return {"artifact_id": evaluation.model_artifact_id, "name": evaluation.model}


def check_model(found: dict, known: Iterable[dict | None]) -> None:
    """``SettingsError`` when the model ``found`` of new scores is another one than one of ``known``, the models of the
    scores that they join: scores of two models do not compare. None in ``known`` stands for no scores.

    Two artifacts decide when both sides name one. The names decide only when neither side has an artifact, since the
    same weights can get another name when an engine starts again."""
    for model in known:
        if model is None:
            continue
        field = "artifact_id" if model["artifact_id"] or found["artifact_id"] else "name"
        if model[field] and found[field] and model[field] != found[field]:
            raise SettingsError(
                f"the scenario's model changed from {model[field]} to {found[field]}, so the new scores do not compare "
                "with the earlier ones: start a new run"
            )


def reef_refusal(refusal: ReefClientError) -> tuple[str, str]:
    """The code and the message of Reef's JSON error body ``{"error": {"code", "message", ...}, "request_id"}``.

    Recognizes the legacy ``model_not_ready:`` text prefix for rollback compatibility. Any other body gives an empty
    code and the whole body as the message.
    """
    try:
        body = json.loads(refusal.body)
    except ValueError:
        if refusal.body.startswith("model_not_ready:"):
            return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
        return "", refusal.body
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
        return error["code"], error["message"]
    if refusal.body.startswith("model_not_ready:"):
        return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
    return "", refusal.body
