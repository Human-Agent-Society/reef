"""The evaluations of one iteration: start them, start one again that gave nothing, and read what the runs left.

Each entry of the step's ``evaluations`` is ``{"artifact", "tries", "started", "first_wait"}``. ``first_wait`` is the
first of the rounds in a row that waited for the scenario's model to load, or None. The key of an evaluation follows
from the iteration, the entry's name and the number of tries, so an attempt that runs again finds what the first one
started.
"""

import json
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from example import Example
from feedback import feedback
from model import SettingsError
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef

#: The evaluations that one entry starts before its version counts as one that Reef cannot run.
TRIES = 3
#: The seconds until the next round while the scenario loads the model that the harness runs on, and the rounds in a row
#: that wait for it before the run ends.
WAIT_SECONDS = 300.0
MAX_WAITS = 12
#: The seconds that ``read_examples`` waits for the replies of the runs, which can arrive after the evaluation ended.
REPLY_WAIT_SECONDS = 60.0


class NoScoresError(Exception):
    """``TRIES`` evaluations of a version ended without a score."""


def entry_of(artifact: str) -> dict:
    """A new entry of the step's ``evaluations``, for the version ``artifact``. ``model`` is the model of its scores
    (``evaluated_model``), None before it ended."""
    return {"artifact": artifact, "tries": 1, "started": False, "first_wait": None, "model": None}


def ended_evaluation(
    reef: Reef, key: str, entry: dict, benchmark: str, tasks: Sequence[str], rollouts: int
) -> Evaluation | dict:
    """The evaluation of ``entry`` when it finished, or the condition of the next round for ``resume_when``: while the
    evaluation runs, or while the scenario loads its model.

    It starts the evaluation when the entry has none yet, and another one when the last one failed or was cancelled, or
    when Reef no longer keeps it. ``NoScoresError`` after ``TRIES`` of them. The caller saves ``entry``.
    ``SettingsError`` when Reef refuses to evaluate these tasks. A wait for the model is no try and no metric call;
    ``SettingsError`` after ``MAX_WAITS`` rounds of it.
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
            code, message = reef_refusal(exc)
            if exc.status == 409 and code == "model_not_ready":
                # The number of the round counts, so a round that runs again counts once.
                if entry["first_wait"] is None:
                    entry["first_wait"] = reef.round.round
                waits = reef.round.round - entry["first_wait"] + 1
                if waits < MAX_WAITS:
                    print(f"the evaluation {name} waits: {code}: {message}")
                    return {"at": time.time() + WAIT_SECONDS}
                raise SettingsError(f"the scenario's model did not load in {waits} rounds: {code}: {message}") from exc
            if entry["started"] and exc.status == 404:
                print(f"the evaluation {name} is gone")
            elif not entry["started"] and exc.status in (400, 404):
                raise SettingsError(f"Reef does not evaluate the benchmark {benchmark!r}: {exc}") from exc
            else:
                raise
        if evaluation is not None:
            if not evaluation.ended:
                return {"done": name}
            if evaluation.state == "finished":
                return evaluation
            print(f"the evaluation {name} failed: {evaluation.error}")
        entry.update(tries=entry["tries"] + 1, started=False, first_wait=None)
    raise NoScoresError(f"{TRIES} evaluations of the version {entry['artifact']} gave no score")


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
