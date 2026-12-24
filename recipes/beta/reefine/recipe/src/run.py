#!/usr/bin/env python3
"""One round of the Reefine recipe: take the request that is next, or go on with the one that is under way.

A request is a report whose ``feedback`` says what the harness should do differently. The rounds answer the requests one
after another, oldest first, and each request goes through these steps:

1. File a training job of the built-in method ``reefine`` with the text of the request. The job starts from the harness
   that serves. The runs that the report references go with it as a trajectory set.
2. Once the job ended, run the health task with the harness that it made.
3. Once the health task passed, a person reads the harness and serves it. Only a harness that changes no part of
   ``review_parts`` is proposed, and then serves by itself. By default ``review_parts`` is ``all``: a report needs
   less authority than a change of the harness of every client, so no change serves by itself.

A round never waits for a job or an evaluation. It ends, and ``resume_when`` opens the next one when there is something
to do.

A request is over when no harness of it is proposed, or when Reef serves the one that is. Reef decides a round after
its scripts ended, so the round after a proposal reads the decision. When a person serves another harness before the
request is over, the request starts again from that one, so its answer never takes the person's change away.

What the script keeps in its state:

- ``progress``: ``through``, the sequence of the last report that it read, and ``request``, the request under way.
- ``reason`` and ``ended``: what this round did, and how the request ended in it, for the tests, which put both in the
  round's record.
"""

import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from reef_client import ReefClientError
from reef_client.recipe import Reef, Training

HEALTH_TASK = Path(__file__).resolve().parent / "health"
#: The health evaluations without a score after which a harness does not pass. A harness that does not start gives no
#: score, and so does a model that is away for a moment.
HEALTH_TRIES = 3
#: The seconds until the next round while the scenario loads the model that the harness runs on, and the most rounds in
#: a row that wait for it.
WAIT_SECONDS = 300.0
MAX_WAITS = 12
#: The ID of a report that can be a part of an action's key.
REPORT_ID = re.compile(r"[A-Za-z0-9._-]{1,90}")
#: The most characters of a text of another program in the reason of a round.
REASON_CHARACTERS = 1000

reef = Reef.from_env()
review_parts = reef.config["review_parts"]
if review_parts != "all" and not isinstance(review_parts, list):
    raise SystemExit(f"review_parts is all, or a list of the names of parts, not {review_parts!r}")
number = reef.round.round
serving = reef.round.serving_artifact
if serving is None:
    raise SystemExit("the scenario serves no harness to change")
progress: dict[str, Any] = reef.state.get("progress", {"through": 0, "request": None})


def save() -> None:
    """Write ``progress``."""
    reef.state.set("progress", progress)


def next_request() -> dict[str, Any] | None:
    """The oldest request after the cursor, or None. It moves the cursor past each report that it reads.

    It does not hold the text, which stays in the report alone (``file_job``). ``job`` counts the jobs of the request.
    ``start_from`` sets the rest.
    """
    oldest = time.time() - float(reef.config["first_request_age_s"]) if number == 0 else 0.0
    for row in reef.records(after_sequence=progress["through"], request_type="report"):
        progress["through"] = row["sequence"]
        report = row["agent_record_id"]
        if row["created_at"] < oldest:
            print(f"report {report} is older than this run")
            continue
        text = reef.record(report)["payload"].get("feedback")
        if not isinstance(text, str) or not text.strip():
            print(f"report {report} has no text")
            continue
        return {
            "report": report,
            # The name of the request in the keys: with the sequence of the report when a key cannot hold its ID. The
            # two forms start differently, so no ID of a report gives the name of another one.
            "name": f"request-{report}" if REPORT_ID.fullmatch(report) else f"sequence-{row['sequence']}",
            "references": bool(row["references"]),
            "job": 0,
        }
    return None


def start_from_serving(request: dict[str, Any]) -> None:
    """Begin the next job of ``request`` from the harness that serves, and forget what the last one gave.

    ``parent`` is the harness that the job starts from. ``health`` counts the health evaluations, and ``started`` says
    whether the last one is started. ``first_wait`` is the first of the rounds in a row that waited for the model, or
    None. ``result`` is None until the job has one (``ended``), and ``refused_in`` is the first round whose proposal of
    it Reef refused, or None.
    """
    request.update(
        job=request["job"] + 1,
        parent=serving,
        health=1,
        started=False,
        first_wait=None,
        result=None,
        refused_in=None,
    )


def is_over(request: Mapping[str, Any]) -> bool:
    """Whether an earlier round ended ``request``, and Reef serves its harness when that round proposed one."""
    result = request["result"]
    if result is None or result["round"] == number:
        return False
    if result["result"] != "served" or result["artifact"] == serving:
        return True
    return any(entry.round == result["round"] and entry.outcome == "served" for entry in reef.round.history)


def key_of(request: Mapping[str, Any]) -> str:
    """The key of the request's job. A client finds the job by it: the key ends with the ID of the report."""
    return request["name"] if request["job"] == 1 else f"again-{request['job']}-{request['name']}"


def ended(result: str, reason: str, training: Training | None = None) -> dict[str, Any]:
    """What this round makes of a request, and why. ``result`` is one of these:

    - ``served``: the harness is proposed to serve. Reef's decision of the round says whether it does.
    - ``waits``: a person must serve the harness.
    - ``unhealthy``: the health task failed.
    - ``no version``: the job failed or changed nothing.
    - ``refused``: Reef refused the request, which has no ``training``.
    """
    return {
        "round": number,
        "result": result,
        "reason": reason,
        "request_id": None if training is None else training.request_id,
        "artifact": None if training is None else training.artifact_id,
    }


def job_of(request: Mapping[str, Any]) -> Training:
    """The request's job. It is filed only when there is none, for the report of one may be deleted meanwhile."""
    key = key_of(request)
    try:
        return reef.training(key)
    except ReefClientError as exc:
        if exc.status != 404:
            raise
    file_job(request, key)
    return reef.training(key)


def file_job(request: Mapping[str, Any], key: str) -> None:
    """File the request's job, with the runs that the report references."""
    body: dict[str, Any] = {
        "key": key,
        "objective": "reefine",
        "text": reef.record(request["report"])["payload"]["feedback"],
        "train_from": request["parent"],
        "parameters": {"algorithm_options": {"trial_timeout_s": reef.config["trial_timeout_s"]}},
    }
    if request["references"]:
        runs = reef.register_set([request["report"]], key=key)
        if runs.trajectory_count:
            body["sets"] = [{"name": runs.name}]
    # Not reef.train: it takes no request without sets.
    reef.request("POST", "/train", body)


def health_of(request: dict[str, Any], artifact: str) -> dict[str, Any] | str | None:
    """How the health task went with ``artifact``: the condition of the next round for ``resume_when`` while there is no
    result, the text of what went wrong, or None when the harness passed."""
    while request["health"] <= HEALTH_TRIES:
        key = f"health-{request['health']}-{key_of(request)}"
        try:
            if request["started"]:
                evaluation = reef.evaluation(key)
            else:
                task = reef.register_tasks(key="health", directories=[HEALTH_TASK], title="Reefine health task")
                evaluation = reef.evaluate(key=key, artifact_id=artifact, model="active", benchmark=task)
                request["started"] = True
        except ReefClientError as exc:
            if exc.status != 409 or exc.code != "model_not_ready":
                raise
            # The number of the round counts, so a round that runs again counts once.
            if request["first_wait"] is None:
                request["first_wait"] = number
            if number - request["first_wait"] + 1 >= MAX_WAITS:
                return f"the model of the scenario did not load: {exc.message}"
            return {"at": time.time() + WAIT_SECONDS}
        request["first_wait"] = None
        if not evaluation.ended:
            return {"done": key}
        if evaluation.mean_score is not None:
            return None if evaluation.mean_score == 1.0 else f"it scored {evaluation.mean_score}"
        errors = [run["error"] for task in evaluation.tasks for run in task["rollouts"] if run["error"]]
        failure = errors[0] if errors else str(evaluation.error)
        print(f"the evaluation {key} gave no score: {failure}")
        request.update(health=request["health"] + 1, started=False)
    return f"it gave no score in {HEALTH_TRIES} evaluations: {failure}"


def reviewed_changes(parent: str, artifact: str) -> list[str]:
    """What ``artifact`` adds, changes or removes in the harness ``parent`` and a person must read: its files of the
    parts of ``review_parts``, and of the parts that Reef always reviews. With ``all``, that is every file, and the
    list is never empty."""
    before, tree = reef.artifact_tree(parent).files, reef.artifact_tree(artifact)
    changed = sorted(path for path in {*before, *tree.files} if before.get(path) != tree.files.get(path))
    if review_parts == "all":
        return changed or ["what it requires"]
    patterns = [
        re.compile("[^/]+".join(re.escape(text) for text in part["path"].split("{name}")))
        for name, part in tree.parts.items()
        if name in review_parts or part["review"]
    ]
    return [path for path in changed if any(pattern.fullmatch(path) for pattern in patterns)]


def job_result(request: dict[str, Any], training: Training) -> dict[str, Any]:
    """The end of ``request``, whose job ended as ``training``, or the condition of the next round. The harness of the
    job was made from the one that serves."""
    about = f"request {training.request_id}"
    if training.state == "failed":
        return ended("no version", f"{about}: the job failed: {str(training.error)[:REASON_CHARACTERS]}", training)
    artifact = training.artifact_id
    if artifact is None:
        summary = (training.metrics or {}).get("method_summary") or "the method left the harness as it was"
        return ended("no version", f"{about}: no new version: {str(summary)[:REASON_CHARACTERS]}", training)
    health = health_of(request, artifact)
    if isinstance(health, dict):
        return health
    if health is not None:
        failure = f"{about}: {artifact} does not serve, the health task failed: {health[:REASON_CHARACTERS]}"
        return ended("unhealthy", failure, training)
    files = reviewed_changes(serving, artifact)
    if files:
        page = f"/reef/harness/requests/{quote(training.request_id, safe='')}/page"
        return ended(
            "waits",
            f"{about}: {artifact} waits for a person, since it changes {', '.join(files)}. Read {page}, then set the "
            "artifact as served",
            training,
        )
    return ended("served", f"{about}: {artifact} passed the health task", training)


def advance(request: dict[str, Any]) -> dict[str, Any]:
    """Take ``request`` as far as this round can. Answer its end, or the condition of the next round."""
    try:
        training = job_of(request)
    except ReefClientError as exc:
        # 404: the report is deleted.
        if exc.status not in (400, 404):
            raise
        return ended("refused", f"report {request['report']}: Reef refused the request: {exc.message}")
    if not training.ended:
        return {"done": training.key}
    if training.artifact_id == serving:
        return ended("served", f"request {training.request_id}: a person serves {serving}", training)
    if request["parent"] != serving:
        return start_again(request)
    return job_result(request, training)


def start_again(request: dict[str, Any]) -> dict[str, Any]:
    """Answer ``request`` from the harness that a person serves since its last job began."""
    print(f"{serving} serves since the job {key_of(request)} began: the request starts again from it")
    start_from_serving(request)
    save()
    return advance(request)


def continued(request: dict[str, Any]) -> dict[str, Any]:
    """Go on with ``request``, which is not over (``advance``). A result that it has already comes from an attempt that
    then stopped, or from a round whose proposal Reef did not serve. It holds only for the harness that it was made
    from."""
    result = request["result"]
    if result is None:
        return advance(request)
    if serving == result["artifact"]:
        reason = f"request {result['request_id']}: a person serves {serving}"
        return {**result, "round": number, "result": "served", "reason": reason}
    if serving != request["parent"]:
        return start_again(request)
    return {**result, "round": number}


def proposed(request: dict[str, Any], result: dict[str, Any]) -> dict[str, Any] | None:
    """Propose the harness of ``result``, and return what became of it, or None when the next round must tell.

    Reef refuses a harness that changes a part which the scenario's own activation rule reviews. It compares with the
    harness that serves now, so a harness that a person served since this round opened can be the reason too. The next
    round sees which one serves: the request then starts again, or a second refusal says that a person must serve it.
    """
    try:
        reef.propose(result["artifact"])
    except ReefClientError as exc:
        if exc.status != 400:
            raise
        if request["refused_in"] in (None, number):
            request["refused_in"] = number
            return None
        return {**result, "result": "waits", "reason": f"{result['reason']}, and waits for a person: {exc.message}"}
    return result


request = progress["request"]
if request is not None and is_over(request):
    request = None
if request is None:
    request = progress["request"] = next_request()
    if request is not None:
        start_from_serving(request)
    # Before the job is filed: an attempt that runs again files the same one.
    save()

after = {"new_records": 1, "after_sequence": progress["through"], "request_type": "report"}
reason, end = "no request waits", {}
if request is not None:
    result = continued(request)
    end_of_request: dict[str, Any] | None = None
    if "round" not in result:
        after = result
    else:
        request["result"] = result
        end_of_request = proposed(request, result) if result["result"] == "served" else result
        if end_of_request is None or end_of_request["result"] == "served":
            # The next round reads which harness serves.
            after = {"at": time.time()}
    if end_of_request is None:
        reason = f"request {key_of(request)} is under way"
    else:
        request["result"] = end_of_request
        reason = end_of_request["reason"]
        end = {name: end_of_request[name] for name in ("result", "request_id", "artifact")}
        end["report"] = request["report"]
    save()
print(reason)
reef.state.update(reason=reason, ended=end)
reef.resume_when(**after)
