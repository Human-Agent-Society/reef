"""The stage's Reef calls: the training order, the recorded training samples, the evaluation and the wait.

The sampling window and the decoding are the pinned reference's
(lasgroup/SDPO at ``7c457fc1b1f6``, ``verl/trainer/config/user.yaml``):
training samples at temperature 1, evaluation at temperature 0.6 with top-p
0.95, both with the chat template's thinking switch off. ``tasks.py`` holds
the task's split, prompts and scorer.
"""

from __future__ import annotations

import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import tasks
from reef_client import ReefClient

MODEL = "reef"  # the model name the requests carry; Reef's SGLang serves it
#: ``user.yaml``: the response window, and the decoding of each phase.
MAX_RESPONSE_TOKENS = int(os.environ.get("SDPO_MAX_RESPONSE_TOKENS", "8192"))
TRAIN_TEMPERATURE = 1.0
EVAL_TEMPERATURE = 0.6
EVAL_TOP_P = 0.95

SERVICE_URL = os.environ.get("REEF_SERVICE_URL", "http://host.docker.internal:28902").rstrip("/")
TOKEN = os.environ.get("REEF_TOKEN", "reef-local")
SCENARIO = os.environ.get("REEF_SCENARIO", f"sdpo-{tasks.TASK}")


def question_schedule(count: int, epochs: int, per_step: int, seed: int) -> list[list[int]]:
    """Training question indices per step: each epoch a fresh shuffle, cut into steps of ``per_step``.

    The reference's dataloader shuffles every epoch (``data.shuffle``) and drops each epoch's last partial step
    (``drop_last=True``), so a step never crosses an epoch and holds no question twice. Its shuffle is torch's; this
    one is ``random.Random(seed)``'s, so the orders differ but follow the same rule.
    """
    generator = random.Random(seed)
    steps: list[list[int]] = []
    for _ in range(epochs):
        epoch = list(range(count))
        generator.shuffle(epoch)
        steps.extend(epoch[index * per_step : (index + 1) * per_step] for index in range(count // per_step))
    return steps


def make_client(timeout_s: float = 3600.0) -> ReefClient:
    return ReefClient(SERVICE_URL, token=TOKEN, timeout_s=timeout_s)


def sample(client: ReefClient, question: tasks.Question) -> tuple[str, str]:
    """One recorded training sample: its text and the receipt a report grades."""
    response, receipt = client.inference_with_record(
        SCENARIO,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": question.messages(),
            "temperature": TRAIN_TEMPERATURE,
            "top_p": 1.0,
            "max_tokens": MAX_RESPONSE_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
            # The recorded call keeps the sampled token IDs and their log-probabilities, which the sample trains.
            "logprobs": True,
            "return_token_ids": True,
        },
    )
    return response["choices"][0]["message"]["content"], receipt


def sample_grid(
    client: ReefClient, questions: Sequence[tasks.Question], rollouts: int, *, concurrency: int
) -> list[list[tuple[str, str]]]:
    """Every question of a step sampled ``rollouts`` times, as one pool of ``concurrency`` recorded requests.

    The result is in (group, rollout) order: one list of samples per question.
    """
    requests = [question for question in questions for _ in range(rollouts)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(lambda question: sample(client, question), requests))
    return [samples[index * rollouts : (index + 1) * rollouts] for index in range(len(questions))]


def evaluation_score(client: ReefClient, question: tasks.Question) -> float:
    """The score of one unreported sample of ``question`` at the evaluation decoding.

    Reef's chat capture serves one choice per request, so avg@n is n of these.
    """
    response = client.inference(
        SCENARIO,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": question.messages(),
            "temperature": EVAL_TEMPERATURE,
            "top_p": EVAL_TOP_P,
            "max_tokens": MAX_RESPONSE_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return question.score(response["choices"][0]["message"]["content"])


def evaluate(
    client: ReefClient, questions: Sequence[tasks.Question], *, n: int, concurrency: int
) -> dict[str, float | int]:
    """avg@n over the test split: every question sampled ``n`` times, the mean score over all samples.

    The samples are never reported, so an evaluation never becomes training
    data. The ``n`` samples of every question share one pool of
    ``concurrency`` requests.
    """
    started = time.time()
    requests = [question for question in questions for _ in range(n)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        scores = list(pool.map(lambda question: evaluation_score(client, question), requests))
    return {
        "avg_at_n": sum(scores) / len(scores),
        "n": n,
        "questions": len(questions),
        "elapsed_s": round(time.time() - started, 1),
    }


def training_status() -> tuple[int, str | None] | None:
    """The scenario's finished jobs, once its engines serve its active artifact, and the error of its last job.

    ``None`` while the service is busy or the engines still load the active artifact, and ``(0, None)`` before the
    scenario exists. Each step is one job, and a job writes several commits (its submission, its checkpoint and its
    end), so the commit number is no step count. A checkpoint becomes the active artifact when it is committed, and
    the engines load it after that. Until they serve it, a request runs on the weights before, or gets 503 while the
    engines load. A job that fails also counts as finished, but it publishes no weights: the error is its error
    (``last_training_commit.metrics.training_job``), and ``None`` when the last job finished. Raise
    ``RuntimeError`` when the service is gone or rejects the scenario: waiting cannot help.
    """
    request = urllib.request.Request(f"{SERVICE_URL}/reef/status", headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"the Reef service at {SERVICE_URL} rejects scenario {SCENARIO}: {error}") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, (ConnectionRefusedError, socket.gaierror)):
            # Refused, or the container cannot name the host.
            raise RuntimeError(f"the Reef service at {SERVICE_URL} is gone: {error.reason}") from error
        return None  # stalled behind a train step; try again
    except TimeoutError:
        return None
    scenario = payload["scenarios"].get(SCENARIO)
    if scenario is None:
        return 0, None
    if scenario["served_artifact_id"] != scenario["artifacts"]["weights"]["active"]:
        return None  # the engines still load the active artifact; try again
    last_commit = scenario.get("last_training_commit") or {}
    job = (last_commit.get("metrics") or {}).get("training_job") or {}
    failed_job_error = (job.get("error") or "the training job failed") if job.get("event") == "failed" else None
    return int(scenario["finished_jobs"]), failed_job_error


def wait_for_training(expected: int, timeout_s: float) -> int:
    """Block until ``expected`` training steps finished and the engines serve the last one; return the count seen.

    For a step (``expected`` above 0), raise ``RuntimeError`` when the step's job failed: the step did not train.
    """
    deadline = time.time() + timeout_s
    while True:
        status = training_status()
        if status is not None and status[0] >= expected:
            finished_jobs, failed_job_error = status
            if expected > 0 and failed_job_error is not None:
                raise RuntimeError(f"training job {expected} of scenario {SCENARIO} failed: {failed_job_error}")
            return finished_jobs
        if time.time() > deadline:
            raise TimeoutError(f"training step {expected} did not serve within {timeout_s:.0f}s (seen: {status})")
        time.sleep(5.0)
