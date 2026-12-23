"""The Chemistry task of SDPO's generalization sweep: its split, its prompts, its scorer and the Reef calls.

Everything here is the pinned reference's (lasgroup/SDPO at ``7c457fc1b1f6``),
which the task image clones:

- ``datasets/sciknoweval/chemistry/{train,test}.json`` are JSON lines. Each row
  carries the system prompt the authors fix (answer inside ``<answer>`` tags,
  the letter alone), the question with its four options, and the answer letter.
  The split is theirs: 1890 training and 210 test questions.
- ``verl/utils/reward_score/feedback/mcq.py`` scores a response by the letter
  between its last ``<answer>`` tags, compared with the answer letter.
- The sampling windows and decoding are ``verl/trainer/config/user.yaml``'s:
  training samples at temperature 1, evaluation at temperature 0.6 with top-p
  0.95, both with the chat template's thinking switch off.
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
from pathlib import Path
from typing import Any

from reef_client import ReefClient

#: The reference checkout the container image clones at its pin.
DATA_DIR = Path(os.environ.get("SDPO_DATA_DIR", "/opt/sdpo-reference/datasets/sciknoweval/chemistry"))
MODEL = "reef"  # the model name the requests carry; Reef's SGLang serves it
#: ``user.yaml``: the response window, and the decoding of each phase.
MAX_RESPONSE_TOKENS = int(os.environ.get("SDPO_MAX_RESPONSE_TOKENS", "8192"))
TRAIN_TEMPERATURE = 1.0
EVAL_TEMPERATURE = 0.6
EVAL_TOP_P = 0.95

SERVICE_URL = os.environ.get("REEF_SERVICE_URL", "http://host.docker.internal:28902").rstrip("/")
TOKEN = os.environ.get("REEF_TOKEN", "reef-local")
SCENARIO = os.environ.get("REEF_SCENARIO", "sdpo-chemistry")


def load_split(split: str) -> list[dict[str, Any]]:
    """The reference's ``train`` or ``test`` split as plain dicts, in file order."""
    path = DATA_DIR / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; the image clones the reference at its pin")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """The request the reference builds for one question: its fixed system prompt, then the question."""
    return [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}]


def extract_answer(text: str) -> str:
    """The letter the reference's ``mcq.extract_xml_answer`` reads: the last ``<answer>`` block, stripped."""
    answer = text.split("<answer>")[-1]
    return answer.split("</answer>")[0].strip()


def is_correct(text: str, answer: str) -> bool:
    """The reference's reward: the extracted letter equals the answer letter."""
    return extract_answer(text) == answer


def question_schedule(count: int, epochs: int, per_step: int, seed: int) -> list[list[int]]:
    """Training question indices per step: each epoch a fresh shuffle, chunked into steps.

    ``data.shuffle`` is on in the reference and its trainer runs whole epochs,
    so steps run across the epoch boundary and only the final partial step is
    dropped.
    """
    generator = random.Random(seed)
    order: list[int] = []
    for _ in range(epochs):
        epoch = list(range(count))
        generator.shuffle(epoch)
        order.extend(epoch)
    steps = len(order) // per_step
    return [order[index * per_step : (index + 1) * per_step] for index in range(steps)]


def make_client(timeout_s: float = 3600.0) -> ReefClient:
    return ReefClient(SERVICE_URL, token=TOKEN, timeout_s=timeout_s)


def sample(client: ReefClient, row: dict[str, Any]) -> tuple[str, str]:
    """One recorded training sample: its text and the receipt a report grades."""
    response, receipt = client.inference_with_record(
        SCENARIO,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": messages(row),
            "temperature": TRAIN_TEMPERATURE,
            "top_p": 1.0,
            "max_tokens": MAX_RESPONSE_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return response["choices"][0]["message"]["content"], receipt


def sample_grid(
    client: ReefClient, rows: Sequence[dict[str, Any]], rollouts: int, *, concurrency: int
) -> list[list[tuple[str, str]]]:
    """Every question of a step sampled ``rollouts`` times, as one pool of ``concurrency`` recorded requests.

    The result is in (group, rollout) order: one list of samples per question.
    """
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(lambda row: sample(client, row), [row for row in rows for _ in range(rollouts)]))
    return [samples[index * rollouts : (index + 1) * rollouts] for index in range(len(rows))]


def evaluation_sample(client: ReefClient, row: dict[str, Any]) -> bool:
    """One unreported sample of a question at the evaluation decoding, scored.

    Reef's chat capture serves one choice per request, so avg@n is n of these.
    """
    response = client.inference(
        SCENARIO,
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": messages(row),
            "temperature": EVAL_TEMPERATURE,
            "top_p": EVAL_TOP_P,
            "max_tokens": MAX_RESPONSE_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return is_correct(response["choices"][0]["message"]["content"], row["answer"])


def evaluate(client: ReefClient, rows: Sequence[dict[str, Any]], *, n: int, concurrency: int) -> dict[str, Any]:
    """avg@n over the test split: every question sampled ``n`` times, the fraction correct over all samples.

    The samples are never reported, so an evaluation never becomes training
    data. The ``n`` samples of every question share one pool of
    ``concurrency`` requests.
    """
    started = time.time()
    samples = [row for row in rows for _ in range(n)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        correct = list(pool.map(lambda row: evaluation_sample(client, row), samples))
    return {
        "avg_at_n": sum(correct) / len(correct),
        "n": n,
        "questions": len(rows),
        "elapsed_s": round(time.time() - started, 1),
    }


def read_scenario(path: str) -> dict[str, Any] | None:
    """The answer of the scenario's route ``path``; ``None`` while the service is busy.

    ``RuntimeError`` when the service is gone or refuses the request: waiting cannot help.
    """
    request = urllib.request.Request(
        f"{SERVICE_URL}/reef/scenarios/{SCENARIO}/{path}", headers={"Authorization": f"Bearer {TOKEN}"}
    )
    gone = f"the Reef service at {SERVICE_URL} is gone or rejects scenario {SCENARIO}"
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 503:
            return None  # Reef cannot read its state now; try again
        raise RuntimeError(gone) from error  # answered and rejected: not our deployment
    except urllib.error.URLError as error:
        if isinstance(error.reason, (ConnectionRefusedError, socket.gaierror)):
            raise RuntimeError(gone) from error  # refused, or the container cannot name the host
        return None  # stalled behind a train step; try again
    except TimeoutError:
        return None


def serving_status() -> dict[str, Any] | None:
    """What the scenario serves: its ``artifact_id`` and ``state``; ``None`` while the service is busy."""
    return read_scenario("inference/status")


def check_recipe_run() -> None:
    """``RuntimeError`` when no recipe run trains the scenario, or when a job of the run failed: the step's artifact
    never comes."""
    listed = read_scenario("recipe-runs")
    if listed is None:
        return
    running = [run for run in listed["runs"] if run["state"] == "running"]
    if not running:
        raise RuntimeError(f"no recipe run trains {SCENARIO}")
    run = read_scenario(f"recipe-runs/{running[0]['run_id']}")
    for played in [] if run is None else run["rounds"]:
        training = played["training"]
        if training is not None and training["state"] == "failed":
            raise RuntimeError(f"training failed: {training['error']}")


def wait_for_artifact(previous: str | None, timeout_s: float) -> str:
    """Block until the scenario serves another artifact than ``previous``; return its ID.

    ``None`` as ``previous`` waits for the first artifact. The recipe serves the artifact of each training step.
    ``RuntimeError`` when the recipe no longer runs or its training failed.
    """
    deadline = time.time() + timeout_s
    while True:
        status = serving_status()
        if status is not None and status["state"] == "ready" and status["artifact_id"] != previous:
            return status["artifact_id"]
        if time.time() > deadline:
            raise TimeoutError(f"no artifact after {previous} serves within {timeout_s:.0f}s (seen: {status})")
        if previous is not None:
            check_recipe_run()
        time.sleep(5.0)
