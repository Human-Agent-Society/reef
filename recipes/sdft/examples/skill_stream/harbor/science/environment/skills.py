"""The two skills of the stream: the reference datasets, their scorers, and the Reef calls.

Shared by the agent container (``stage.py`` drives a stage's training stream)
and the judge container (``score.py`` scores the served model on every
submission). Everything mirrors the reference implementation
(idanshen/Self-Distillation at ``d77573212fa0``): ``main.py`` builds the
prompts and picks the demonstrations, ``eval_science.py`` and
``eval_tooluse.py`` score the test splits.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from reef_client import ReefClient, ReefClientError

TASKS = ("tooluse", "science")
MODEL = "reef"  # the model name the requests carry; Reef's SGLang serves it
#: The reference's evaluation windows (``eval_tooluse.py``, ``eval_science.py``), greedy.
EVAL_MAX_TOKENS = {"tooluse": 1024, "science": 2048}
#: The reference checkout the container images clone at its pin.
DATA_DIR = Path(os.environ.get("SDFT_DATA_DIR", "/opt/self-distillation/data"))

SERVICE_URL = os.environ.get("REEF_SERVICE_URL", "http://host.docker.internal:28902")
TOKEN = os.environ.get("REEF_TOKEN", "reef-local")
SCENARIO = os.environ.get("REEF_SCENARIO", "sdft-skills")


def load_split(task: str, split: str) -> list[dict[str, Any]]:
    """The reference's ``train_data`` or ``eval_data`` split of a task as plain dicts."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; the stream's tasks are {', '.join(TASKS)}")
    from datasets import load_from_disk

    path = DATA_DIR / f"{task}_data" / f"{split}_data"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; the image clones the reference at its pin")
    return [dict(row) for row in load_from_disk(str(path))]


def training_examples(task: str) -> list[tuple[list[dict[str, str]], str]]:
    """``(messages, demonstration)`` per training prompt.

    Science Q&A carries a system message with the answer format and GPT-4o's
    response; Tool Use is a single user message (the tool documentation and
    the request, in the ReAct format) with the dataset's golden response.
    """
    rows = load_split(task, "train")
    if task == "science":
        return [(list(row["messages"]), str(row["output_text"])) for row in rows]
    return [([{"role": "user", "content": row["prompt"]}], "\n".join(row["golden_response"])) for row in rows]


def test_examples(task: str) -> list[tuple[list[dict[str, str]], Any]]:
    """``(messages, gold)`` per test prompt: a letter for Science Q&A, the API call list for Tool Use."""
    rows = load_split(task, "eval")
    if task == "science":
        return [(list(row["prompt"]), row["answer"]) for row in rows]
    return [([{"role": "user", "content": row["prompt"]}], row["golden_answer"]) for row in rows]


def extract_answer(text: str) -> str:
    """The Science Q&A rule: the text inside the last ``<answer>`` tag, stripped."""
    answer = text.split("<answer>")[-1]
    return answer.split("</answer>")[0].strip()


def tool_call(text: str) -> tuple[Counter[str], dict[str, Any]]:
    """The Tool Use rule's reading of a response: the actions named and the merged action inputs."""
    actions = Counter(re.findall(r"Action:\s*(\w+)", text))
    inputs: dict[str, Any] = {}
    for block in re.findall(r"Action Input:\s*({.*?})", text, re.DOTALL):
        try:
            inputs.update(json.loads(block))
        except json.JSONDecodeError:
            continue
    return actions, inputs


def is_correct(task: str, response: str, gold: Any) -> bool:
    """The reference scorer's verdict for one test prompt."""
    if task == "science":
        return extract_answer(response) == gold
    actions, inputs = tool_call(response)
    gold_actions = Counter(item["Action"] for item in gold)
    gold_inputs: dict[str, Any] = {}
    for item in gold:
        try:
            gold_inputs.update(json.loads(item["Action_Input"]))
        except (json.JSONDecodeError, TypeError):
            continue
    return actions == gold_actions and inputs == gold_inputs


def wave_schedule(count: int, epochs: int, prompts_per_step: int, seed: int) -> list[list[int]]:
    """The training order: each epoch a fresh shuffle, cut into steps of ``prompts_per_step`` prompts.

    Steps run across the epoch boundary so every step has the same size (the
    recipe batches exactly that many reports); the prompts left at the very
    end that do not fill a step are dropped.
    """
    generator = random.Random(seed)
    order: list[int] = []
    for _ in range(epochs):
        epoch = list(range(count))
        generator.shuffle(epoch)
        order.extend(epoch)
    return [
        order[start : start + prompts_per_step]
        for start in range(0, len(order) - prompts_per_step + 1, prompts_per_step)
    ]


def make_client(timeout_s: float = 1800.0) -> ReefClient:
    return ReefClient(SERVICE_URL, token=TOKEN, timeout_s=timeout_s)


#: Retries and exponential backoff base for a single inference call that hits a transient HTTP or connection error.
ASK_ATTEMPTS = 4
ASK_RETRY_BASE_S = 1.0
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def is_transient_error(error: BaseException) -> bool:
    """Whether ``error`` is a transient HTTP or connection failure worth retrying."""
    if isinstance(error, ReefClientError):
        return error.status in TRANSIENT_HTTP_STATUSES
    return isinstance(error, (OSError, http.client.HTTPException))


def ask(
    client: ReefClient, messages: Sequence[dict[str, str]], *, temperature: float, max_tokens: int
) -> tuple[str, str, int]:
    """One chat completion through Reef: the text, its receipt, and its completion token count.

    Retries transient HTTP and connection errors with exponential backoff before raising.
    """
    payload = {"model": MODEL, "messages": list(messages), "max_tokens": max_tokens, "temperature": temperature}
    attempt = 0
    while True:
        try:
            response, agent_record_id = client.inference_with_record(SCENARIO, "/v1/chat/completions", payload)
            return (
                response["choices"][0]["message"]["content"],
                agent_record_id,
                int(response["usage"]["completion_tokens"]),
            )
        except (ReefClientError, OSError, http.client.HTTPException) as error:
            if attempt + 1 >= ASK_ATTEMPTS or not is_transient_error(error):
                raise
            time.sleep(ASK_RETRY_BASE_S * (2**attempt))
            attempt += 1


def ask_all(
    client: ReefClient,
    prompts: Sequence[Sequence[dict[str, str]]],
    *,
    temperature: float,
    max_tokens: int,
    concurrency: int,
) -> list[tuple[str, str, int]]:
    """``ask`` for every prompt at once, results in prompt order."""
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(
            pool.map(lambda messages: ask(client, messages, temperature=temperature, max_tokens=max_tokens), prompts)
        )


def evaluate(client: ReefClient, task: str, *, concurrency: int = 64) -> dict[str, Any]:
    """Accuracy of the served model on a task's test split, decoded greedily as the reference does."""
    examples = test_examples(task)
    started = time.time()
    outputs = ask_all(
        client,
        [messages for messages, _ in examples],
        temperature=0.0,
        max_tokens=EVAL_MAX_TOKENS[task],
        concurrency=concurrency,
    )
    correct = sum(1 for (_, gold), (text, _, _) in zip(examples, outputs, strict=True) if is_correct(task, text, gold))
    return {
        "task": task,
        "accuracy": correct / len(examples),
        "num_correct": correct,
        "num_total": len(examples),
        "mean_completion_tokens": sum(tokens for _, _, tokens in outputs) / len(outputs),
        "elapsed_s": time.time() - started,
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


def wait_for_artifact(previous: str | None, timeout_s: float) -> str:
    """Block until the scenario serves another artifact than ``previous``; return its ID.

    ``None`` as ``previous`` waits for the first artifact. The recipe serves the artifact of each training step.
    The harness on the host ends the stage when the recipe no longer runs or its training failed.
    """
    deadline = time.time() + timeout_s
    while True:
        status = serving_status()
        if status is not None and status["state"] == "ready" and status["artifact_id"] != previous:
            return status["artifact_id"]
        if time.time() > deadline:
            raise TimeoutError(f"no artifact after {previous} serves within {timeout_s:.0f}s (seen: {status})")
        time.sleep(5.0)
