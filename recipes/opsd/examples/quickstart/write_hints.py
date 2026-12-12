"""Before training: a stronger model solves each task of the quickstart and writes a hint for it.

For each task the script asks the model at ``--url``, an OpenAI-compatible endpoint, to solve the task. When the
reply is correct, it asks the same model for reference notes on the task, with its own solution in the prompt.
The notes are the hint that ``client.py`` reports with each attempt at the task, and that the teacher of a failed
attempt reads. A task that the stronger model does not solve gets no hint.

A hint must say how to work, and must not give the result. The script keeps a hint that has 20 to ``--max-words``
words, holds no code block, and holds neither the task's answer nor a line of the solution. Else it asks again, at
most ``--tries`` times. ``--workers`` tasks run at the same time.

    python recipes/opsd/examples/quickstart/write_hints.py --url http://127.0.0.1:8000 --model <name> \
        --out work/hints.json

``--api-key-env`` names the environment variable that holds the endpoint's key, when it needs one.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tasks import make_tasks, score

NOTES_PROMPT = """You solved the task below. A less experienced colleague will now work on tasks of the same kind \
without seeing your solution. Write reference notes for them.

Task:
<task>
{question}
</task>

Your solution:
<solution>
{solution}
</solution>

Write the notes as plain prose and numbered points, at most {max_words} words. Cover what the task requires, \
including the parts that are easy to miss; the approach in order, and why; the mistakes that are easy to make; and \
what to check before the final answer.

Rules: describe the steps in words. Do not write the numbers of your calculation, the final answer, code or code \
blocks. Do not refer to your solution or to these instructions; the notes must stand alone. Output only the notes."""
#: The end of a model's thinking block. Some chat templates open the block in the prompt, so a reply can hold the
#: end without the start.
THINKING_END = "</think>"


def hint_problem(hint: str, answer: int, solution: str, max_words: int) -> str | None:
    """Why ``hint`` cannot be a hint of the task, or None when it can.

    ``too_short`` and ``too_long`` count words; ``code_block`` is a fenced block; ``answer`` is the task's answer as
    a number of its own; ``solution_line`` is a line of ``solution`` of 25 or more characters, with every run of
    white space as one space.
    """
    words = len(hint.split())
    if words < 20:
        return "too_short"
    if words > max_words:
        return "too_long"
    if "```" in hint:
        return "code_block"
    if re.search(rf"(?<!\d){answer}(?!\d)", hint.replace(",", "")):
        return "answer"
    flat = " ".join(hint.split())
    lines = (" ".join(line.split()) for line in solution.splitlines())
    if any(len(line) >= 25 and line in flat for line in lines):
        return "solution_line"
    return None


def chat(url: str, model: str, prompt: str, api_key: str | None, max_tokens: int) -> str:
    """One reply of the model at ``url`` to ``prompt``, without its thinking."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)["choices"][0]["message"]["content"] or ""
    return reply.rsplit(THINKING_END, 1)[-1].strip()


def write_hint(task: dict, arguments: argparse.Namespace, api_key: str | None) -> tuple[str | None, list[str]]:
    """The hint of ``task``, or None, and the reason of each refused try."""
    refused: list[str] = []
    for _ in range(arguments.tries):
        # 1. The stronger model solves the task. A wrong solution gives no hint.
        solution = chat(arguments.url, arguments.model, task["question"], api_key, arguments.max_tokens)
        if score(solution, task["answer"]) < 1.0:
            refused.append("not_solved")
            continue
        # 2. The same model writes the notes from the task and its own solution.
        prompt = NOTES_PROMPT.format(question=task["question"], solution=solution, max_words=arguments.max_words)
        hint = chat(arguments.url, arguments.model, prompt, api_key, arguments.max_tokens)
        # 3. The notes become the hint when they pass every check.
        problem = hint_problem(hint, task["answer"], solution, arguments.max_words)
        if problem is None:
            return hint, refused
        refused.append(problem)
    return None, refused


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="The base URL of the stronger model's endpoint.")
    parser.add_argument("--model", required=True, help="The model name that the endpoint serves.")
    parser.add_argument("--out", type=Path, default=Path("work/hints.json"), help="The hint file to write.")
    parser.add_argument("--tasks", type=int, default=64, help="The number of tasks, as client.py uses.")
    parser.add_argument("--seed", type=int, default=0, help="The seed of the tasks, as client.py uses.")
    parser.add_argument("--max-words", type=int, default=200, help="The most words of a hint.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="The most tokens of one reply.")
    parser.add_argument("--tries", type=int, default=3, help="The most tries for one task.")
    parser.add_argument("--workers", type=int, default=8, help="The tasks that run at the same time.")
    parser.add_argument("--api-key-env", default="", help="The environment variable of the endpoint's key.")
    arguments = parser.parse_args()
    api_key = os.environ.get(arguments.api_key_env) if arguments.api_key_env else None

    tasks = make_tasks(arguments.tasks, arguments.seed)
    with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
        results = list(pool.map(lambda task: write_hint(task, arguments, api_key), tasks))
    hints: dict[str, str] = {}
    for task, (hint, refused) in zip(tasks, results, strict=True):
        if hint is not None:
            hints[task["name"]] = hint
        print(f"{task['name']}: {'hint' if hint is not None else 'no hint'}; refused tries: {refused}")
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(hints, indent=2) + "\n", encoding="utf-8")
    print(f"{len(hints)} of {arguments.tasks} tasks have a hint: {arguments.out}")


if __name__ == "__main__":
    main()
