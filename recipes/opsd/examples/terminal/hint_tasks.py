"""The hints of OPSD on terminal tasks: the hinter solves each task, then writes a hint from its attempt.

Run it before any training, against the engines that ``serve_hinter.sh`` beside this file starts, or any other
OpenAI-compatible endpoints of a stronger model:

    python recipes/opsd/examples/terminal/hint_tasks.py --tasks-root <task directories> \\
        --task-list <names, one a line> --hinter-url http://127.0.0.1:30100 http://127.0.0.1:30101 \\
        --work-dir <directory> --out <hints.json>

For each task of ``--task-list``:

1. The hinter attempts the task with mini-swe-agent (``mini_agent.py``), as the student does in ``run.py``: no hint,
   the task's own tests score the attempt. It tries up to ``--attempts`` times and stops at the first attempt that
   solves the task with every reply complete.
2. The hinter reads the task text and that attempt (its reasoning, its commands, what the terminal printed) and
   writes a hint. It writes two candidates, then two more, and the first that passes ``hint_problem`` is the hint.

A task that the hinter does not solve, or whose candidates all fail the check, gets no hint, and ``run.py`` leaves
it out. ``--out`` is the JSON object from task name to hint that ``run.py --hints`` reads. Reef records none of
these calls, and no training job reads the hinter: a hint reaches a job only as the metadata of a failed attempt.

``--exclude`` names a file of task names that must get no hint, such as the tasks of an evaluation. The script
refuses a ``--task-list`` that holds one of them.

The script writes one line for each task to ``<work-dir>/hint_tasks.jsonl``, and a second run skips the tasks that
have a line. It needs Docker for the task containers and the ``mini-swe-agent`` package.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

from reef.harness.harbor.rollouts import RolloutTurn, TaskRollout, TaskRolloutRunner

#: What the hinter reads to write a hint: the task text and its own solved attempt.
WRITE_PROMPT = """You solved the terminal task below. A less experienced engineer will now work on the same task \
from scratch, in a fresh container, without seeing your session. Write reference notes for them.

Task description:
<task>
{instruction}
</task>

Your session (your reasoning, your commands and what the terminal printed):
<session>
{session}
</session>

Write the notes as plain prose and numbered points, at most {max_words} words; shorter is fine when the task is \
simple. Cover:
1. what the task really requires, including format requirements that are easy to miss;
2. the approach in order: what to do at each stage and why;
3. the mistakes that are easy to make on this task and how to avoid them;
4. what to verify before declaring the task complete, item by item.

Rules: describe actions in words. Do not write shell command lines, code or code blocks, and do not write out the \
literal content of any file that has to be created; name the tools to use and the properties the result must have \
instead. Do not refer to your session or to these instructions; the notes must stand alone. Output only the notes."""
#: The sampling of every hinter call, an attempt's and a hint's: the sampling of the student's attempts in serve.yaml.
SAMPLING: Mapping[str, object] = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
#: The fewest words of a hint.
MIN_WORDS = 40
#: A line of the attempt's commands or of the task's solution counts as copied from this many characters.
COPIED_LINE_CHARS = 25
#: The characters of one terminal output that the hinter reads back: the first half and the last half of them.
OUTPUT_CHARS = 1200


def flat(text: str) -> str:
    """``text`` with every run of white space as one space."""
    return re.sub(r"\s+", " ", text).strip()


def reply_of(turn: RolloutTurn) -> tuple[Mapping[str, object], str]:
    """The assistant message of the turn's response and the reason the reply ended."""
    choices = turn.response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    message = choice.get("message")
    return (message if isinstance(message, Mapping) else {}), str(choice.get("finish_reason") or "")


def command_of(message: Mapping[str, object]) -> str | None:
    """The command of the message's first tool call, or None when the message calls no tool with a command."""
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else ():
        function = call.get("function") if isinstance(call, Mapping) else None
        arguments = function.get("arguments") if isinstance(function, Mapping) else None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                continue
        if isinstance(arguments, Mapping) and isinstance(arguments.get("command"), str):
            return arguments["command"]
    return None


def observation_of(turns: Sequence[RolloutTurn], index: int) -> str | None:
    """What the agent got back for the command of turn ``index``: the last message of the next call, or None when
    the attempt ends at this turn. mini-swe-agent answers a command with a JSON object of its exit code and output."""
    if index + 1 >= len(turns):
        return None
    messages = turns[index + 1].request.get("messages")
    last = messages[-1] if isinstance(messages, list) and messages and isinstance(messages[-1], Mapping) else {}
    raw = str(last.get("content") or "")
    if last.get("role") != "tool":
        return raw
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(result, Mapping):
        return raw
    body = result.get("output")
    if body is None:
        body = f"{result.get('output_head') or ''}\n[...]\n{result.get('output_tail') or ''}"
    error = f"\n{result['exception_info']}" if result.get("exception_info") else ""
    return f"(exit code {result.get('returncode')})\n{body}{error}"


def session_of(turns: Sequence[RolloutTurn]) -> tuple[str, list[str]]:
    """The attempt as the text that the hinter reads back, and the lines of its commands."""
    parts: list[str] = []
    commands: list[str] = []
    for index, turn in enumerate(turns):
        message, _ = reply_of(turn)
        command = command_of(message)
        if command:
            commands.extend(command.split("\n"))
        output = observation_of(turns, index)
        output = "(the session ends here)" if output is None else re.sub(r"\n{3,}", "\n\n", output).strip()
        if len(output) > OUTPUT_CHARS:
            output = f"{output[: OUTPUT_CHARS // 2]}\n[...]\n{output[-OUTPUT_CHARS // 2 :]}"
        thinking = str(message.get("reasoning_content") or "").strip()
        said = str(message.get("content") or "").strip()
        parts.append(
            f"--- step {index + 1} ---\n[reasoning]\n{thinking}\n[said]\n{said or '(nothing)'}\n"
            f"[command]\n{command or '(none)'}\n[result]\n{output}"
        )
    return "\n\n".join(parts), commands


def copied_lines(task_path: Path, commands: Sequence[str]) -> set[str]:
    """The lines that a hint must not hold: the attempt's commands and the lines of the task's solution, if it has
    one. A short line is no evidence of a copy and is left out."""
    lines = list(commands)
    solution = task_path / "solution" / "solve.sh"
    if solution.is_file():
        lines.extend(solution.read_text(encoding="utf-8", errors="replace").split("\n"))
    return {flat(line) for line in lines if len(flat(line)) >= COPIED_LINE_CHARS}


def hint_problem(hint: str, copied: set[str], max_words: int) -> str | None:
    """None when the hint may reach a teacher, else why not. A hint describes what to do and hands over no
    solution: it is prose of ``MIN_WORDS`` to ``max_words`` words, with no code block and no line of ``copied``."""
    words = len(hint.split())
    if words < MIN_WORDS:
        return "too_short"
    if words > max_words:
        return "too_long"
    if "```" in hint:
        return "code_block"
    text = flat(hint)
    if any(line in text for line in copied):
        return "command_line"
    return None


def answer_of(message: Mapping[str, object]) -> str | None:
    """The reply's text after its thinking; None when the thinking never closed, so the reply holds no answer."""
    text = str(message.get("content") or "")
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip() or None
    if message.get("reasoning_content") is None and text.lstrip().startswith("<think>"):
        return None
    return text.strip() or None


def chat(url: str, model: str, prompt: str, candidates: int, max_tokens: int) -> list[tuple[str | None, str]]:
    """Ask the engine at ``url`` for ``candidates`` replies to ``prompt``: each reply's answer and why it ended."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "n": candidates,
        "max_tokens": max_tokens,
        **SAMPLING,
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        answer = json.load(response)
    return [(answer_of(choice["message"]), str(choice.get("finish_reason") or "")) for choice in answer["choices"]]


def served_model(url: str) -> str:
    """The name of the model that the engine at ``url`` serves."""
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=60) as response:
        return str(json.load(response)["data"][0]["id"])


def is_solved(rollout: TaskRollout, threshold: float) -> bool:
    """Whether the attempt solved its task with every reply complete: a reply cut at its token limit is no reply
    to write a hint from."""
    if rollout.reward is None or rollout.reward < threshold or not rollout.turns:
        return False
    return all(reply_of(turn)[1] != "length" for turn in rollout.turns)


def checked_task_names(task_list: Path, exclude: Path | None) -> list[str]:
    """The task names of ``task_list``; ``SystemExit`` when one of them is in ``exclude``."""
    names = [line.strip() for line in task_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if exclude is not None:
        excluded = {line.strip() for line in exclude.read_text(encoding="utf-8").splitlines() if line.strip()}
        shared = sorted(excluded.intersection(names))
        if shared:
            raise SystemExit(f"--task-list holds {len(shared)} tasks of --exclude, such as {shared[0]}")
    return list(dict.fromkeys(names))


async def hint_task(
    name: str, url: str, runner: TaskRolloutRunner, model: str, arguments: argparse.Namespace
) -> dict[str, object]:
    """Attempt the task and write its hint: the task's line of ``hint_tasks.jsonl``."""
    task_path = arguments.tasks_root / name
    line: dict[str, object] = {"task": name, "hint": None, "attempts": 0, "rejected": []}
    solved: TaskRollout | None = None
    for _ in range(arguments.attempts):
        line["attempts"] = int(line["attempts"]) + 1
        try:
            rollout = await asyncio.wait_for(runner.run_async(task_path, inference_url=url), arguments.attempt_guard_s)
        except Exception as error:
            # One broken attempt must not end the run: the task's line keeps the reason.
            line["error"] = f"{type(error).__name__}: {error}"
            continue
        line.update(reward=rollout.reward, calls=len(rollout.turns), trial_uri=rollout.trial_uri)
        if rollout.error:
            line["error"] = rollout.error
        if is_solved(rollout, arguments.success_reward_threshold):
            solved = rollout
            break
    if solved is None:
        return line
    session, commands = session_of(solved.turns)
    prompt = WRITE_PROMPT.format(
        instruction=(task_path / "instruction.md").read_text(encoding="utf-8").strip(),
        session=session[: arguments.session_chars],
        max_words=arguments.max_words,
    )
    copied = copied_lines(task_path, commands)
    rejected: list[str] = []
    line["rejected"] = rejected
    for _ in range(2):
        try:
            candidates = await asyncio.to_thread(chat, url, model, prompt, 2, arguments.max_tokens)
        except Exception as error:
            rejected.append(f"error:{type(error).__name__}")
            continue
        for text, finish in candidates:
            if text is None or finish != "stop":
                rejected.append("unfinished")
                continue
            problem = hint_problem(text, copied, arguments.max_words)
            if problem is None:
                line.update(hint=text, words=len(text.split()))
                return line
            rejected.append(problem)
    return line


def read_lines(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def run(arguments: argparse.Namespace) -> None:
    names = checked_task_names(arguments.task_list, arguments.exclude)
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    log = arguments.work_dir / "hint_tasks.jsonl"
    done = {str(line["task"]) for line in read_lines(log)}
    names = [name for name in names if name not in done]
    model = arguments.model or served_model(arguments.hinter_url[0])
    runner = TaskRolloutRunner(
        # No call of the hinter goes to Reef: each attempt names its engine (``inference_url``).
        reef_url=arguments.hinter_url[0],
        scenario=arguments.scenario,
        model=model,
        work_dir=arguments.work_dir / "rollouts",
        agent={
            "import_path": "mini_agent:MiniAgent",
            "model_name": "openai/{model}",
            "kwargs": {
                "api_base": "{base_url}/v1",
                "api_key": "{api_key}",
                # The engines hold no sampling defaults, so each call of an attempt names its own.
                "model_kwargs": {
                    "temperature": SAMPLING["temperature"],
                    "top_p": SAMPLING["top_p"],
                    "max_tokens": arguments.attempt_max_tokens,
                    "extra_body": {"top_k": SAMPLING["top_k"]},
                },
            },
        },
        is_reporting=False,
        is_unrecorded=True,
        keeps_turns=True,
    )
    slots = asyncio.Semaphore(arguments.concurrency)

    async def one(index: int, name: str) -> dict[str, object]:
        async with slots:
            return await hint_task(
                name, arguments.hinter_url[index % len(arguments.hinter_url)], runner, model, arguments
            )

    pending = [asyncio.create_task(one(index, name)) for index, name in enumerate(names)]
    for count, finished in enumerate(asyncio.as_completed(pending), start=1):
        line = await finished
        with log.open("a", encoding="utf-8") as output:
            output.write(json.dumps(line) + "\n")
        if count % 20 == 0 or count == len(pending):
            print(f"[hint_tasks] {count}/{len(pending)} tasks", flush=True)
    lines = read_lines(log)
    hints = {str(line["task"]): line["hint"] for line in lines if line.get("hint")}
    arguments.out.write_text(json.dumps(hints, indent=1) + "\n", encoding="utf-8")
    solved = sum(bool(line.get("hint")) or bool(line.get("rejected")) for line in lines)
    print(
        json.dumps(
            {"tasks": len(lines), "solved_by_the_hinter": solved, "hints": len(hints), "out": str(arguments.out)}
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-root", type=Path, required=True, help="The directory of the Harbor task directories.")
    parser.add_argument("--task-list", type=Path, required=True, help="A file of task names, one a line.")
    parser.add_argument("--exclude", type=Path, help="A file of task names that must get no hint.")
    parser.add_argument("--hinter-url", nargs="+", required=True, help="The address of each hinter engine.")
    parser.add_argument("--model", help="The model name of each call; by default the name the first engine serves.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="The JSON object from task name to hint.")
    parser.add_argument("--scenario", default="opsd-terminal-hinter", help="A label of the attempts' trials.")
    parser.add_argument("--attempts", type=int, default=2, help="The most attempts of the hinter at one task.")
    parser.add_argument("--concurrency", type=int, default=32, help="Tasks in flight across all engines.")
    parser.add_argument("--success-reward-threshold", type=float, default=1.0)
    parser.add_argument("--attempt-guard-s", type=float, default=2400.0, help="The most seconds of one attempt.")
    parser.add_argument("--attempt-max-tokens", type=int, default=16384, help="The most tokens of one reply.")
    parser.add_argument("--max-words", type=int, default=1000, help="The most words of a hint.")
    parser.add_argument("--max-tokens", type=int, default=12000, help="The most tokens of a hint's reply.")
    parser.add_argument(
        "--session-chars", type=int, default=40000, help="The most characters of the attempt read back."
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
