"""The round script of the SPADE recipe directory, run as Reef runs it: the Designer's prompts and the tasks of its
replies, the checks, the jobs, the plays with the hint and the reports."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import random
import re
import runpy
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml
from aiohttp import web

from reef.control.operations import recipe_evaluations, recipe_tasks
from reef.control.operations.recipe_actions import ActionConflictError
from reef.control.scenario.scenario import Scenario
from reef.core.errors import CommitPendingError
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.harness.harbor.rollouts import RolloutRow
from reef.inference.startup import StartupFailedError
from reef.storage.data.queries import ItemFilter
from tests.recipes.spade.rounds import RECIPE, SCENARIO, Rounds, ScoringLab, reply, task_name
from tests.support.polling import wait_until
from tests.support.script_stops import Stop
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving
from tests.support.slow_model import SLOW_PARTS, slow_model

EXAMPLE = RECIPE.parent / "examples" / "tinker"
DESCRIPTION = "shell tasks with hidden state under /var and /etc"
#: One generation of two tasks, in one job.
SMALL = {"description": DESCRIPTION, "generations": 1, "count": 2, "job_tasks": 2, "hint_plays": 1}
FIRST, SECOND, THIRD = "harbor-00000-000", "harbor-00000-001", "harbor-00000-002"


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Rounds]]:
    """Starts the recipe directory: ``start(replies, lab, environ, **config)``."""
    opened: list[Rounds] = []

    def run(
        replies: Sequence[str] = (),
        lab: ScoringLab | None = None,
        environ: Mapping[str, str] | None = None,
        **config: Any,
    ) -> Rounds:
        rounds = Rounds(
            tmp_path,
            replies or [reply(port) for port in range(1, 40)],
            lab or ScoringLab(),
            environ or {},
            **{**SMALL, **config},
        )
        opened.append(rounds)
        return rounds

    yield run
    for rounds in opened:
        rounds.close()


@pytest.fixture
def designer_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """``designer.py`` of the script."""
    monkeypatch.syspath_prepend(str(RECIPE / "src"))
    for name in ("designer", "experience"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("designer")
    for name in ("designer", "experience"):
        sys.modules.pop(name, None)


# --------------------------------------------------------------------------------------------- the prompts and replies


@pytest.mark.property
@pytest.mark.parametrize("skill", [None, "repair"])
def test_a_prompt_holds_the_target_the_limits_the_experience_and_the_grounding(
    skill: str | None, designer_module: ModuleType
) -> None:
    limit = designer_module.GROUNDING_CHARS
    for size in (0, 1, 22, limit - 1, limit, limit + 1, 2 * limit):
        grounding = ("how a cron table works✓" * (size // 23 + 1))[:size]
        prompt = designer_module.designer_prompt(
            DESCRIPTION, skill=skill, difficulty="hard", turn_limit=9, experience="LAST TIME: ok", grounding=grounding
        )
        target = DESCRIPTION if skill is None else f"repair ({DESCRIPTION})"
        first, limits, experience, *rest = prompt.split("\n\n")
        assert first.endswith(f"that tests: {target}.")
        assert limits.startswith("DIFFICULTY: hard. The agent has at most 9 turns;")
        assert experience == "LAST TIME: ok"
        assert rest[0].startswith("GROUNDING: ") == bool(grounding)
        # The prompt holds the first characters of a long document and says how many it cut.
        kept = grounding.strip()
        assert kept[:limit] in prompt and (len(kept) <= limit or kept[: limit + 1] not in prompt)
        assert ("were cut" in prompt) == (len(kept) > limit)
        assert prompt.endswith(designer_module.OUTPUT_TEXT)


SOUND = json.loads(reply(1).split("```json\n")[1].split("\n```")[0])


def with_key(key: str, value: object) -> str:
    return f"```json\n{json.dumps({**SOUND, key: value})}\n```\n"


def with_file(section: str, path: str, text: object) -> str:
    changes: dict[str, Any] = {section: {**SOUND[section], path: text}}
    return reply(1, **changes)


def with_dockerfile(text: str) -> str:
    return with_file("environment", "Dockerfile", text)


TMUX = "FROM python:3.12-slim\nRUN apt-get install -y tmux\n"
#: Each reply that holds a task, with the text of some of the task's files.
SOUND_REPLIES: dict[str, tuple[str, dict[str, str]]] = {
    "sound": (reply(1), {"solution/hint.txt": SOUND["hint"] + "\n"}),
    "a hint over lines": (with_key("hint", "look\n  under /var"), {"solution/hint.txt": "look under /var\n"}),
    "windows line ends": (with_file("tests", "check.py", "a\r\nb\r\n"), {"tests/check.py": "a\nb\n"}),
    "more files": (
        with_file("environment", "conf/app/a.conf", "x = 1\n"),
        {"environment/conf/app/a.conf": "x = 1\n"},
    ),
    "a real line break in a string": (
        reply(1).replace("\\nRUN", "\nRUN"),
        {"environment/Dockerfile": SOUND["environment"]["Dockerfile"]},
    ),
    "a file that a glob copies": (
        reply(1, environment={"Dockerfile": TMUX + 'COPY *.conf /etc/\nCOPY ["a.conf", "/etc/"]\n', "a.conf": "x"}),
        {"environment/a.conf": "x"},
    ),
    "a stage and a URL": (with_dockerfile(TMUX + "COPY --from=other /a /a\nADD https://x.test/a /a\n"), {}),
    "a continued line": (
        with_dockerfile("FROM ubuntu:24.04\nRUN apt-get update && \\\n  # why\n  apt-get install tmux\n"),
        {},
    ),
}
#: Each reply that holds no task, with a part of its refusal.
REFUSED_REPLIES = {
    "flags before the words": (
        with_dockerfile(TMUX + "COPY --chown=1:1 --chmod=755 a.conf /etc/\n"),
        "COPY 'a.conf' names no file under environment/",
    ),
    "empty": ("  ", "the reply is empty"),
    "no json": ("I cannot do this.", "holds no ```json block with an object"),
    "not valid json": ('```json\n{"instruction": }\n```', "is not valid JSON"),
    "an unknown key": (with_key("notes", "x"), "keys the task has no place for: notes"),
    "no instruction": (with_key("instruction", " "), "instruction must be non-empty text"),
    "a short instruction": (with_key("instruction", "do it"), "the instruction has fewer than 80 characters"),
    "an instruction that is no text": (with_key("instruction", 3), "instruction must be non-empty text"),
    "no verifier": (with_key("tests", {}), "tests must hold a non-empty test.sh"),
    "a verifier without a reward": (with_key("tests", {"test.sh": "exit 0\n"}), "no file under tests/ names"),
    "a solution without a command": (
        with_key("solution", {"solve.sh": "# nothing\n"}),
        "solution/solve.sh has no command",
    ),
    "files that are no object": (with_key("environment", ["Dockerfile"]), "must be an object of file paths to text"),
    "a file that is no text": (with_file("tests", "a.json", {"a": 1}), "tests/a.json must be text"),
    "a path above the task": (with_file("tests", "../a", "x"), "a file the task cannot hold: '../a'"),
    "a path of five levels": (with_file("tests", "a/b/c/d/e", "x"), "a file the task cannot hold: 'a/b/c/d/e'"),
    "a compose file in the environment": (
        with_file("environment", "docker-compose.yaml", "services:\n  main:\n    volumes:\n      - /:/host\n"),
        "must not hold a docker-compose.yaml",
    ),
    "a compose file in the tests": (
        with_file("tests", "docker-compose.yaml", "services:\n  main:\n    image: python:3.12-slim\n"),
        "must not hold a docker-compose.yaml",
    ),
    "a compose file in another case": (
        with_file("environment", "Docker-Compose.yaml", "services:\n  main:\n    platform: linux/amd64\n"),
        "must not hold a docker-compose.yaml",
    ),
    "a hint among the files": (with_file("solution", "hint.txt", "x"), "must not name hint.txt"),
    "a hint that is no text": (with_key("hint", ["x"]), "hint must be non-empty text"),
    "a lone surrogate": (with_key("hint", "\ud83d"), "hint is not valid text"),
    "a heredoc": (with_dockerfile(TMUX + "RUN cat <<EOF > /a\nhello\nEOF\n"), "a heredoc body"),
    "a Dockerfile without FROM": (with_dockerfile("RUN install tmux\n"), "the Dockerfile needs FROM"),
    "a Dockerfile without tmux": (with_dockerfile("FROM ubuntu:24.04\nRUN true\n"), "does not install tmux"),
    "a missing source": (
        with_dockerfile(TMUX + "COPY ./a.conf environment/b.conf /etc/\n"),
        "COPY './a.conf' names no file under environment/",
    ),
    "a scaffold line": (
        with_dockerfile(TMUX + "# Install or copy over any environment dependencies here\n"),
        "an untouched scaffold line in Dockerfile",
    ),
}


@pytest.mark.integration
def test_all_accepted_reply_forms_round_trip_through_harbor_and_keep_their_task_identity(
    designer_module: ModuleType, tmp_path: Path
):
    from harbor.models.task.task import Task

    for variant, (text, holds) in SOUND_REPLIES.items():
        files = designer_module.task_files(text)
        assert files.items() >= holds.items(), variant
        root = tmp_path / variant
        for generation, index, skill in ((3, 7, "repair"), (0, 0, None), (123, 99, "repair")):
            path = designer_module.write_task(
                files, root, generation=generation, index=index, skill=skill, difficulty="easy"
            )
            expected = f"harbor-{generation:05}-{index:03}" + (f"-{skill}" if skill else "")
            assert path.name == expected
            roundtrip = {
                file.relative_to(path).as_posix(): file.read_text()
                for file in path.rglob("*")
                if file.is_file() and file.name != "task.toml"
            }
            assert roundtrip == files
            assert designer_module.content_hash(roundtrip) == designer_module.content_hash(files)
            assert Task(path).config.environment.cpus == 1
            metadata = {"generation": generation, "step": 0, "index": index, "difficulty": "easy"}
            if skill:
                metadata["skill"] = skill
            assert tomllib.loads((path / "task.toml").read_text(encoding="utf-8")) == {
                "version": "1.0",
                "metadata": metadata,
                "agent": {"timeout_sec": 900},
                "verifier": {"timeout_sec": 300, "user": "root"},
                "environment": {
                    "cpus": 1,
                    "memory_mb": 2048,
                    "storage_mb": 2048,
                    "gpus": 0,
                    "network_mode": "no-network",
                },
            }


@pytest.mark.property
@pytest.mark.parametrize(("text", "refusal"), REFUSED_REPLIES.values(), ids=REFUSED_REPLIES)
def test_a_reply_without_a_sound_task_is_refused_with_the_reason(
    text: str, refusal: str, designer_module: ModuleType
) -> None:
    for framing in ("", "\n", "  \n\n"):
        with pytest.raises(designer_module.ReplyRefusedError, match=re.escape(refusal)):
            designer_module.task_files(framing + text + framing)


@pytest.mark.property
def test_two_tasks_with_one_content_hash_differ_only_in_the_hint(designer_module: ModuleType) -> None:
    distinct = set()
    for port in range(1, 21):
        files = designer_module.task_files(reply(port))
        digest = designer_module.content_hash(files)
        assert digest == designer_module.content_hash(designer_module.task_files(reply(port, hint=False)))
        assert digest == designer_module.content_hash(dict(reversed(files.items())))
        assert digest not in distinct
        distinct.add(digest)


@pytest.mark.property
def test_comments_and_continuations_cannot_supply_a_missing_instruction_but_a_repair_can(
    designer_module: ModuleType,
) -> None:
    def errors(dockerfile: str) -> str:
        with pytest.raises(designer_module.ReplyRefusedError) as refused:
            designer_module.task_files(with_dockerfile(dockerfile))
        return str(refused.value)

    assert "escape character" in errors("# escape=`\nFROM ubuntu:24.04\nRUN echo \\\nCOPY missing.conf /app/\n")
    assert "does not install tmux" in errors("FROM ubuntu:24.04\n# tmux\nRUN true\n")
    assert "Dockerfile" in errors("FROM ubuntu:24.04\nRUN apt-get install tmux\n\\")
    assert "needs FROM" in errors("RUN apt-get install tmux \\\nFROM ubuntu:24.04\n")

    for spaces in ("", " ", "   "):
        for eol in ("\n", "\r\n"):
            comment = f"FROM ubuntu:24.04{eol}{spaces}# RUN apt-get install tmux{eol}"
            assert "does not install tmux" in errors(comment)
            repaired = designer_module.task_files(with_dockerfile(comment + f"RUN apt-get install tmux{eol}"))
            assert "RUN apt-get install tmux" in repaired["environment/Dockerfile"].splitlines()


@pytest.mark.property
def test_fence_scanning_agrees_with_the_reference_for_structured_and_random_fences(
    designer_module: ModuleType,
) -> None:
    # One pattern can find the block in one search, but its time grows with the square of the reply.
    block = re.compile(
        r"^[ \t]*```[^\n{]*(?:\r?\n)?[ \t]*(\{.*?\})[ \t]*(?:\r?\n)?[ \t]*```", re.DOTALL | re.MULTILINE
    )
    pieces = ("```", "```json", "{", "}", "\n", "\r\n", " ", "\t", "a", "`")
    from itertools import chain, product

    draw = random.Random(7)
    found = 0
    samples = ("".join(draw.choices(pieces, k=draw.randrange(4, 16))) for _ in range(20_000))
    structured = (
        "".join((opening, sep, "{", payload, "}", sep, closing))
        for opening, sep, payload, closing in product(
            ("", "```", "```json"), ("", " ", "\n", "\r\n"), pieces, ("```", "")
        )
    )
    for text in chain(samples, structured):
        expected = block.search(text)
        start = designer_module.BLOCK_START.search(text)
        end = None if start is None else designer_module.BLOCK_END.search(text, start.end())
        assert (None if end is None else text[start.end() - 1 : end.start() + 1]) == (
            None if expected is None else expected.group(1)
        ), repr(text)
        found += expected is not None
    assert found > 400


#: Texts of about 1,000,000 characters, the longest reply that the state keeps.
HOSTILE_REPLIES = {
    "fences": "```json\n{\n" * 90_000,
    "fences and spaces": "```" + " " * 1_000_000,
    "a brace and spaces": "```json\n{}" + " " * 1_000_000,
    "braces": "```json\n{" + "}\n" * 500_000,
    "flags": with_dockerfile(TMUX + "COPY " + "--a " * 240_000 + "a /b"),
    "continued lines": with_dockerfile(TMUX + "RUN a \\\n" + "b\\\n" * 190_000 + "c"),
    "sources and files": reply(
        1,
        environment={"Dockerfile": TMUX + "COPY " + "x " * 200_000 + "/x\n", **{f"f{n}": "" for n in range(40_000)}},
    ),
    "wildcards": with_dockerfile(TMUX + "COPY " + "*x " * 300_000 + "/x\n"),
    "wildcards and files": reply(
        1,
        environment={"Dockerfile": TMUX + "COPY " + "*a*b* " * 100 + "/x\n", **{f"a{n}": "" for n in range(10_000)}},
    ),
    "one wildcard": with_dockerfile(TMUX + "COPY " + "*x" * 450_000 + " /x\n"),
    "heredocs": with_dockerfile(TMUX + "RUN a " + "<<" * 450_000),
}


@pytest.mark.property
def test_all_long_reply_shapes_stay_within_the_cpu_budget_and_leave_the_next_task_parseable(
    designer_module: ModuleType,
) -> None:
    accepted = designer_module.task_files(reply(1))
    for shape, text in HOSTILE_REPLIES.items():
        began = time.process_time()
        try:
            files = designer_module.task_files(text)
        except designer_module.ReplyRefusedError:
            files = None
        else:
            assert files == designer_module.task_files(text)
        assert time.process_time() - began < 20, shape
        assert designer_module.task_files(reply(1)) == accepted, shape


@pytest.mark.property
def test_task_files_reject_path_collisions_in_either_order(designer_module: ModuleType) -> None:
    from itertools import permutations

    for depth in range(3):
        prefix = "dir/" * depth
        for names in (("a/b", "A/c"), ("a", "a/b"), ("x.sh", "X.sh"), ("a/B", "a/b")):
            for first, second in permutations(names):
                paths = [prefix + first, prefix + second]
                text = reply(1, tests={**SOUND["tests"], **dict.fromkeys(paths, "x")})
                with pytest.raises(designer_module.ReplyRefusedError, match="twice"):
                    designer_module.task_files(text)
        # A common parent with identical spelling and different children is allowed.
        siblings = [prefix + "a/b", prefix + "a/c"]
        files = designer_module.task_files(reply(1, tests={**SOUND["tests"], **dict.fromkeys(siblings, "x")}))
        assert all(files["tests/" + path] == "x" for path in siblings)
    for nested in permutations(("a/b/c", "a/B")):
        text = reply(1, tests={**SOUND["tests"], **dict.fromkeys(nested, "x")})
        with pytest.raises(designer_module.ReplyRefusedError, match="twice"):
            designer_module.task_files(text)


# ---------------------------------------------------------------------------------------------------- the round flow


def last_time(prompt: str) -> str:
    """The section of a Designer prompt about the generation before."""
    return next(part for part in prompt.split("\n\n") if part.startswith("WHAT THE AGENT DID LAST TIME"))


@pytest.mark.integration
def test_each_proposal_gets_its_fate_and_each_generation_reads_the_one_before(start: Callable[..., Rounds]) -> None:
    generations = 3
    skills = ("inspection", "repair")
    replies = [
        *(reply(1), "no json here", reply(2), reply(3, hint=False), reply(4), reply(5)),
        *(reply(1), reply(6), reply(7), reply(8, instruction="too short"), reply(9), reply(10)),
        # Its one task is held out: it neither trains nor plays.
        *("no json here", reply(11), *["no json here"] * 4),
    ]
    names = [f"harbor-{g:05d}-{i:03d}-{skills[i % 2]}" for g in range(generations) for i in range(6)]
    lab = ScoringLab(
        {
            ("oracle", names[2]): (0.0,),
            ("nop", names[4]): (1.0,),
            ("hint", names[0]): (1.0, 0.5),
            ("hint", names[5]): (0.0, 0.25),
            ("hint", names[7]): (1.0, 1.0),
        }
    )
    rewards = {
        names[0]: (0.0, 1.0, 0.0, 0.0),
        names[3]: (1.0, 0.0),
        names[5]: (0.5, 0.25),
        names[7]: (1.0, 1.0),
        names[8]: (0.0, 0.0),
        names[10]: (),
    }
    rounds = start(
        replies,
        lab,
        generations=generations,
        count=6,
        skills=list(skills),
        hint_plays=2,
        difficulty="hard",
        turn_limit=9,
        grounding="how a cron table works",
        eval_fraction=0.2,
        split_seed=74,
    )
    rounds.play(rewards, generations=generations, most=60)

    trained = [[names.index(task_name(task)) for task in job] for job in rounds.component.tasks]
    assert trained == [[0, 3], [5], [7, 8], [10]]
    assert ("hint", names[3]) not in rounds.lab.rollouts, "a task without a hint played with one"
    reports = [rounds.report(generation) for generation in range(generations)]
    assert [report["error"] for report in reports] == [""] * generations
    fates = [entry for report in reports for entry in report["proposals"]]
    assert [entry["skill"] for entry in fates] == [*skills] * 9
    no_json = "reply refused: the reply holds no ```json block with an object"
    # The split, the score, the regret, the plain and the hint rollouts, and the refusal of each proposal.
    assert [
        (entry["split"], entry["score"], entry.get("regret"), entry["rollouts"], entry["refusal"]) for entry in fates
    ] == [
        ("train", 0.5, 0.5, [4, 2], ""),
        (None, 0.0, None, [0, 0], no_json),
        (None, 0.0, None, [0, 0], "oracle check refused: the reference solution scored 0.0, not 1"),
        ("train", 0.0, 0.0, [2, 0], ""),
        (None, 0.0, None, [0, 0], "oracle check refused: doing nothing scored 1.0, not below 1"),
        ("train", 0.0, -0.25, [2, 2], ""),
        (None, 0.0, None, [0, 0], "reply refused: its task is a copy of an earlier one"),
        ("train", 0.0, 0.0, [2, 2], ""),
        ("train", 1.0, 1.0, [2, 2], ""),
        (
            None,
            0.0,
            None,
            [0, 0],
            "reply refused: the reply is not a substantive task: the instruction has fewer than 80 characters",
        ),
        # It could not run, which says nothing about the Designer.
        ("train", None, None, [0, 0], "no rollout of the task ran"),
        ("eval", None, None, [0, 0], ""),
        (None, 0.0, None, [0, 0], no_json),
        ("eval", None, None, [0, 0], ""),
        *[(None, 0.0, None, [0, 0], no_json)] * 4,
    ]
    assert [index for index, entry in enumerate(fates) if entry["could_not_run"]] == [10]
    assert [(names.index(entry["name"]), entry["outcome"]) for entry in fates if "outcome" in entry] == [
        (0, "frontier"),
        (3, "frontier"),
        (5, "frontier"),
        (7, "mastered"),
        (8, "out_of_reach"),
    ]
    prompts = rounds.designer.prompts
    assert len(prompts) == 18 and all("nothing recorded yet" in last_time(prompt) for prompt in prompts[:6])
    # Every prompt of a generation holds each trained task of the one before, the highest regret first.
    for prompt in prompts[6:12]:
        section = last_time(prompt)
        places = [
            section.index(line)
            for line in (
                f"{names[0]} (inspection): without hint +0.25, with hint +0.75",
                f"{names[3]} (repair): without hint +0.50, with hint +0.50",
                f"{names[5]} (repair): without hint +0.38, with hint +0.12",
            )
        ]
        assert places == sorted(places) and section.count(SOUND["instruction"][:40]) == 3
    for prompt in prompts[12:]:
        section = last_time(prompt)
        mastered, out_of_reach = section.index("- Mastered without any hint"), section.index("- Won fewer than one")
        assert mastered < section.index(names[7]) < out_of_reach < section.index(names[8])
        assert names[0] not in section and "Within reach" not in section


@pytest.mark.integration
def test_a_generation_trains_serves_and_plays_its_tasks_with_their_hints(start: Callable[..., Rounds]) -> None:
    parameters = {"rollout": {"rollouts_per_task": 4}}
    options = {"max_turns": 7, "temperature": 0.5, "enable_summarize": False}
    calls = {"enable_thinking": False, "max_reply_tokens": 900, "score_full_context": True}
    rounds = start(count=3, generations=2, job_parameters=parameters, hint_agent_options={**options, **calls})
    first = rounds.serving()
    rounds.play({FIRST: (0.0, 0.5)}, generations=2)
    assert rounds.run_state() == ("finished", "2 generations ended")
    # Two jobs in each generation, on the train tasks alone: nothing trains on a play with the hint.
    assert [len(job) for job in rounds.component.tasks] == [2, 1, 2, 1]
    job = rounds.component.submitted[0]
    assert job.parameters["objective"] == "group_mean_baseline" and job.parameters["rollout"] == parameters["rollout"]
    # The second generation is written by a version that the first one trained.
    writers = rounds.designer.writers
    assert set(writers[:3]) == {first} and first not in writers[3:] and rounds.serving() not in writers
    assert rounds.lab.instructions[FIRST] == [SOUND["hint"] + "\n"]
    # Each play runs the agent with its options, on the version that the last job of its generation made.
    assert [{name: agent[name] for name in options} for agent in rounds.lab.agents] == [options] * 6
    fields = rounds.lab.agents[0]["llm_kwargs"]
    assert fields["max_tokens"] == 900
    assert fields["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert rounds.designer.artifact_ids[-3:] == [rounds.serving()] * 3
    assert "harbor-00000-000: without hint +0.25, with hint +1.00" in rounds.designer.prompts[3]
    # The state keeps the reports and no reply of a closed generation.
    assert rounds.state_keys() == ["progress", "report-00000", "report-00001"]


@pytest.mark.integration
def test_a_generation_goes_on_after_a_job_that_fails_or_makes_no_version(start: Callable[..., Rounds]) -> None:
    rounds = start(count=3, job_tasks=1)
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.end_job({}, error="too many rollouts failed")
    assert "too many rollouts failed" in rounds.step().stdout
    assert rounds.serving() == first and rounds.job() == [SECOND]
    rounds.end_job({SECOND: (0.0, 1.0)})
    rounds.step()
    second = rounds.serving()
    # The third job ends without a version, so the second job's one serves on.
    rounds.end_job({THIRD: (0.0, 1.0)}, saves_artifact=False)
    assert "job 2 finished without an artifact" in rounds.step().stdout
    rounds.play()
    assert first != second == rounds.serving()
    report = rounds.report(0)
    failed, *played = report["proposals"]
    # A job that failed gives the Designer no score.
    assert (failed["could_not_run"], failed["score"], failed["refusal"]) == (True, None, "too many rollouts failed")
    assert [entry["score"] for entry in played] == [0.5, 0.5]
    assert [record["name"] for record in report["experience"]] == [SECOND, THIRD]
    # The report names the version of each side of a regret.
    assert [entry["artifacts"] for entry in played] == [[first, second], [second, second]]


@pytest.mark.integration
def test_a_version_serves_when_the_trainer_commits_the_next_job_slowly(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    rounds = start(job_tasks=1)
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.end_job({FIRST: (0.0, 1.0)})
    next_commit, step_scenario = Scenario.next_commit, rounds.loop.step_scenario
    waits_for_commit, was_refused = threading.Event(), threading.Event()

    def slow_commit(self, *arguments, **options):
        result = next_commit(self, *arguments, **options)
        if result is not None:
            waits_for_commit.set()
            was_refused.wait(10)
        return result

    def step(scenario):
        if rounds.job() == [SECOND]:
            # The round proposed the first version and started the second job, whose submission waits for its commit.
            assert waits_for_commit.wait(30)
        try:
            step_scenario(scenario)
        except CommitPendingError:
            was_refused.set()
            raise

    monkeypatch.setattr(Scenario, "next_commit", slow_commit)
    monkeypatch.setattr(rounds.loop, "step_scenario", step)
    rounds.step()
    assert was_refused.is_set() and rounds.serving() != first and rounds.job() == [SECOND]


@pytest.mark.integration
def test_the_tasks_of_the_eval_split_do_not_train(start: Callable[..., Rounds]) -> None:
    rounds = start(eval_fraction=1.0, generations=2)
    rounds.play(generations=2)
    assert rounds.component.submitted == [] and rounds.run_state()[0] == "finished"
    report = rounds.report(0)
    assert [(entry["split"], entry["score"]) for entry in report["proposals"]] == [("eval", None)] * 2
    assert report["experience"] == [] and "nothing recorded yet" in rounds.designer.prompts[-1]
    store = rounds.dispatcher.data.store
    assert store is not None
    items = [item.item_id for item in store.query(SCENARIO, ItemFilter(kind="task"), content=False)]
    assert store.uses.splits(SCENARIO, SCENARIO, items) == {item: {"eval"} for item in items} and len(items) == 4


@pytest.mark.integration
def test_without_plays_only_a_task_that_has_a_hint_is_not_measured(start: Callable[..., Rounds]) -> None:
    rounds = start([reply(1), reply(2, hint=False), reply(3), reply(4)], hint_plays=0, generations=2)
    rounds.play(generations=2)
    report = rounds.report(0)
    # The regret of a task whose reply has no hint is 0.
    assert [(entry["score"], entry["regret"]) for entry in report["proposals"]] == [(None, None), (0.0, 0.0)]
    assert [entry["outcome"] for entry in report["proposals"]] == ["frontier"] * 2
    assert report["error"] == "" and rounds.lab.agents == []
    assert f"{FIRST}: without hint +0.50, with hint not measured" in rounds.designer.prompts[2]


@pytest.mark.integration
def test_a_task_whose_plays_with_the_hint_fail_is_not_measured(start: Callable[..., Rounds]) -> None:
    rounds = start(lab=ScoringLab({("hint", FIRST): None, ("hint", SECOND): None}))
    rounds.play()
    report = rounds.report(0)
    assert [(entry["score"], entry["regret"]) for entry in report["proposals"]] == [(None, None)] * 2
    assert [entry["outcome"] for entry in report["proposals"]] == ["frontier"] * 2
    assert report["error"].startswith(f"the plays of {FIRST} with its hint gave no reward: ")
    # The prompts of the next generation are made from this.
    assert [(record["without_hint"], record["with_hint"]) for record in report["experience"]] == [(0.5, None)] * 2


@pytest.mark.integration
def test_the_plays_with_the_hint_wait_until_the_new_version_serves(start: Callable[..., Rounds]) -> None:
    rounds = start()
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.end_job({FIRST: (0.0, 1.0), SECOND: (0.0, 1.0)})
    rounds.settle()
    rounds.runtime.loads.clear()
    rounds.step()
    second = rounds.serving()
    assert second != first
    # Reef's own refusal, since the first version still answers.
    waits = rounds.step()
    assert f"model_not_ready: scenario 'spade' does not serve its active artifact {second} yet" in waits.stdout
    since = rounds.progress()["play"]["first_wait"]
    for _ in range(3):
        rounds.step()
    play = rounds.progress()["play"]
    # Waits are no attempts, however many there are.
    assert (play["attempt"], play["first_wait"]) == (1, since) and "at" in (rounds.resume() or {})
    assert [arm for arm, _ in rounds.lab.rollouts].count("hint") == 0
    rounds.runtime.loads.set()
    rounds.play()
    report = rounds.report(0)
    assert [entry["score"] for entry in report["proposals"]] == [0.5, 0.5] and report["error"] == ""
    assert [entry["artifacts"] for entry in report["proposals"]] == [[first, second]] * 2
    # Each play ran on the new version.
    assert rounds.designer.artifact_ids[-2:] == [second, second]


@pytest.mark.integration
def test_the_report_names_the_version_that_a_person_activated_before_the_plays(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate = recipe_evaluations.evaluate

    def activating(dispatcher, evaluations, credential, body):
        if body["key"].startswith("hint-") and rounds.serving() != first:
            # After the round opened, and before its evaluation starts.
            dispatcher.serving.activate(SCENARIO, first)
            wait_for_serving(dispatcher, SCENARIO)
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", activating)
    rounds = start()
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.play()
    assert rounds.serving() == first
    assert [entry["artifacts"] for entry in rounds.report(0)["proposals"]] == [[first, first]] * 2
    assert rounds.designer.artifact_ids[-2:] == [first, first]


@pytest.mark.integration
def test_a_version_that_does_not_load_ends_the_plays_with_the_hint_with_its_reason(
    start: Callable[..., Rounds],
) -> None:
    rounds = start()
    while rounds.job() is None:
        rounds.step()
    rounds.end_job({FIRST: (0.0, 1.0), SECOND: (0.0, 1.0)})
    rounds.settle()
    rounds.runtime.load_error = StartupFailedError("the weights are broken")
    rounds.step()
    failed = rounds.dispatcher.coordination.serving_requests.current_request
    wait_until(lambda: (request := failed(SCENARIO)) is not None and request.state == "failed")
    # The test does not wait for the version (``settle``).
    rounds.runtime.loads.clear()
    rounds.step()
    play = rounds.progress()["play"]
    # The round before the limit waits, and the one at the limit goes on.
    rounds.change_progress(play={**play, "first_wait": play["first_wait"] - 57})
    rounds.step()
    assert "at" in (rounds.resume() or {}) and rounds.progress()["step"] == "hint"
    rounds.step()
    report = rounds.report(0)
    assert "the active version did not load in 60 rounds: model_not_ready:" in report["error"]
    assert [entry["score"] for entry in report["proposals"]] == [None, None]
    assert "the weights are broken" in report["error"]


@pytest.mark.integration
def test_another_conflict_of_the_plays_with_the_hint_fails_the_round(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate = recipe_evaluations.evaluate

    def refusing(dispatcher, evaluations, credential, body):
        if body["key"].startswith("hint-"):
            raise ActionConflictError("src used the key for another evaluate request")
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    rounds = start()
    while rounds.job() is None:
        rounds.step()
    rounds.end_job({FIRST: (0.0, 1.0), SECOND: (0.0, 1.0)})
    rounds.step()
    rounds.step(error="action_conflict")


class LateLab(ScoringLab):
    """A lab whose first play of ``FIRST`` with its hint gives no reward, as when the served model changes."""

    async def run(self, task_path, agent, **options) -> RolloutRow:
        late = ("hint", FIRST)
        self.scores[late] = None if late not in self.rollouts else (1.0,)
        return await super().run(task_path, agent, **options)


@pytest.mark.integration
def test_a_play_with_the_hint_that_gave_no_reward_runs_again(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate = recipe_evaluations.evaluate
    refused: list[str] = []

    def refusing(dispatcher, evaluations, credential, body):
        if body["key"].startswith("hint-") and not refused:
            refused.append(body["key"])
            raise ValueError("the scenario serves no model now")
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    rounds = start(lab=LateLab())
    rounds.play()
    report = rounds.report(0)
    assert refused and [entry["score"] for entry in report["proposals"]] == [0.5, 0.5] and report["error"] == ""
    # The other task did not play again.
    assert rounds.lab.rollouts.count(("hint", SECOND)) == 1


@pytest.mark.integration
def test_a_task_with_its_hint_that_reef_does_not_take_is_not_measured(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    register = recipe_tasks.register_tasks

    def refusing(dispatcher, credential, body, *args, **options):
        if body["key"] == "hint-00000-000":
            raise ValueError("Harbor cannot load the task")
        return register(dispatcher, credential, body, *args, **options)

    monkeypatch.setattr(recipe_tasks, "register_tasks", refusing)
    rounds = start()
    rounds.play()
    assert [entry["score"] for entry in rounds.report(0)["proposals"]] == [None, 0.5]
    assert "Harbor cannot load the task" in rounds.report(0)["error"]


@pytest.mark.integration
def test_plays_with_the_hint_that_reef_refuses_are_not_measured(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate = recipe_evaluations.evaluate

    def refusing(dispatcher, evaluations, credential, body):
        if body["key"].startswith("hint-"):
            raise ValueError("the scenario serves no model now")
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    rounds = start()
    rounds.play()
    assert "serves no model now" in rounds.report(0)["error"]
    assert [entry["score"] for entry in rounds.report(0)["proposals"]] == [None, None]


# --------------------------------------------------------------------------------------------- the checks of the tasks


@pytest.mark.integration
def test_a_task_without_a_score_is_checked_again_and_then_refused(start: Callable[..., Rounds]) -> None:
    lab = ScoringLab({("oracle", FIRST): None})
    rounds = start(lab=lab)
    rounds.play()
    never, sound = rounds.report(0)["proposals"]
    assert "got no score" in never["refusal"] and "the sandbox did not start" in never["refusal"]
    assert never["score"] == 0.0
    assert sound["score"] == 0.5
    # Three checks with the oracle, each with the attempts of the evaluation service; the sound task passed the first.
    with rounds.dispatcher.lifecycle.access.locked(SCENARIO) as current:
        checks = [entry.request.task_names for entry in current.store.evaluations.newest()]
    assert sorted(map(len, checks)) == [1, 1, 1, 1, 2] and lab.rollouts.count(("oracle", SECOND)) == 1
    assert ("nop", FIRST) not in lab.rollouts


@pytest.mark.integration
def test_a_task_that_reef_does_not_take_a_copy_and_a_score_out_of_range_are_refused(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    register = recipe_tasks.register_tasks

    def refusing(dispatcher, credential, body, *args, **options):
        if body["key"] == "task-00000-000":
            raise ValueError("Harbor cannot load the task")
        return register(dispatcher, credential, body, *args, **options)

    monkeypatch.setattr(recipe_tasks, "register_tasks", refusing)
    lab = ScoringLab({("oracle", "harbor-00000-003"): (2.0,), ("nop", "harbor-00000-004"): (-1.0,)})
    rounds = start([reply(1), reply(2), reply(2), reply(3), reply(4)], lab, count=5)
    rounds.play()
    refused, sound, *others = rounds.report(0)["proposals"]
    assert "Harbor cannot load the task" in refused["refusal"] and refused["score"] == 0.0
    assert (sound["refusal"], sound["score"]) == ("", 0.5)
    assert [entry["refusal"] for entry in others] == [
        "reply refused: its task is a copy of an earlier one",
        "oracle check refused: the reference solution scored 2.0, not 1",
        "oracle check refused: doing nothing scored -1.0, below 0",
    ]


# --------------------------------------------------------------------------------------------- a Designer outside Reef


class Trickle:
    """An answer whose body comes in small pieces and does not end for 20 seconds."""


class OutsideModel:
    """A model endpoint on a port of this host. ``answers`` holds the answer to each call in turn: a status, a text
    that is the whole body, a mapping, the JSON body, or a ``Trickle``. The last one repeats. ``keys`` holds the key of
    each call, and ``bodies`` its body with the name of the model in its path (``named``)."""

    def __init__(self, *answers: int | str | Mapping[str, Any] | Trickle) -> None:
        self.answers = list(answers)
        self.keys: list[str | None] = []
        self.bodies: list[dict[str, Any]] = []
        app = web.Application(client_max_size=1 << 26)
        app.router.add_post("/models/{model}/v1/chat/completions", self.answer)
        self.served = Served(app)
        self.url = f"http://127.0.0.1:{self.served.port}"

    async def answer(self, request: web.Request) -> web.StreamResponse:
        self.keys.append(request.headers.get("Authorization"))
        self.bodies.append({"named": request.match_info["model"], **await request.json()})
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Trickle):
            response = web.StreamResponse()
            await response.prepare(request)
            with contextlib.suppress(ConnectionError):
                for _ in range(80):
                    await response.write(b" ")
                    await asyncio.sleep(0.25)
            return response
        if isinstance(answer, int):
            return web.Response(status=answer, text="the test says so")
        return web.Response(text=answer) if isinstance(answer, str) else web.json_response(answer)

    def __enter__(self) -> OutsideModel:
        return self

    def __exit__(self, *_: object) -> None:
        self.served.close()


def chat(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def of_outside(designer: OutsideModel, **config: Any) -> dict[str, Any]:
    return {"environ": {"REEF_MODELS_URL": f"{designer.url}/models"}, "model": "writer", **config}


@pytest.mark.integration
def test_a_designer_outside_reef_that_is_down_or_answers_garbage(start: Callable[..., Rounds]) -> None:
    nested, too_long = "[" * 200_000, "x" * (17 << 20)
    with OutsideModel(503, "<html>", {"choices": []}, 429, nested, too_long, chat(reply(1))) as model:
        rounds = start(**of_outside(model, count=5, model_options={"max_tokens": 9, "model": "x"}))
        for _ in range(2):
            rounds.step()
            assert set(rounds.resume() or {}) == {"at"}
        rounds.step()
        assert [proposal["refusal"] for proposal in rounds.progress()["proposals"]] == [
            *["reply refused: the reply is empty"] * 3,
            "reply refused: the answer has more than 16777216 bytes",
            "",
        ]
        assert all(str(key).startswith("Bearer reef-round.") for key in model.keys) and len(model.keys) == 7
        body = model.bodies[0]
        assert (body["named"], body["model"], body["max_tokens"]) == ("writer", "writer", 9)
        assert rounds.designer.prompts == []


@pytest.mark.integration
def test_a_reply_that_trickles_ends_in_the_time_of_a_call_and_the_round_keeps_its_progress(
    start: Callable[..., Rounds],
) -> None:
    with OutsideModel(chat(reply(1)), Trickle(), chat(reply(2))) as model:
        rounds = start(**of_outside(model, count=2, model_timeout_s=2))
        began = time.monotonic()
        finished = rounds.step()
        # The reply sends for 20 seconds, with a piece every quarter of a second.
        assert 2 <= time.monotonic() - began < 12
        assert finished.returncode == 0 and "no whole reply in 2 seconds" in finished.stdout
        assert set(rounds.resume() or {}) == {"at"}
        assert (len(rounds.progress()["proposals"]), rounds.progress()["failures"]) == (1, 1)
        rounds.step()
        proposals = rounds.progress()["proposals"]
        assert [proposal["refusal"] for proposal in proposals] == ["", ""] and len(model.bodies) == 3


@pytest.mark.integration
@pytest.mark.parametrize("part", SLOW_PARTS)
def test_the_time_of_a_call_covers_each_part_of_it(monkeypatch: pytest.MonkeyPatch, part: str) -> None:
    models = SimpleNamespace(**runpy.run_path(str(RECIPE / "src" / "model.py")))
    with slow_model(part, monkeypatch) as url:
        monkeypatch.setenv("REEF_MODELS_URL", url)
        model = models.Model(SimpleNamespace(token="round-token"), "big", {}, 0.3)
        with pytest.raises(models.ModelUnavailableError, match=r"no whole reply in 0\.3 seconds"):
            model.chat("Be brief.", "Propose.")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, "the model writer answered HTTP 401: the test says so"),
        (404, "HTTP 404: the test says so. Check the entry of the model in inference.models"),
        (400, "the model writer refused the request with HTTP 400: the test says so"),
    ],
)
def test_a_model_that_only_a_person_can_correct_fails_the_round(
    start: Callable[..., Rounds], status: int, error: str
) -> None:
    with OutsideModel(status) as model:
        rounds = start(**of_outside(model))
        rounds.step(error=error)
        assert len(model.bodies) == 1


@pytest.mark.integration
@pytest.mark.parametrize("status", [400, 503])
def test_a_model_that_stops_answering_ends_the_proposals_of_the_generation(
    start: Callable[..., Rounds], status: int
) -> None:
    with OutsideModel(chat(reply(1)), status) as model:
        rounds = start(**of_outside(model, count=3))
        rounds.step()
        if status == 503:
            assert set(rounds.resume() or {}) == {"at"} and rounds.progress()["failures"] == 1
            rounds.change_progress(failures=29)
            rounds.step()
        progress = rounds.progress()
        # The generation goes on with the task that it has.
        (proposal,) = progress["proposals"]
        assert (progress["step"], progress["check"]["tasks"]) == ("check", [proposal["item"]])
        assert f"HTTP {status}: the test says so" in progress["error"]


@pytest.mark.integration
def test_a_model_that_stops_answering_is_waited_for_without_a_usable_task(start: Callable[..., Rounds]) -> None:
    with OutsideModel("<html>", 503, 503, chat(reply(1))) as model:
        rounds = start(**of_outside(model, count=2))
        rounds.step()
        rounds.change_progress(failures=40)
        rounds.step()
        assert set(rounds.resume() or {}) == {"at"} and rounds.progress()["failures"] == 41
        rounds.step()
        refused, sound = rounds.progress()["proposals"]
        assert refused["refusal"] == "reply refused: the reply is empty" and sound["refusal"] == ""
        assert rounds.progress()["error"] == ""


# --------------------------------------------------------------------------------------------- attempts after a stop


PROGRESS = "/state/src/progress"
#: The stops of one run of a generation of three tasks, in turn. Together the runs stop after each kind of write in each
#: step.
RUNS_WITH_STOPS = (
    (
        Stop("PUT", "/state/src/reply-00000-000"),
        Stop("POST", "/tasks", key="check-"),
        Stop("PUT", PROGRESS),
        Stop("PUT", PROGRESS),
        Stop("POST", "/train"),
        Stop("PUT", PROGRESS),
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/finish"),
    ),
    (
        Stop("POST", "/tasks", key="task-00000-000"),
        Stop("POST", "/evaluations", key="oracle-"),
        Stop("POST", "/tasks", key="eval-"),
        Stop("POST", "/resume"),
        Stop("POST", "/propose"),
        Stop("POST", "/evaluations", key="hint-"),
        Stop("PUT", PROGRESS, 2),
    ),
    (
        Stop("PUT", PROGRESS),
        Stop("POST", "/resume"),
        Stop("PUT", PROGRESS, 3),
        Stop("POST", "/tasks", key="job-0-tasks"),
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/resume"),
        Stop("PUT", "/state/src/report-"),
    ),
    (
        Stop("PUT", "/state/src/reply-00000-001"),
        Stop("PUT", PROGRESS, 3),
        Stop("PUT", PROGRESS, 4),
        Stop("POST", "/tasks", key="hint-00000-000"),
        Stop("DELETE", "/state/src/reply-00000-000"),
        Stop("PUT", PROGRESS),
    ),
    (
        Stop("POST", "/tasks", key="task-00000-001"),
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/evaluations", key="nop-"),
        Stop("DELETE", "/state/src/reply-00000-001"),
    ),
    (
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/tasks", key="task-00000-002"),
        Stop("POST", "/resume", 2),
    ),
)


@pytest.mark.integration
@pytest.mark.parametrize("stops", RUNS_WITH_STOPS)
def test_an_attempt_after_a_stop_makes_each_task_job_and_evaluation_once(
    start: Callable[..., Rounds], stops: tuple[Stop, ...]
) -> None:
    # With this seed, the third task alone is held out.
    rounds = start(count=3, eval_fraction=0.5, split_seed=28)
    rounds.script_stops.add(*stops)
    rounds.play({FIRST: (0.0, 0.5)})
    while rounds.run_state()[0] == "running":
        rounds.step()
    assert rounds.stops == len(stops) and rounds.run_state() == ("finished", "1 generations ended")
    assert len(rounds.designer.prompts) == 3
    assert len(rounds.component.submitted) == 1
    assert sorted(rounds.lab.rollouts) == sorted(
        [(arm, name) for arm in ("oracle", "nop") for name in (FIRST, SECOND, THIRD)]
        + [("hint", FIRST), ("hint", SECOND)]
    )
    assert rounds.dispatcher.data.store is not None
    owned = rounds.dispatcher.data.store.query(SCENARIO, ItemFilter(kind="task"), content=False)
    assert sorted(task_name(item.item_id) for item in owned) == sorted([FIRST, SECOND, THIRD, FIRST, SECOND])
    assert [entry["score"] for entry in rounds.report(0)["proposals"]] == [0.75, 0.5, None]
    assert rounds.serving() != rounds.designer.writers[0]


# ------------------------------------------------------------------------------------------------ the size of the state


@pytest.mark.integration
def test_the_state_values_stay_within_reefs_limit(start: Callable[..., Rounds]) -> None:
    # Each character takes 12 bytes of JSON.
    grin = "\U0001f600"
    extra: dict[str, Any] = {grin * 5000: "x"}
    refused = [chat(reply(port, **extra)) for port in range(3)]
    accepted = [chat(reply(port, instruction=f"{port} {grin * 3000}")) for port in range(3)]
    too_long = chat(reply(99, instruction="\x00" * 200_000))
    with OutsideModel(*refused, *accepted, too_long) as model:
        rounds = start(**of_outside(model, count=7, job_tasks=7))
        rounds.play()
        report = rounds.report(0)
        assert "more than 1000000 bytes" in report["proposals"][-1]["refusal"]
        assert all(len(entry["refusal"]) == 400 for entry in report["proposals"][:3])
        # A report of the most proposals, each with the longest entry of these, fits.
        longest = [max(len(json.dumps(entry)) for entry in report[name]) for name in ("proposals", "experience")]
        assert len(report["experience"]) == 3 and 64 * sum(longest) < 1 << 20


# ------------------------------------------------------------------------------------------------------- the config


REFUSED_CONFIGS: tuple[tuple[dict[str, Any], str], ...] = (
    ({"skills": "inspection"}, "skills lists names"),
    ({"skills": ["Repair"]}, "skills lists names"),
    ({"difficulty": "extreme"}, "difficulty is one of"),
    ({"generations": 0}, "generations is at least 1"),
    ({"count": 65}, "count is from 1 to 64"),
    ({"hint_concurrency": 0}, "hint_concurrency are at least 1"),
    ({"hint_agent_options": {"max_turns": 0}}, "max_turns of hint_agent_options is int from 1 to 1000"),
    ({"hint_agent_options": {"max_turns": True}}, "max_turns of hint_agent_options is int from 1 to 1000"),
    ({"hint_agent_options": {"temperature": 2.5}}, "temperature of hint_agent_options is float from 0 to 2"),
    ({"hint_agent_options": {"enable_summarize": 0}}, "enable_summarize of hint_agent_options is true or false"),
    ({"hint_agent_options": {"score_full_context": True}}, "needs enable_summarize false"),
    ({"hint_agent_options": {"llm_kwargs": {}}}, "hint_agent_options is an object of"),
    ({"eval_fraction": 1.5}, "eval_fraction is from 0 to 1"),
    ({"model_timeout_s": 7200}, "at most 3000"),
    ({"model_options": ["max_tokens"]}, "model_options is an object"),
)


@pytest.mark.integration
def test_a_config_that_cannot_run_fails_the_round_with_its_reason(start: Callable[..., Rounds]) -> None:
    rounds = start()
    work = RECIPE_ROUND_KIND_CONTRACT.payload_of(rounds.take())
    for config, error in REFUSED_CONFIGS:
        failed = rounds.run_attempt(work, config)
        assert failed.returncode != 0 and error in failed.stderr, (config, failed.stderr)
    # Empty, not absent: the developer may have exported the variable.
    rounds.environ["REEF_MODELS_URL"] = ""
    failed = rounds.run_attempt(work, {"model": "writer"})
    assert failed.returncode != 0, "a model of the deployment file needs its URL"
    assert "'writer' names a model of inference.models in the deployment file" in failed.stderr
    assert rounds.progress() == {}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "missing"), [({"description": " "}, "a description"), ({"description": None}, "a description")]
)
def test_a_run_without_a_required_key_ends_in_its_first_round_with_the_reason(
    start: Callable[..., Rounds], config: dict[str, Any], missing: str
) -> None:
    rounds = start(**config)
    rounds.step()
    state, reason = rounds.run_state()
    assert state == "finished" and reason is not None and reason.startswith(f"config needs {missing}: ")


@pytest.mark.integration
def test_the_training_example_fits_one_batch_and_uses_the_same_agent_for_every_hint() -> None:
    config = json.loads((EXAMPLE / "config.json").read_text())
    rollout = config["job_parameters"]["rollout"]
    assert rollout["agent"]["name"] == "terminus-2"
    fields = rollout["agent"]["kwargs"]["llm_kwargs"]["extra_body"]
    assert fields == {"chat_template_kwargs": config["hint_agent_options"]}
    # One optimizer step takes the rollouts of whole tasks, and a job fills it.
    options = yaml.safe_load((EXAMPLE / "serve.yaml").read_text())["training"]["options"]
    assert options["batch-size"] == config["job_tasks"] * rollout["rollouts_per_task"]

    from reef.control.recipe.directory import check_config_keys
    from reef.core.recipe_rounds.manifest import read_recipe_manifest

    manifest = read_recipe_manifest(RECIPE)
    check_config_keys(manifest, config)
    assert config["job_tasks"] > 0 and rollout["rollouts_per_task"] > 0
    assert config["count"] % config["job_tasks"] == 0
