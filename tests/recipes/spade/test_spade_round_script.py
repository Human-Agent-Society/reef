"""The round script of the SPADE recipe directory, run as Reef runs it: the Designer's prompts and the tasks of its
replies, the checks, the jobs, the plays with the hint and the reports, as the recipe classes make them."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import os
import random
import re
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from aiohttp import web
from tests.recipes.spade.rounds import RECIPE, SCENARIO, Rounds, ScoringLab, reply, task_name
from tests.support.polling import wait_until
from tests.support.script_stops import Stop
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving
from tests.support.task_service_stubs import StandInGenerator, generator_state

from recipes.beta.spade import SpadeTaskGenerator
from reef.control.operations import recipe_evaluations, recipe_tasks
from reef.control.operations.recipe_actions import ActionConflictError
from reef.control.scenario.scenario import Scenario
from reef.core.errors import CommitPendingError
from reef.core.tasks.harbor import write_harbor_task
from reef.harness.harbor.rollouts import RolloutRow
from reef.inference.startup import StartupFailedError
from reef.protocol.samples.generator import DesignerRequest, OracleResult, TaskGenerationRequest
from reef.samples.generated_tasks import generation as generation_module
from reef.samples.generated_tasks.generation import (
    GenerationJob,
    GenerationRunner,
    generation_receipt,
    rollout_results,
)
from reef.samples.generated_tasks.results import TaskRolloutResult
from reef.samples.generator import designer as reef_designer
from reef.samples.generator import harbor
from reef.samples.generator.client import ProposedTask
from reef.samples.generator.designer import Designer, DesignerAnswer
from reef.samples.generator.server import ProposalJob
from reef.samples.generator.wire import task_from_document
from reef.storage.data.queries import ItemFilter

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
        monkeypatch.delitem(importlib.sys.modules, name, raising=False)
    yield importlib.import_module("designer")
    for name in ("designer", "experience"):
        importlib.sys.modules.pop(name, None)


# ------------------------------------------------------------------------------------------------ the recipe classes


class ScriptedDesigner(Designer):
    """Answers with ``replies`` in turn, and keeps the prompt of each call."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def answer(self, messages, *, scenario, model, tags) -> DesignerAnswer:
        self.prompts.append(messages[1]["content"])
        return DesignerAnswer(self.replies.pop(0), f"designer-{len(self.prompts)}")

    def report(self, record_id, *, scenario, score, metadata) -> str:
        raise AssertionError("the generator reports in memory")


class ClassesGenerator(StandInGenerator):
    """The generator process of the recipe classes: its proposals and checks are Reef's own, over a scripted Designer
    and the scores of ``lab``."""

    def __init__(self, root: Path, designer: ScriptedDesigner, lab: ScoringLab) -> None:
        super().__init__(root)
        self.designer, self.lab = designer, lab

    async def propose(self, request: DesignerRequest, *, scenario, generation, index, tags, model=None):
        job = ProposalJob(
            self.designer, request, scenario=scenario, model="active", generation=generation, index=index, tags=tags
        )
        made = await job.run()
        task = None if made["task"] is None else task_from_document(made["task"])
        return ProposedTask(record_id=str(made["record_id"]), task=task, refusal=str(made["refusal"]))

    async def check(self, task_path: Path) -> OracleResult:
        return harbor.oracle_check(task_path, harbor="harbor")

    async def run_rollouts(self, task_path, **arguments):
        self.rewards["hint"] = list(self.lab.scores.get(("hint", task_path.name)) or (1.0,))
        return await super().run_rollouts(task_path, **arguments)


class ClassesRun:
    """The generations of the recipe classes, with the replies, the scores and the rewards of a run of the script."""

    def __init__(
        self,
        root: Path,
        replies: Sequence[str],
        lab: ScoringLab,
        monkeypatch: pytest.MonkeyPatch,
        **generator: Any,
    ) -> None:
        def agent(task_path: Path, name: str, jobs_path: Path, **_: Any) -> harbor.TrialOutcome:
            scores = lab.scores.get((name, task_path.name)) or (1.0 if name == "oracle" else 0.0,)
            return harbor.TrialOutcome(reward=scores[0], exception=None)

        monkeypatch.setattr(harbor, "run_harbor_agent", agent)
        self.designer = ScriptedDesigner(replies)
        self.service = ClassesGenerator(root / "tasks", self.designer, lab)
        self.state = generator_state(root / "state", SCENARIO)
        self.runner = GenerationRunner(
            SCENARIO,
            self.state.store,
            SpadeTaskGenerator(
                scenario=SCENARIO, generator_client=self.service, state=self.state, served_model="active", **generator
            ),
            description=DESCRIPTION,
            generation_attempts=1,
            generation_failure_limit=1,
            generation_deadline_seconds=60,
            eval_fraction=0.0,
            split_seed=0,
            validation_concurrency=1,
        )

    def play(self, generation: int, rewards: Mapping[str, Sequence[float]]) -> tuple[list[str], dict[str, Any]]:
        """Run a generation: the names of its train tasks in order, and its report."""
        outcome = asyncio.run(self.runner.run(GenerationJob(generation_receipt(generation), generation)))
        assert outcome.is_complete, outcome.error  # type: ignore[union-attr]
        names = [task.metadata["task"]["name"] for task in outcome.tasks]  # type: ignore[union-attr]
        for name in names:
            own = tuple(rewards.get(name, (0.0, 1.0)))
            failed = {} if own else {"error": "no rollout of the task ran", "infrastructure_failure": True}
            self.runner.save_result(TaskRolloutResult(name, own, **failed))
        assert asyncio.run(self.runner.deliver_results()) == "" and set(names) <= set(
            rollout_results(self.state.store)
        )
        document = self.state.read(f"report/{generation:05d}")
        assert document is not None
        return names, json.loads(document)


def without_nonces(prompt: str) -> str:
    return re.sub(r"\[(BEGIN|END) (.*?) [0-9a-f]{8}", r"[\1 \2", prompt)


@pytest.mark.integration
def test_the_generations_are_those_of_the_recipe_classes(
    start: Callable[..., Rounds], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generations = 3
    skills = ("inspection", "repair")
    replies = [
        *(reply(1), "no json here", reply(2), reply(3, hint=False), reply(4), reply(5)),
        *(reply(1), reply(6), reply(7), reply(8, instruction="too short"), reply(9), reply(10)),
        *(reply(port) for port in range(11, 17)),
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
    settings = {"count": 6, "hint_plays": 2, "difficulty": "hard", "turn_limit": 9}
    grounding = "how a cron table works " * 300

    rounds = start(
        replies,
        lab,
        generations=generations,
        skills=list(skills),
        grounding=grounding,
        eval_fraction=0.2,
        split_seed=74,
        **settings,
    )
    rounds.play(rewards, generations=generations, most=60)
    splits = {
        entry["name"]: entry["split"]
        for g in range(generations)
        for entry in rounds.report(g)["proposals"]
        if entry["split"]
    }
    assert [names.index(name) for name, split in splits.items() if split == "eval"] == [11, 13]
    # The classes draw the split from the ID of the Designer's record, which a round does not leave.
    monkeypatch.setattr(generation_module, "assigned_split", lambda _store, task, **_: splits[task.name])
    classes = ClassesRun(
        tmp_path / "classes", replies, lab, monkeypatch, grounding=grounding, skills=skills, **settings
    )
    old = [classes.play(generation, rewards) for generation in range(generations)]

    assert list(map(without_nonces, rounds.designer.prompts)) == list(map(without_nonces, classes.designer.prompts))
    assert "Mastered without any hint" in classes.designer.prompts[-1], "the comparison covers each band"
    jobs = [[task_name(task) for task in job] for job in rounds.component.tasks]
    expected = [trained[at : at + 2] for trained, _ in old for at in range(0, len(trained), 2)]
    assert [sorted(job) for job in jobs] == [sorted(job) for job in expected]
    reported = iter(classes.service.reports)
    for generation, (_, document) in enumerate(old):
        report = rounds.report(generation)
        assert report["error"] == document["error"] == ""
        renamed = {"without_hint": "return_without_hint", "with_hint": "return_with_hint"}
        assert report["experience"] == [
            {
                "name": record["name"],
                "skill": record["skill"],
                **{new: pytest.approx(record[former]) for new, former in renamed.items()},
                "instruction": record["instruction_excerpt"],
            }
            for record in document["experience"]
        ]
        measures = {measure["name"]: measure for measure in document["tasks"]}
        for new, former in zip(report["proposals"], document["proposals"], strict=True):
            copied = "duplicate of a task" in former["refusal"]
            assert new["refusal"] == (
                "reply refused: its task is a copy of an earlier one" if copied else former["refusal"]
            )
            assert new["skill"] == former["skill"] and new["could_not_run"] == former["infrastructure_failure"]
            if new["split"] is not None:
                assert new["split"] == former["split"]
            if former["designer_report_id"]:
                sent = next(reported)
                assert new["score"] == pytest.approx(sent["score"])
                assert sent["record_id"] == former["designer_record_id"]
            else:
                assert new["score"] is None
            if former["task_name"] in measures:
                measure = measures[former["task_name"]]
                assert (new["regret"], new["outcome"]) == (pytest.approx(measure["regret"]), measure["outcome"])
                assert new["rollouts"] == [len(measure["plain_rewards"]), len(measure["hint_rewards"])]
    assert next(reported, None) is None


SOUND = json.loads(reply(1).split("```json\n")[1].split("\n```")[0])


def with_file(section: str, path: str, text: object) -> str:
    return reply(1, **{section: {**SOUND[section], path: text}})


def with_dockerfile(text: str) -> str:
    return with_file("environment", "Dockerfile", text)


TMUX = "FROM python:3.12-slim\nRUN apt-get install -y tmux\n"
REPLIES = {
    "sound": reply(1),
    "without a hint": reply(1, hint=False),
    "a hint over lines": reply(1, hint="look\n  under /var"),
    "windows line ends": with_file("tests", "check.py", "a\r\nb\r\n"),
    "more files": with_file("environment", "conf/app/a.conf", "x = 1\n"),
    "a real line break in a string": reply(1).replace("\\nRUN", "\nRUN"),
    "a file that a glob copies": reply(
        1, environment={"Dockerfile": TMUX + 'COPY *.conf /etc/\nCOPY ["a.conf", "/etc/"]\n', "a.conf": "x"}
    ),
    "flags before the words": with_dockerfile(TMUX + "COPY --chown=1:1 --chmod=755 a.conf /etc/\n"),
    "a stage and a URL": with_dockerfile(TMUX + "COPY --from=other /a /a\nADD https://x.test/a /a\n"),
    "a continued line": with_dockerfile(
        "FROM ubuntu:24.04\nRUN apt-get update && \\\n  # why\n  apt-get install tmux\n"
    ),
    "empty": "  ",
    "no json": "I cannot do this.",
    "not valid json": '```json\n{"instruction": }\n```',
    "an unknown key": reply(1, notes="x"),
    "no instruction": reply(1, instruction=" "),
    "a short instruction": reply(1, instruction="do it"),
    "an instruction that is no text": reply(1, instruction=3),
    "no verifier": reply(1, tests={}),
    "a verifier without a reward": reply(1, tests={"test.sh": "exit 0\n"}),
    "a solution without a command": reply(1, solution={"solve.sh": "# nothing\n"}),
    "files that are no object": reply(1, environment=["Dockerfile"]),
    "a file that is no text": with_file("tests", "a.json", {"a": 1}),
    "a path above the task": with_file("tests", "../a", "x"),
    "a path of five levels": with_file("tests", "a/b/c/d/e", "x"),
    "a hint among the files": with_file("solution", "hint.txt", "x"),
    "a hint that is no text": reply(1, hint=["x"]),
    "a lone surrogate": reply(1, hint="\ud83d"),
    "a heredoc": with_dockerfile(TMUX + "RUN cat <<EOF > /a\nhello\nEOF\n"),
    "a Dockerfile without FROM": with_dockerfile("RUN install tmux\n"),
    "a Dockerfile without tmux": with_dockerfile("FROM ubuntu:24.04\nRUN true\n"),
    "a missing source": with_dockerfile(TMUX + "COPY ./a.conf environment/b.conf /etc/\n"),
    "a scaffold line": with_dockerfile(TMUX + "# Install or copy over any environment dependencies here\n"),
}


@pytest.mark.unit
@pytest.mark.parametrize("text", REPLIES.values(), ids=REPLIES)
def test_a_reply_becomes_the_task_or_the_refusal_of_reefs_generator(
    text: str, designer_module: ModuleType, tmp_path: Path
) -> None:
    request = DesignerRequest(TaskGenerationRequest((), DESCRIPTION), skill="repair", difficulty="easy")
    job = ProposalJob(ScriptedDesigner([text]), request, scenario="s", model="active", generation=3, index=7, tags={})
    former = asyncio.run(job.run())
    try:
        files = designer_module.task_files(text)
    except designer_module.ReplyRefusedError as exc:
        assert former["task"] is None and former["refusal"] == f"reply refused: {exc}"
        return
    assert former["task"] is not None, former["refusal"]
    task = task_from_document(former["task"])
    path = designer_module.write_task(files, tmp_path, generation=3, index=7, skill="repair", difficulty="easy")
    written = write_harbor_task(task, tmp_path / "former")
    made, expected = (tomllib.loads((task_path / "task.toml").read_text()) for task_path in (path, written))
    # Reef's own table names the Designer's record, which the calls of a round do not leave.
    expected["metadata"].pop("reef")
    assert path.name == written.name and made == expected
    assert files == task.files and designer_module.content_hash(files) == harbor.content_hash(task)


@pytest.mark.unit
def test_a_copy_with_flags_before_a_json_list_names_its_files(designer_module: ModuleType) -> None:
    # Reef's generator reads the words of such a line, and refuses the task.
    line = 'COPY --chown=1:1 --chmod=755 ["a.conf", "b c.conf", "/etc/"]'
    assert designer_module.copy_sources(line) == ["a.conf", "b c.conf"]
    assert designer_module.copy_sources('COPY --from=other ["a.conf", "/etc/"]') == []
    environment = {"Dockerfile": f"{TMUX}{line}\n", "a.conf": "x"}
    with pytest.raises(designer_module.ReplyRefusedError, match=r"b c\.conf"):
        designer_module.task_files(reply(1, environment=environment))


@pytest.mark.unit
def test_a_copy_source_names_its_file_in_each_spelling_that_docker_takes(designer_module: ModuleType) -> None:
    context = ["Dockerfile", "a.conf", "conf/app/b.conf"]
    present = "././a.conf /a.conf conf conf/ conf/. ./conf//app/ conf/./app/b.conf conf/../a.conf . / *.conf co?f"
    missing = ["../a.conf", "conf/../../a.conf", "..", "../*.conf", "b.conf", "conf/a.conf", "app", "*.txt"]
    dockerfile = f"FROM x\nCOPY {present} /x/\nADD {' '.join(missing)} /y/\n"
    assert designer_module.missing_copy_sources(dockerfile, context) == missing


@pytest.mark.unit
@pytest.mark.parametrize(
    ("line", "sources"),
    [
        ("COPY [abc].txt /app/", ["[abc].txt"]),
        ('COPY ["a.conf", 1, "/app/"]', ["[a.conf,", "1,"]),
        ("COPY\ta.conf\t/app/", ["a.conf"]),
        ("copy \"a.conf\" 'b.conf' /app/", ["a.conf", "b.conf"]),
        ("COPY https://x.test/a /app/", ["https://x.test/a"]),
        ("ADD https://x.test/a b /app/", ["b"]),
        ("ADD --from=other a /app/", ["a"]),
        ("COPY", []),
        ("", []),
    ],
)
def test_no_form_of_a_copy_skips_the_check_of_its_sources(
    line: str, sources: list[str], designer_module: ModuleType
) -> None:
    assert designer_module.copy_sources(line) == sources


@pytest.mark.unit
def test_a_wildcard_matches_as_docker_does(designer_module: ModuleType) -> None:
    context = ["Dockerfile", "a.conf", "conf/b.txt"]
    present = "COPY [abc].conf [^xyz].conf conf/*.txt */b.txt /x/\n"
    assert designer_module.missing_copy_sources(present, context) == []
    # A star matches no slash.
    missing = "COPY [xyz].conf [^abc].conf *.txt */*/b.txt /x/\n"
    assert designer_module.missing_copy_sources(missing, context) == missing.split()[1:-1]


@pytest.mark.unit
def test_a_comment_or_a_continued_line_is_no_instruction(designer_module: ModuleType) -> None:
    def errors(dockerfile: str) -> str:
        with pytest.raises(designer_module.ReplyRefusedError) as refused:
            designer_module.task_files(with_dockerfile(dockerfile))
        return str(refused.value)

    assert "escape character" in errors("# escape=`\nFROM ubuntu:24.04\nRUN echo \\\nCOPY missing.conf /app/\n")
    assert "does not install tmux" in errors("FROM ubuntu:24.04\n# tmux\nRUN true\n")
    assert "Dockerfile" in errors("FROM ubuntu:24.04\nRUN apt-get install tmux\n\\")
    assert "needs FROM" in errors("RUN apt-get install tmux \\\nFROM ubuntu:24.04\n")


@pytest.mark.unit
def test_the_block_of_a_reply_is_the_one_that_reefs_generator_finds(designer_module: ModuleType) -> None:
    # Reef's pattern finds the block in one search, whose time grows with the square of the reply.
    pieces = ("```", "```json", "{", "}", "\n", "\r\n", " ", "\t", "a", "`")
    draw = random.Random(7)
    found = 0
    for _ in range(20_000):
        text = "".join(draw.choices(pieces, k=draw.randrange(4, 16)))
        expected = reef_designer.JSON_BLOCK.search(text)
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


@pytest.mark.unit
@pytest.mark.parametrize("text", HOSTILE_REPLIES.values(), ids=HOSTILE_REPLIES)
def test_the_parse_of_a_long_reply_takes_little_time(text: str, designer_module: ModuleType) -> None:
    began = time.process_time()
    with contextlib.suppress(designer_module.ReplyRefusedError):
        designer_module.task_files(text)
    # Each takes less than a second of CPU. A parse in the square of the length takes minutes.
    assert time.process_time() - began < 20


@pytest.mark.unit
@pytest.mark.parametrize("paths", [("a/b", "A/c"), ("a", "a/b"), ("x.sh", "X.sh"), ("a/b/c", "a/B")])
def test_paths_that_one_file_system_folds_together_are_refused(
    paths: tuple[str, str], designer_module: ModuleType
) -> None:
    text = reply(1, tests={**SOUND["tests"], **dict.fromkeys(paths, "x")})
    request = DesignerRequest(TaskGenerationRequest((), DESCRIPTION))
    job = ProposalJob(ScriptedDesigner([text]), request, scenario="s", model="active", generation=0, index=0, tags={})
    assert asyncio.run(job.run())["task"] is None
    with pytest.raises(designer_module.ReplyRefusedError, match="twice"):
        designer_module.task_files(text)


# ---------------------------------------------------------------------------------------------------- the round flow


@pytest.mark.integration
def test_a_generation_trains_serves_and_plays_its_tasks_with_their_hints(start: Callable[..., Rounds]) -> None:
    parameters = {"rollout": {"rollouts_per_task": 4}}
    rounds = start(count=3, generations=2, job_parameters=parameters)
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
    assert len([arm for arm, _ in rounds.lab.rollouts if arm == "hint"]) == 6
    assert "harbor-00000-000: without hint +0.25, with hint +1.00" in rounds.designer.prompts[3]
    # The state keeps the reports and no reply of a closed generation.
    assert rounds.state_keys() == ["progress", "report-00000", "report-00001"]


@pytest.mark.integration
def test_a_play_with_the_hint_runs_on_the_served_model_with_the_options_of_the_agent(
    start: Callable[..., Rounds],
) -> None:
    options = {"max_turns": 7, "temperature": 0.5, "enable_summarize": False}
    calls = {"enable_thinking": False, "max_reply_tokens": 900, "score_full_context": True}
    rounds = start(hint_agent_options={**options, **calls})
    first = rounds.serving()
    rounds.play()
    # The version that the last job made serves then, and answers.
    assert rounds.designer.artifact_ids[-2:] == [rounds.serving()] * 2 and rounds.serving() != first
    assert [{name: agent[name] for name in options} for agent in rounds.lab.agents] == [options] * 2
    fields = rounds.lab.agents[0]["llm_kwargs"]
    assert fields["max_tokens"] == 900
    assert fields["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.integration
def test_the_report_names_the_version_of_each_side_of_a_regret(start: Callable[..., Rounds]) -> None:
    rounds = start(job_tasks=1)
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.end_job({FIRST: (0.0, 1.0)})
    rounds.step()
    second = rounds.serving()
    # The second job ends without a version, so the first job's one serves on.
    rounds.end_job({SECOND: (0.0, 1.0)}, saves_artifact=False)
    assert "job 1 finished without an artifact" in rounds.step().stdout
    rounds.play()
    assert first != second == rounds.serving()
    assert [entry["artifacts"] for entry in rounds.report(0)["proposals"]] == [[first, second], [second, second]]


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
def test_the_tasks_of_a_failed_job_give_the_designer_no_score(start: Callable[..., Rounds]) -> None:
    rounds = start(count=2, job_tasks=1)
    while rounds.job() is None:
        rounds.step()
    first = rounds.serving()
    rounds.end_job({}, error="too many rollouts failed")
    assert "too many rollouts failed" in rounds.step().stdout
    assert rounds.serving() == first and rounds.job() == [SECOND]
    rounds.play()
    failed, played = rounds.report(0)["proposals"]
    assert (failed["could_not_run"], failed["score"], failed["refusal"]) == (True, None, "too many rollouts failed")
    assert played["score"] == 0.5 and [record["name"] for record in rounds.report(0)["experience"]] == [SECOND]


@pytest.mark.integration
def test_the_tasks_of_the_eval_split_do_not_train(start: Callable[..., Rounds]) -> None:
    rounds = start(eval_fraction=1.0, generations=2)
    rounds.play(generations=2)
    assert rounds.component.submitted == [] and rounds.run_state()[0] == "finished"
    report = rounds.report(0)
    assert [(entry["split"], entry["score"]) for entry in report["proposals"]] == [("eval", None)] * 2
    assert report["experience"] == [] and "nothing recorded yet" in rounds.designer.prompts[-1]
    store = rounds.dispatcher.data.store
    items = [item.item_id for item in store.query(SCENARIO, ItemFilter(kind="task"), content=False)]
    assert store.uses.splits(SCENARIO, SCENARIO, items) == {item: {"eval"} for item in items} and len(items) == 4


@pytest.mark.integration
@pytest.mark.parametrize("hint_plays", [0, 1])
def test_a_task_whose_reply_has_no_hint_has_no_regret(start: Callable[..., Rounds], hint_plays: int) -> None:
    rounds = start([reply(1, hint=False), reply(2, hint=False)], hint_plays=hint_plays)
    rounds.play()
    assert [(entry["score"], entry["regret"]) for entry in rounds.report(0)["proposals"]] == [(0.0, 0.0)] * 2
    assert rounds.lab.agents == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scores", "config", "error"),
    [
        ({}, {"hint_plays": 0}, ""),
        ({("hint", FIRST): None, ("hint", SECOND): None}, {}, f"the plays of {FIRST} with its hint gave no reward: "),
    ],
    ids=["no plays", "plays that fail"],
)
def test_a_task_without_a_reward_with_its_hint_is_not_measured(
    start: Callable[..., Rounds], scores: dict, config: dict[str, Any], error: str
) -> None:
    rounds = start(lab=ScoringLab(scores), generations=2, **config)
    rounds.play(generations=2)
    report = rounds.report(0)
    assert [(entry["score"], entry["regret"]) for entry in report["proposals"]] == [(None, None)] * 2
    assert [entry["outcome"] for entry in report["proposals"]] == ["frontier"] * 2
    assert report["error"].startswith(error) and bool(report["error"]) == bool(error)
    assert f"{FIRST}: without hint +0.50, with hint not measured" in rounds.designer.prompts[2]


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
    wait_until(lambda: failed(SCENARIO).state == "failed")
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
    refused = []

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
def test_a_score_outside_the_range_of_a_verifier_refuses_the_task(start: Callable[..., Rounds]) -> None:
    rounds = start(lab=ScoringLab({("oracle", FIRST): (2.0,), ("nop", SECOND): (-1.0,)}), count=3)
    rounds.play()
    assert [entry["refusal"] for entry in rounds.report(0)["proposals"]] == [
        "oracle check refused: the reference solution scored 2.0, not 1",
        "oracle check refused: doing nothing scored -1.0, below 0",
        "",
    ]


@pytest.mark.integration
def test_a_task_that_reef_does_not_take_and_a_copy_are_refused(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    register = recipe_tasks.register_tasks

    def refusing(dispatcher, credential, body, *args, **options):
        if body["key"] == "task-00000-000":
            raise ValueError("Harbor cannot load the task")
        return register(dispatcher, credential, body, *args, **options)

    monkeypatch.setattr(recipe_tasks, "register_tasks", refusing)
    rounds = start([reply(1), reply(2), reply(2)], count=3)
    rounds.play()
    refused, sound, copy = rounds.report(0)["proposals"]
    assert "Harbor cannot load the task" in refused["refusal"] and refused["score"] == 0.0
    assert sound["score"] == 0.5 and copy["refusal"] == "reply refused: its task is a copy of an earlier one"


# --------------------------------------------------------------------------------------------- a Designer outside Reef


class Trickle:
    """An answer whose body comes in small pieces and does not end for 20 seconds."""


class OutsideModel:
    """A model endpoint on a port of this host. ``answers`` holds the answer to each call in turn: a status, a text
    that is the whole body, a mapping, the JSON body, or a ``Trickle``. The last one repeats. ``keys`` holds the key of each call.
    """

    def __init__(self, *answers: int | str | Mapping[str, Any] | Trickle) -> None:
        self.answers = list(answers)
        self.keys: list[str | None] = []
        self.bodies: list[dict[str, Any]] = []
        self.redirected = 0
        app = web.Application(client_max_size=1 << 26)
        app.router.add_post("/v1/{route:.*}", self.answer)
        app.router.add_route("*", "/elsewhere", self.elsewhere)
        self.served = Served(app)
        self.url = f"http://127.0.0.1:{self.served.port}"

    async def answer(self, request: web.Request) -> web.StreamResponse:
        self.keys.append(request.headers.get("Authorization"))
        self.bodies.append({"route": request.match_info["route"], **await request.json()})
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
            headers = {"Location": f"{self.url}/elsewhere"} if answer == 302 else {}
            return web.Response(status=answer, text="the test says so", headers=headers)
        return web.Response(text=answer) if isinstance(answer, str) else web.json_response(answer)

    def __enter__(self) -> OutsideModel:
        return self

    def __exit__(self, *_: object) -> None:
        self.served.close()

    async def elsewhere(self, request: web.Request) -> web.Response:
        self.redirected += 1
        return web.json_response(chat(reply(1)))


def chat(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def of_outside(designer: OutsideModel, **config: Any) -> dict[str, Any]:
    return {
        "environ": {"DESIGNER_KEY": "sk-1"},
        "model_url": designer.url,
        "model_api_key_env": "DESIGNER_KEY",
        **config,
    }


@pytest.mark.integration
def test_a_designer_outside_reef_that_is_down_or_answers_garbage(start: Callable[..., Rounds]) -> None:
    nested, too_long = "[" * 200_000, "x" * (17 << 20)
    with OutsideModel(503, "<html>", {"choices": []}, 429, nested, too_long, chat(reply(1))) as model:
        rounds = start(**of_outside(model, count=5, model="writer", model_options={"max_tokens": 9, "model": "x"}))
        for _ in range(2):
            rounds.step()
            assert set(rounds.resume() or {}) == {"at"}
        rounds.play()
        assert [entry["refusal"] for entry in rounds.report(0)["proposals"]] == [
            *["reply refused: the reply is empty"] * 3,
            "reply refused: the answer has more than 16777216 bytes",
            "",
        ]
        assert set(model.keys) == {"Bearer sk-1"} and len(model.keys) == 7
        assert model.bodies[0]["model"] == "writer" and model.bodies[0]["max_tokens"] == 9
        assert rounds.designer.prompts == []


@pytest.mark.integration
def test_a_reply_that_trickles_ends_in_the_time_of_a_call_and_the_round_keeps_its_progress(
    start: Callable[..., Rounds],
) -> None:
    with OutsideModel(chat(reply(1)), Trickle(), chat(reply(2))) as model:
        rounds = start(**of_outside(model, count=2, model_timeout_seconds=2))
        began = time.monotonic()
        finished = rounds.step()
        # The reply sends for 20 seconds, with a piece every quarter of a second.
        assert 2 <= time.monotonic() - began < 12
        assert finished.returncode == 0 and "no whole reply in 2 seconds" in finished.stdout
        assert set(rounds.resume() or {}) == {"at"}
        assert (len(rounds.progress()["proposals"]), rounds.progress()["failures"]) == (1, 1)
        rounds.play()
        assert [entry["refusal"] for entry in rounds.report(0)["proposals"]] == ["", ""] and len(model.bodies) == 3


#: Gives the host ``two.test`` two addresses, as a ``sitecustomize`` module. A connection to each takes 5 seconds and
#: then fails.
TWO_ADDRESSES = """\
import select, socket

look_up = socket.getaddrinfo


def getaddrinfo(host, port, *arguments, **named):
    if host != "two.test":
        return look_up(host, port, *arguments, **named)
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in ("192.0.2.1", "192.0.2.2")]


class Socket(socket.socket):
    def connect(self, address):
        if address[0].startswith("192.0.2."):
            select.select([], [], [], 5)
            raise OSError("no route to the host")
        return super().connect(address)


socket.getaddrinfo, socket.socket = getaddrinfo, Socket
"""


@pytest.mark.integration
def test_the_time_of_a_call_covers_every_address_of_the_host(start: Callable[..., Rounds], tmp_path: Path) -> None:
    (tmp_path / "patched").mkdir()
    (tmp_path / "patched" / "sitecustomize.py").write_text(TWO_ADDRESSES)
    path = f"{tmp_path / 'patched'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    # A proxy of the developer would take the call in place of the host.
    environ = {"PYTHONPATH": path, "no_proxy": "*", "NO_PROXY": "*"}
    rounds = start(environ=environ, model_url="http://two.test", model_timeout_seconds=2, count=1)
    finished = rounds.step()
    # A call that went on to the second address would say that there is no route.
    assert finished.returncode == 0 and "no whole reply in 2 seconds" in finished.stdout
    assert set(rounds.resume() or {}) == {"at"}


@pytest.mark.integration
def test_a_designer_with_the_responses_api(start: Callable[..., Rounds]) -> None:
    text = {"type": "output_text", "text": reply(1)}
    with OutsideModel({"output": [{"type": "reasoning"}, {"type": "message", "content": [text]}]}) as model:
        rounds = start(**of_outside(model, count=1, model_api="responses"))
        rounds.play()
        assert rounds.report(0)["proposals"][0]["score"] == 0.5
        (body,) = model.bodies
        assert body["route"] == "responses" and body["instructions"] and body["input"][0]["role"] == "user"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "error"), [(302, "302"), (401, "401"), (400, "refused the request with status 400")]
)
def test_a_model_that_only_a_person_can_correct_fails_the_round(
    start: Callable[..., Rounds], status: int, error: str
) -> None:
    with OutsideModel(status) as model:
        rounds = start(**of_outside(model))
        stopped = rounds.step(error=error)
        # The key goes to no other host, and not into the log.
        assert model.redirected == 0 and "sk-1" not in stopped.stderr + stopped.stdout
        assert "the test says so" not in stopped.stderr + stopped.stdout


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
        rounds.play()
        report = rounds.report(0)
        assert len(report["proposals"]) == 1 and report["proposals"][0]["score"] == 0.5
        assert str(status) in report["error"] and "the test says so" not in report["error"]


@pytest.mark.integration
def test_a_model_that_stops_answering_is_waited_for_without_a_usable_task(start: Callable[..., Rounds]) -> None:
    with OutsideModel("<html>", 503, 503, chat(reply(1))) as model:
        rounds = start(**of_outside(model, count=2))
        rounds.step()
        rounds.change_progress(failures=40)
        rounds.step()
        assert set(rounds.resume() or {}) == {"at"} and rounds.progress()["failures"] == 41
        rounds.play()
        assert [entry["score"] for entry in rounds.report(0)["proposals"]] == [0.0, 0.5]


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
    owned = rounds.dispatcher.data.store.query(SCENARIO, ItemFilter(kind="task"), content=False)
    assert sorted(task_name(item.item_id) for item in owned) == sorted([FIRST, SECOND, THIRD, FIRST, SECOND])
    assert [entry["score"] for entry in rounds.report(0)["proposals"]] == [0.75, 0.5, None]
    assert rounds.serving() != rounds.designer.writers[0]


# ------------------------------------------------------------------------------------------------ the size of the state


@pytest.mark.integration
def test_the_state_values_stay_within_reefs_limit(start: Callable[..., Rounds]) -> None:
    # Each character takes 12 bytes of JSON.
    grin = "\U0001f600"
    refused = [chat(reply(port, **{grin * 5000: "x"})) for port in range(3)]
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("config", "error"),
    [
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
        ({"model_timeout_seconds": 7200}, "at most 3000"),
        ({"model_api": "other"}, "model_api is one of"),
        ({"model_url": "ftp://model"}, "model_url is an http or https URL"),
        ({"model_url": "http://model", "model_api_key_env": "ABSENT"}, "names ABSENT, which is not set"),
        ({"model_url": "http://model", "model_api_key_env": "REEF_RECIPE_TOKEN"}, "that starts with REEF_ is Reef's"),
    ],
)
def test_a_config_that_cannot_run_fails_the_round_with_its_reason(
    start: Callable[..., Rounds], config: dict[str, Any], error: str
) -> None:
    start(**config).step(error=error)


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


@pytest.mark.unit
def test_the_config_of_the_example_holds_what_its_recipe_file_sets() -> None:
    config = json.loads((EXAMPLE / "config.json").read_text())
    file = yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())["recipe"]
    samples, generator = file["samples"], file["samples"]["generator"]["config"]
    parameters = dict(file["config"]["job_parameters"])
    parameters.pop("objective")
    assert config["job_parameters"] == parameters
    assert set(config) <= set(yaml.safe_load((RECIPE / "recipe.yml").read_text())["config"])
    assert (config["description"], config["generations"]) == (samples["description"], samples["rounds"])
    assert config["job_tasks"] == file["jobs"]["buffer-size"]
    # The plays with the hint run as the training agent does.
    fields = config["job_parameters"]["rollout"]["agent"]["kwargs"]["llm_kwargs"]["extra_body"]
    assert fields == {"chat_template_kwargs": config["hint_agent_options"]}
    for name in ("count", "hint_plays", "skills"):
        assert config[name] == generator[name]
