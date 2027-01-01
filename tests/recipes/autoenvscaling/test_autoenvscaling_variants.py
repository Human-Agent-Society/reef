"""The variants of the AutoEnvScaling recipe directory: Claude Code writes them in a sandbox over many rounds. The
stand-ins of E2B and Claude Code are in ``stand_in/``."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from reef_client.client import ReefClientError

from recipes.beta.autoenvscaling.recipe.src import admission, claude
from recipes.beta.autoenvscaling.recipe.src.sandbox import task_check
from reef.control.operations import recipe_evaluations
from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.harness.harbor.rollouts import RolloutRow
from reef.storage.data.queries import ItemFilter
from tests.recipes.autoenvscaling.rounds import CLAUDE_TOKEN, E2B_KEY, RECIPE, SCENARIO, Designers, Rounds, ScoringLab
from tests.recipes.autoenvscaling.support import result_json, seed_task, write_workspace_task
from tests.support.harbor_tasks import DOCUMENT
from tests.support.polling import written_pid
from tests.support.serving import wait_for_serving

SRC = RECIPE / "src"
#: The agent that writes one task, which the script checks at its end.
PLAIN_AGENT = "write_task(9500)\n"
#: The agent that writes one task, sees its check pass, and ends.
GOOD_AGENT = "write_task(9500)\ncheck()\n"
VARIANTS = {"variant_share": 0.5, "count": 2, "job_tasks": 2, "min_job_tasks": 1}


class VariantLab(ScoringLab):
    """Scores a variant by its files: a solution that holds ``broken`` scores 0, one that holds ``no-sandbox`` never
    runs, and a task whose instruction holds ``free`` gives doing nothing 1. A seed scores as a converted one.

    ``policy`` holds the rewards of the rollouts of the policy, in the order in which they come, or None for one whose
    sandbox never starts. ``agents`` holds the agent of each of these rollouts."""

    def __init__(self, policy: Sequence[float | None] = ()) -> None:
        super().__init__()
        self.policy = list(policy)
        self.rewards: dict[str, float | None] = {}
        self.agents: list[Mapping[str, Any]] = []

    async def run_policy(self, agent: Mapping[str, Any], rollout: str) -> RolloutRow:
        if rollout not in self.rewards:
            # An evaluation runs a rollout without a score three times.
            self.rewards[rollout] = self.policy.pop(0)
            self.agents.append(agent)
        reward = self.rewards[rollout]
        if reward is None:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        request = urllib.request.Request(
            f"{agent['kwargs']['api_base']}/chat/completions",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "solve it"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        return RolloutRow(rewards={"reward": reward})

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        while not self.is_open.is_set():
            await asyncio.sleep(0.01)
        if agent.get("name") not in ("oracle", "nop"):
            return await self.run_policy(agent, key)
        row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        # A stored variant has its run's digest before its name.
        name = task_path.name.partition("-variant-")[2]
        if not name:
            return row
        self.checks[-1] = (str(agent["name"]), f"variant-{name}")
        solution = (task_path / "solution" / "solve.sh").read_text()
        if "no-sandbox" in solution:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        is_solved = "broken" not in solution
        if agent["name"] == "nop":
            is_solved = "free" in (task_path / "instruction.md").read_text()
        return RolloutRow(rewards={"reward": float(is_solved)})


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Rounds]]:
    """Starts a run whose variants ``agent`` writes: ``start(agent, seeds, parents, **config)``. ``parents`` maps a seed
    to its pass rate in a job before: the run has none of them left as a seed. ``origin`` is the seed that the parents
    name as theirs, as a variant does."""
    opened: list[Rounds] = []

    def run(
        agent: str,
        seeds: Sequence[str] = "",
        parents: Mapping[str, float] | None = None,
        origin: str = "",
        policy: Sequence[float | None] = (),
        **config: Any,
    ) -> Rounds:
        parents = {"a": 1.0} if parents is None else parents
        tasks = [replace(seed_task(ord(name)), name=name) for name in [*parents, *seeds]]
        if origin:
            tasks = [replace(task, metadata={"seed_task": origin}) for task in tasks]
        designers = Designers(tmp_path / "e2b", agent)
        rounds = Rounds(tmp_path, tasks, VariantLab(policy), designers=designers, **{**VARIANTS, **config})
        opened.append(rounds)
        if parents:
            kept = [
                {"task": name, "pass_rate": rate, "rollouts": 4, "direction": "harder" if rate > 0.5 else "simpler"}
                for name, rate in parents.items()
            ]
            write_progress(rounds, {"parents": kept, "cursor": [max(parents), max(parents)]})
        return rounds

    yield run
    for rounds in opened:
        for root in rounds.designers.roots() if rounds.designers is not None else []:
            subprocess.run(["pkill", "-f", str(root)], check=False)
        rounds.close()


def write_progress(rounds: Rounds, progress: Mapping[str, Any]) -> None:
    with rounds.dispatcher.lifecycle.access.locked(SCENARIO) as current:
        scenario_recipe_rounds(current, rounds.run.run_id).write_state("state", "progress", dict(progress))


def drain(rounds: Rounds, until: Callable[[], bool], *, most: int = 14) -> None:
    for _ in range(most):
        if until():
            return
        rounds.step()
    assert until(), (rounds.progress(), rounds.output)


def slots(rounds: Rounds) -> list[dict[str, Any]]:
    batch = rounds.progress().get("batch")
    return [] if batch is None else list(batch["variants"])


def has_job(rounds: Rounds) -> bool:
    return rounds.job() is not None and bool(rounds.progress()["job"]["filed"])


def task_of(rounds: Rounds, item: str) -> dict[str, bytes]:
    """The files of the stored task ``item``."""
    stored = rounds.store.read(SCENARIO, item)
    assert stored is not None
    return admission.files_of(rounds.store.task_path(stored))


def registered(rounds: Rounds) -> list[str]:
    """The items of the variants that the run stored."""
    items = rounds.store.query(SCENARIO, ItemFilter(kind="task"), content=False)
    return [item.item_id for item in items if "-variant-" in item.item_id]


def designers_of(rounds: Rounds) -> Designers:
    assert rounds.designers is not None
    return rounds.designers


# ------------------------------------------------------------------------------------------------------- one variant


@pytest.mark.integration
def test_a_variant_is_checked_while_its_agent_works_and_then_trains(start: Callable[..., Rounds]) -> None:
    agent = """
write_task(9500, instruction=" broken? no.")
(TASK / "solution" / "solve.sh").write_text("echo broken")
check()
write_task(9500)
check()
check("--wait", "2")
check("--wait", "9")
"""
    rounds = start(agent, "b")
    drain(rounds, lambda: has_job(rounds))
    designers = designers_of(rounds)
    printed = designers.printed()
    # The solution of the first check fails, and the second check passes. To see its result again costs no check.
    assert "the reference solution scored 0.0, not 1" in printed and '"checks_left": 5' in printed
    assert printed.count('"passed": true') == 2 and printed.count('"checks_left": 4') == 2
    assert "--wait must name a check that this run started" in printed
    checks = [check for check in rounds.lab.checks if check[1] != "b"]
    # The finished task is the one that passed, so it needs no further check.
    assert checks == [("oracle", "variant-00000"), ("oracle", "variant-00000"), ("nop", "variant-00000")]
    assert designers.events() == ["create", "run", "rename", "rename", "kill"]

    # One registration for each task that was checked.
    assert len(registered(rounds)) == 2

    # The variant trains before the seed of its batch, and nothing else of the run is in the split train.
    [variant, seed] = rounds.job() or []
    assert seed == "b" and variant.endswith("-variant-00000")
    config = tomllib.loads(task_of(rounds, variant)["task.toml"].decode())
    assert config["metadata"] == {"parent_task": "a", "variant": "harder", "seed_task": "a"}
    assert rounds.progress()["parents"] == [] and rounds.progress()["results"] == {"variant": 1}


@pytest.mark.integration
def test_a_task_that_its_agent_did_not_check_is_checked_at_the_end(start: Callable[..., Rounds]) -> None:
    rounds = start('write_task(9500)\n(TASK / "solution" / "solve.sh").write_text("echo no-sandbox")\n')
    # Without a score, the check runs three times: the sandboxes may be down.
    drain(rounds, lambda: rounds.run_state()[0] == "finished")
    assert rounds.progress()["results"] == {"variant_refused": 1}
    assert "the reference solution scored None, not 1; the trial ended with" in rounds.output
    assert "the sandbox did not start" in rounds.output
    # Each of the three runs three times in the evaluation.
    assert rounds.lab.checks == [("oracle", "variant-00000")] * 9


@pytest.mark.integration
def test_the_checks_of_a_run_are_limited(start: Callable[..., Rounds]) -> None:
    agent = """
sys.path.append(str(Path("../tools").resolve()))
from task_check import task_document, write_whole

write_task(9500, instruction=" free")
document = task_document(TASK)
document["tests"].update({"a": "a file", "a/b": "and a directory"})
write_whole(Path("../checks/1.request.json"), document)
check("--wait", "1")
write_task(9500, instruction=" free")
check()
check()
"""
    rounds = start(agent, max_checks=2)
    drain(rounds, lambda: rounds.run_state()[0] == "finished")
    printed = designers_of(rounds).printed()
    # A task that is refused before it runs uses a check too, also one that no directory can hold.
    assert "the files of the task cannot be written" in printed and '"stage": "authoring"' in printed
    assert "doing nothing scored 1.0, not below 1" in printed
    assert "all 2 checks are used; finish with the task as it stands" in printed
    assert rounds.progress()["results"] == {"variant_refused": 1}


@pytest.mark.integration
def test_the_variants_of_a_batch_are_written_one_after_the_other(start: Callable[..., Rounds]) -> None:
    agent = "write_task(9500 + len(WISH.split('(b)')))\n"
    rounds = start(agent, "c", {"a": 0.0, "b": 1.0}, count=4)
    rounds.step()
    # The newest parent comes first. A batch of 4 has at most 2 variants, and the seeds that are left.
    assert [slot["parent"]["task"] for slot in slots(rounds)] == ["b", "a"]
    assert [slot["stage"] for slot in slots(rounds)] == ["runs", "waits"]
    assert list(rounds.progress()["batch"]["seeds"]) == ["c"] and len(designers_of(rounds).roots()) == 1
    rounds.step()
    assert [slot["stage"] for slot in slots(rounds)] == ["last", "runs"]
    # The seed passed, and waits for the last variant of its batch.
    assert rounds.progress()["batch"]["seeds"] == {"c": True} and rounds.job() is None
    # Only a time opens the next round while a variant is written.
    assert set(rounds.resume() or {}) == {"at"}
    drain(rounds, lambda: has_job(rounds))
    assert [name[-14:] for name in rounds.job() or []] == ["-variant-00000", "-variant-00001"]


# ------------------------------------------------------------------------------------------------ attempts after a stop


@pytest.mark.integration
@pytest.mark.parametrize("policy", [[], [1.0, 0.0, 1.0, 0.0]], ids=("checks", "calibration"))
def test_an_attempt_after_a_stop_goes_on_with_the_variant(start: Callable[..., Rounds], policy: list[float]) -> None:
    config = {**CALIBRATED, "calibration_margin": 0.0} if policy else {}
    rounds = start(GOOD_AGENT, policy=policy, **config)
    designers = designers_of(rounds)
    # Each round stops after its first and after its second write of the state, as far as it makes two. A third stop
    # would end the run.
    stops = 0
    while not has_job(rounds):
        before = rounds.stops
        for count in (1, 2):
            if rounds.stops == before + count - 1:
                rounds.stop_after("PUT", "/state/src/progress", count)
                rounds.step()
        rounds.script_stops.waiting.clear()
        if rounds.stops == before + 2 and not has_job(rounds):
            rounds.step()
        stops += 1
        assert stops < 12, rounds.output
    assert rounds.stops >= 6 and len(rounds.lab.agents) == len(policy)  # type: ignore[attr-defined]
    check_one_variant(rounds, designers)


@pytest.mark.integration
def test_an_attempt_after_a_stop_repeats_no_call(start: Callable[..., Rounds]) -> None:
    rounds = start(GOOD_AGENT)
    designers = designers_of(rounds)
    # A stop right after each call that changes something outside, before the state knows of it.
    designers.set(stops=["create", "run", "rename", "kill"])
    rounds.step()
    rounds.step()
    assert rounds.output.count("stopped after") == 2 and len(designers.roots()) == 1
    rounds.step()
    for call in ("/tasks", "/evaluations"):
        rounds.stop_after("POST", call)
        rounds.step()
    rounds.script_stops.waiting.clear()
    drain(rounds, lambda: has_job(rounds))
    assert rounds.output.count("stopped after") == 6
    check_one_variant(rounds, designers)


def check_one_variant(rounds: Rounds, designers: Designers) -> None:
    """One sandbox, one Claude Code, one check with its two agents, and one variant that trains."""
    events = designers.events()
    assert (events.count("create"), events.count("run")) == (1, 1) and "kill" in events
    assert rounds.lab.checks == [("oracle", "variant-00000"), ("nop", "variant-00000")]
    assert '"checks_left": 5' in designers.printed() and designers.printed().count('"passed": true') == 1
    assert len(rounds.job() or []) == 1 and rounds.progress()["results"] == {"variant": 1}
    assert not any(
        (root / "end.json").exists() and not (root.parent / "killed").exists() for root in designers.roots()
    )


# --------------------------------------------------------------------------------------------- outages and the two keys


@pytest.mark.integration
def test_a_lost_sandbox_gives_its_parent_back(start: Callable[..., Rounds]) -> None:
    rounds = start("write_task(9500)\nPath('hold').touch()\nwait_for('go')\nPath('hold').unlink()\n", origin="first")
    designers = designers_of(rounds)
    rounds.step()
    # E2B that does not answer says nothing about the sandbox: the run goes on.
    designers.set(failures={"list": [["SandboxException", "HTTP 502"]] * 2})
    rounds.step()
    assert slots(rounds)[0]["stage"] == "runs" and "E2B: SandboxException: HTTP 502" in rounds.output
    assert slots(rounds)[0]["pause"] == 120
    designers.set(failures={})
    [root] = designers.roots()
    (root.parent / "killed").touch()
    rounds.step()
    progress = rounds.progress()
    assert progress["results"] == {"variant_outage": 1} and "the sandbox of the run is gone" in rounds.output
    assert [parent["task"] for parent in progress["parents"]] == ["a"] and progress["outages"] == 1
    # No seed is left, so the next round waits for the pause of the outage.
    assert progress["batch"] is None and set(rounds.resume() or {}) == {"at"}
    assert 200 < progress["outage_until"] - time.time() <= 300
    (designers.programs / "go").touch()
    drain(rounds, lambda: has_job(rounds))
    [variant] = rounds.job() or []
    assert variant.endswith("-variant-00001") and rounds.progress()["outages"] == 0
    # A variant of a variant names the seed of its parent.
    assert tomllib.loads(task_of(rounds, variant)["task.toml"].decode())["metadata"]["seed_task"] == "first"


@pytest.mark.integration
def test_the_keys_are_in_no_log_and_no_state(start: Callable[..., Rounds]) -> None:
    result = result_json("error_during_execution", True, errors=[f"API Error: 401 for {CLAUDE_TOKEN}"])
    agent = f"RESULT = {json.loads(result)!r}\nwrite_task(9500, instruction=os.environ['CLAUDE_CODE_OAUTH_TOKEN'])\n"
    agent += "check()\nif not Path('../../../../bin/second').exists():\n    write_task(9500)\n"
    rounds = start(agent, parents={"a": 1.0, "b": 0.0})
    designers = designers_of(rounds)
    long = "x" * 440
    failures = {"create": [["AuthenticationException", f"{long} key {E2B_KEY} and {CLAUDE_TOKEN}"]]}
    designers.set(failures=failures)
    seen = []
    for _ in range(3):
        rounds.step()
        seen.append(rounds.progress())
    # The first sandbox did not start. In the second, a check refuses the task that holds the token.
    rounds.step()
    seen.append(rounds.progress())
    printed = designers.printed()
    assert "a file in ./task/ holds this run's credential" in printed and 'checks_left": 6' in printed
    assert "make a new token" in rounds.output
    assert rounds.lab.checks == [] and seen[-1]["results"] == {"variant_outage": 2}
    assert "(error_during_execution): API Error: 401 for [redacted]" in rounds.output
    # The third run ends with the token in its task: the task is refused, and the log says what to do.
    (designers.programs / "second").touch()
    drain(rounds, lambda: "variant_held_token" in rounds.progress()["results"])
    seen.append(rounds.progress())
    assert "make a new token" in rounds.output and rounds.lab.checks == []

    text = rounds.output + json.dumps(seen)
    assert "[redacted]" in text
    for key in (CLAUDE_TOKEN, E2B_KEY):
        # No part of a key either, where a long text was cut.
        assert not any(key[: len(key) - cut] in text for cut in range(len(key) - 8))
    # The token reaches the sandbox in the environment of its one command alone, and the key of E2B never.
    for root in designers.roots():
        assert json.loads((root.parent / "envs.json").read_text()) == {"CLAUDE_CODE_OAUTH_TOKEN": CLAUDE_TOKEN}
        own = [root / "run.json", *(root / "tools").glob("*.py"), *(root / "plugin").rglob("*.md")]
        assert not any(CLAUDE_TOKEN in path.read_text() for path in own)
        assert not any(E2B_KEY.encode() in path.read_bytes() for path in root.rglob("*") if path.is_file())


@pytest.mark.integration
def test_a_token_that_escapes_hide_is_never_registered(start: Callable[..., Rounds]) -> None:
    # json.dumps writes no letter as an escape, but the agent can, and Reef would get the token.
    agent = """
import re
sys.path.append(str(Path("../tools").resolve()))
from task_check import task_document

write_task(9500, instruction=os.environ["CLAUDE_CODE_OAUTH_TOKEN"])
text = json.dumps(task_document(TASK)).replace("sk-ant", "\\\\u0073k-ant")
assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] not in text
part = Path("../checks/part")
part.write_text(text)
part.rename("../checks/1.request.json")
check("--wait", "1")
"""
    rounds = start(agent)
    drain(rounds, lambda: rounds.run_state()[0] == "finished")
    assert "a file in ./task/ holds this run's credential" in designers_of(rounds).printed()
    assert rounds.progress()["results"] == {"variant_held_token": 1} and rounds.lab.checks == []
    assert registered(rounds) == []


@pytest.mark.integration
def test_a_request_that_is_a_link_refuses_the_variant(start: Callable[..., Rounds]) -> None:
    rounds = start("Path('../checks/1.request.json').symlink_to('/dev/zero')\ncheck('--wait', '1')\n")
    drain(rounds, lambda: rounds.run_state()[0] == "finished")
    assert "the run left a checks/1.request.json that is no file" in rounds.output
    # The agent did it, so it is no outage that brings the parent back.
    assert rounds.progress()["results"] == {"variant_refused": 1} and rounds.progress()["parents"] == []


@pytest.mark.integration
def test_a_workspace_recovers_after_external_links_are_replaced_by_local_files(tmp_path: Path) -> None:
    task = write_workspace_task(tmp_path / "workspace" / "task", 9500)
    (tmp_path / "workspace" / "notes.txt").write_text("shared")
    (task / "tests" / "notes.txt").symlink_to("../../notes.txt")
    assert "shared" in json.dumps(task_check.task_document(task))
    (tmp_path / "environ").write_text(CLAUDE_TOKEN)
    (task / "tests" / "data.txt").symlink_to(tmp_path / "environ")
    document = task_check.task_document(task)
    with pytest.raises(admission.AdmissionError, match=r"links to a file outside of the workspace: 'tests/data\.txt'"):
        admission.task_files(document)
    assert CLAUDE_TOKEN not in json.dumps(document)
    # The directory of the task is a link to the workspace, whose own files stay in it.
    alias = tmp_path / "workspace" / "alias"
    alias.symlink_to(".")
    (tmp_path / "workspace" / "instruction.md").write_text("In the workspace.")
    assert task_check.task_document(alias)["instruction"] == "In the workspace."
    (tmp_path / "workspace" / "hint.txt").symlink_to(tmp_path / "environ")
    assert "outside of the workspace: 'hint.txt'" in str(task_check.task_document(alias))

    (task / "tests" / "data.txt").unlink()
    (task / "tests" / "data.txt").write_text("local")
    repaired = admission.task_files(task_check.task_document(task))
    assert repaired["tests/data.txt"] == "local" and repaired["tests/notes.txt"] == "shared"
    assert CLAUDE_TOKEN not in json.dumps(repaired)


@pytest.mark.integration
def test_a_finished_task_that_no_code_expects_refuses_its_variant_alone(start: Callable[..., Rounds]) -> None:
    # The agent asked for no check, so this is the first time that the script reads the task.
    agent = "write_task(9500)\nwith (TASK / 'environment' / 'Dockerfile').open('a') as dockerfile:\n"
    rounds = start(agent + "    dockerfile.write('COPY ' + '[' * 100_000 + ' /x\\n')\n", "b")
    drain(rounds, lambda: has_job(rounds))
    assert rounds.job() == ["b"] and rounds.progress()["results"] == {"variant_refused": 1}


@pytest.mark.integration
def test_unreadable_text_and_reader_errors_leave_the_same_slot_ready_for_a_corrected_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SRC))
    import variants

    designer = claude.Designer(token=CLAUDE_TOKEN, api_key="k", model="opus", max_turns=1, agent_seconds=1)
    parent = ("a", {"task.toml": b'version = "1.0"\n'})
    # The part of a Variants that reads a task.
    reader = SimpleNamespace(designer=designer, parent=lambda slot: parent)
    slot = variants.new_slot(0, {"task": "a", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"})
    deep: list[Any] = []
    for _ in range(100_000):
        deep = [deep]
    with pytest.raises(variants.AdmissionError, match="the task cannot be read: RecursionError"):
        variants.Variants.admitted(reader, slot, {**DOCUMENT, "tests": deep})
    read = variants.task_files
    monkeypatch.setattr(variants, "task_files", lambda document: document["missing"])
    with pytest.raises(variants.AdmissionError, match="the task cannot be read: KeyError"):
        variants.Variants.admitted(reader, slot, dict(DOCUMENT))

    monkeypatch.setattr(variants, "task_files", read)
    admitted = variants.Variants.admitted(reader, slot, dict(DOCUMENT))
    assert tomllib.loads(admitted["task.toml"])["metadata"] == {
        "parent_task": "a",
        "variant": "harder",
        "seed_task": "a",
    }
    assert {name: value for name, value in admitted.items() if name != "task.toml"} == read(DOCUMENT)


@pytest.mark.property
def test_a_text_that_no_output_can_hold_is_printed_with_marks() -> None:
    designer = claude.Designer(token=CLAUDE_TOKEN, api_key="k", model="opus", max_turns=1, agent_seconds=1)
    # The name of a file with a byte that is no UTF-8.
    for byte in range(128, 256):
        path = (b"tests/" + bytes([byte])).decode("utf-8", "surrogateescape")
        assert designer.redacted(f"{path} {CLAUDE_TOKEN}") == "tests/? [redacted]"


@pytest.mark.integration
def test_a_run_without_variants_needs_no_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "E2B_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    manifest = read_recipe_manifest(RECIPE)
    assert manifest.src.secrets == () and manifest.src.egress == () and manifest.config["variant_share"] == 0
    rounds = Rounds(tmp_path, [seed_task(0)], ScoringLab())
    try:
        drain(rounds, lambda: has_job(rounds))
        rounds.end_job({"tmax-0": (1.0, 1.0)})
        rounds.step()
        # The seed above the band is a parent, and the run ends without a variant of it.
        assert rounds.run_state()[0] == "finished" and len(rounds.progress()["parents"]) == 1
    finally:
        rounds.close()


REFUSED_CONFIGS: tuple[tuple[dict[str, Any], str], ...] = (
    ({}, "a variant needs CLAUDE_CODE_OAUTH_TOKEN"),
    ({"variant_share": 1.5}, "variant_share 0 to 1"),
    ({"designer_concurrency": 9}, "designer_concurrency 1 to 8"),
    ({"max_checks": 0}, "max_checks, max_turns and agent_timeout_seconds are at least 1"),
    ({"jobs_per_batch": -1}, "jobs_per_batch is at least 0"),
    ({"calibration": "on"}, "calibration is off, measure or refuse"),
    ({"calibration_rollouts": 1}, "calibration_rollouts and calibration_max_rollouts are 2 to 64"),
    ({"calibration_margin": 2}, "calibration_margin is 0 to 1"),
    ({"calibration_agent": {"enable_thinkng": False}}, "calibration_agent is an object of enable_summarize,"),
)


@pytest.mark.integration
def test_a_config_of_variants_that_cannot_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "E2B_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    rounds = Rounds(tmp_path, [seed_task(0)], ScoringLab(), **VARIANTS)
    try:
        rounds.check_refused(REFUSED_CONFIGS)
    finally:
        rounds.close()


# ------------------------------------------------------------------------------------------------------ calibration

CALIBRATED = {"calibration": "refuse", "calibration_agent": {"enable_thinking": False, "max_reply_tokens": 9}}


@pytest.mark.integration
def test_the_artifact_of_a_job_waits_for_the_calibration_that_runs(start: Callable[..., Rounds]) -> None:
    # The mean of the first four rewards is on the edge of the band, so four more rollouts run. The mean of all is below
    # the band, which refuses no variant in this mode.
    policy = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    config = {**CALIBRATED, "calibration": "measure"}
    rounds = start(PLAIN_AGENT, "bcdefg", {}, refill_tasks=9, policy=policy, **config)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    parent = {"task": "b", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"}
    write_progress(rounds, {**rounds.progress(), "parents": [parent]})
    drain(rounds, lambda: bool(slots(rounds)) and slots(rounds)[0]["calibration"] is not None)
    rounds.end_job({"b": (1.0, 0.0), "c": (1.0, 0.0)})
    rounds.step()
    [slot] = slots(rounds)
    assert slot["calibration"]["rewards"] == policy[:4] and slot["calibration"]["count"] == 4
    # The policy runs the registered task, so the sandbox of the Designer is gone.
    assert not slot["is_open"]
    assert rounds.serving() == first and rounds.progress()["proposal"]["round"] is None
    # The next job trains meanwhile.
    assert has_job(rounds)
    rounds.step()
    assert rounds.serving() != first and rounds.progress()["results"]["variant"] == 1
    found = "the policy's mean reward over 8 calibration rollouts, 0.12, is below the band"
    assert f"trains, and its calibration found: {found}" in rounds.output
    # Each rollout is Reef's terminus-2 with the options, on the version that served when the calibration started.
    assert rounds.runtime.handler.artifact_ids == [first] * 8
    for agent in rounds.lab.agents:  # type: ignore[attr-defined]
        fields = agent["kwargs"]["llm_kwargs"]
        assert agent["name"] == "terminus-2" and fields["max_tokens"] == 9
        assert fields["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        ([0.5] * 4, "the policy's rewards over 4 calibration rollouts do not vary: 0.000"),
        # The rollouts without a score run once more, and are no pass rate of 0.
        ([1.0, *[None] * 6], "1 of 7 calibration rollouts gave a score, too few to measure it"),
    ],
)
def test_a_variant_that_the_calibration_refuses_does_not_train(
    start: Callable[..., Rounds], policy: list[float | None], reason: str
) -> None:
    rounds = start(PLAIN_AGENT, policy=policy, **CALIBRATED)
    drain(rounds, lambda: rounds.run_state()[0] == "finished")
    assert reason in rounds.output
    assert rounds.progress()["results"] == {"variant_refused": 1}
    assert rounds.lab.policy == []  # type: ignore[attr-defined]


@pytest.mark.integration
def test_an_artifact_that_waited_is_not_proposed_after_a_person_went_back(start: Callable[..., Rounds]) -> None:
    # The first mean of four rewards is on the edge of the band, so the calibration still runs when the job ends.
    policy = [*[0.0, 1.0, 0.0, 0.0] * 3, 1.0, 0.0, 1.0, 0.0]
    rounds = start(PLAIN_AGENT, "bcdefg", {}, refill_tasks=9, policy=policy, **CALIBRATED)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    parent = {"task": "b", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"}
    write_progress(rounds, {**rounds.progress(), "parents": [parent]})
    drain(rounds, lambda: bool(slots(rounds)) and slots(rounds)[0]["calibration"] is not None)
    rounds.end_job({"b": (1.0, 0.0), "c": (1.0, 0.0)})
    rounds.step()
    waiting = rounds.progress()["proposal"]["artifact"]
    # A person tries the artifact that waits, and goes back to the version before it.
    rounds.activate(waiting)
    rounds.step()
    assert rounds.progress()["proposal"] is None and slots(rounds)[0]["calibration"]["artifact"] == waiting
    rounds.activate(first)
    drain(rounds, lambda: "variant" in rounds.progress()["results"])
    assert rounds.serving() == first


@pytest.mark.integration
def test_a_calibration_takes_no_rewards_of_a_version_that_served_between_two_rounds(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first four rewards would refuse the variant, and the next four keep it.
    rounds = start(PLAIN_AGENT, "bcdefghi", {}, refill_tasks=9, policy=[1.0] * 4 + [1.0, 0.0, 1.0, 0.0], **CALIBRATED)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    rounds.end_job({"b": (1.0, 0.0), "c": (1.0, 0.0)})
    drain(rounds, lambda: rounds.serving() != first)
    rounds.settle()
    second, evaluate, keys = rounds.serving(), recipe_evaluations.evaluate, []

    def activate(artifact: str) -> None:
        rounds.dispatcher.serving.activate(SCENARIO, artifact, "weights")
        wait_for_serving(rounds.dispatcher, SCENARIO)

    def activating(dispatcher: Any, evaluations: Any, credential: Any, body: Any) -> Any:
        is_first = "-calibration-" in body["key"] and not keys
        if is_first:
            # After the round opened, and before its evaluation starts.
            activate(first)
        stored = evaluate(dispatcher, evaluations, credential, body)
        if "-calibration-" in body["key"]:
            keys.append(body["key"])
        return stored

    monkeypatch.setattr(recipe_evaluations, "evaluate", activating)
    parent = {"task": "b", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"}
    write_progress(rounds, {**rounds.progress(), "parents": [parent]})
    drain(rounds, lambda: bool(keys))
    rounds.settle()
    activate(second)
    drain(rounds, lambda: "variant" in rounds.progress()["results"])
    assert "starts again: it ran on" in rounds.output and "variant_refused" not in rounds.progress()["results"]
    assert rounds.runtime.handler.artifact_ids[-8:] == [first] * 4 + [second] * 4


@pytest.mark.integration
def test_an_attempt_after_a_stop_does_not_undo_what_a_person_activated(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    rounds = start(GOOD_AGENT, "abcd", {}, refill_tasks=9)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    rounds.end_job({"a": (1.0, 0.0), "b": (1.0, 0.0)})
    rounds.step()
    second = rounds.serving()
    rounds.settle()
    rounds.end_job({"c": (1.0, 0.0), "d": (1.0, 0.0)})
    assert second != first
    rounds.stop_after("POST", "/propose")
    step_loop = rounds.step_loop

    def activate_then_step() -> None:
        # The attempt stopped, and the next one is not open yet.
        if rounds.stops:
            monkeypatch.setattr(rounds, "step_loop", step_loop)
            rounds.activate(first)
        step_loop()

    monkeypatch.setattr(rounds, "step_loop", activate_then_step)
    rounds.step()
    rounds.script_stops.waiting.clear()
    rounds.step()
    assert "is not proposed: a person activated another one since" in rounds.output
    assert rounds.serving() == first


class AnsweringReef:
    """A Reef whose answer to each ``evaluate`` is the next one of ``answers``: a refusal, None while the evaluation
    runs, the scores of its rollouts, or the error of one that ran none. ``keys`` holds the key of each call.
    ``artifacts`` holds the version of each evaluation that a call started, by key: ``serving`` at its first call, which
    is None for a Reef that names none."""

    def __init__(self, *answers: ReefClientError | list[float] | str | None) -> None:
        self.answers = list(answers)
        self.keys: list[str] = []
        self.round = SimpleNamespace(serving_artifact="v1")
        self.serving: str | None = None
        self.artifacts: dict[str, str | None] = {}

    def evaluate(self, *, key: str, model: str, harness: str, rollouts_per_task: int, **_: Any) -> SimpleNamespace:
        assert (model, harness) == ("active", "terminus-2")
        self.keys.append(key)
        answer = self.answers.pop(0)
        if isinstance(answer, ReefClientError):
            raise answer
        artifact = self.artifacts.setdefault(key, self.serving)
        if answer is None:
            return SimpleNamespace(ended=False)
        if isinstance(answer, str):
            return SimpleNamespace(ended=True, model_artifact_id=artifact, tasks=[], error=answer)
        assert len(answer) == rollouts_per_task
        rollouts = [{"score": score, "error": None} for score in answer]
        return SimpleNamespace(ended=True, model_artifact_id=artifact, tasks=[{"rollouts": rollouts}])


@pytest.fixture
def calibrating(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Any, dict[str, Any], Callable[[], str]]]:
    """A slot that starts its calibration on an ``AnsweringReef`` with ``answers``: the Reef, the slot, and a call that
    takes the slot one step on and returns its stage."""
    monkeypatch.syspath_prepend(str(SRC))
    import variants
    from calibration import CalibrationRule
    from pool import Band

    def start(*answers: Any, is_refusing: bool = True) -> tuple[Any, dict[str, Any], Callable[[], str]]:
        reef = AnsweringReef(*answers)
        rule = CalibrationRule(4, 8, 0.0, 0.1, Band(0.25, 0.75), is_refusing, {})
        designer = claude.Designer(token=CLAUDE_TOKEN, api_key="k", model="opus", max_turns=1, agent_seconds=1)
        made = variants.Variants(
            reef, designer, "run", max_checks=1, references=None, is_refusing=False, calibration=rule
        )
        slot = variants.new_slot(0, {"task": "a", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"})
        slot.update(stage="calibrates", passed={"digest": "d", "task": "t", "benchmark": "b"})

        def step() -> str:
            slot["after"] = 0.0
            made.step(slot, may_calibrate=True)
            return str(slot["stage"])

        return reef, slot, step

    return start


NOT_READY = ReefClientError(
    409,
    json.dumps(
        {
            "error": {
                "code": "model_not_ready",
                "message": "scenario 's' does not serve its active artifact v1 yet",
                "retryable": True,
                "details": {},
            },
            "request_id": "0" * 32,
        }
    ),
    "application/json",
)


@pytest.mark.integration
def test_each_readiness_wait_reuses_the_key_until_success_or_the_exact_attempt_limit(
    calibrating: Callable[..., Any],
) -> None:
    for waits in (1, 2, 12, 24):
        reef, slot, step = calibrating(*[NOT_READY] * waits, [1.0, 0.0, 1.0, 0.0])
        for expected in range(1, waits + 1):
            assert step() == "calibrates"
            pending = slot["calibration"]
            assert (pending["rewards"], pending["asked"], pending["waits"]) == ([], 0, expected)
            snapshot = json.loads(json.dumps(slot))
            slot.clear()
            slot.update(snapshot)
        assert step() == "ended" and slot["result"] == "variant"
        assert len(reef.keys) == waits + 1 and len(set(reef.keys)) == 1
    # A version that never loads ends the wait.
    reef, slot, step = calibrating(*[NOT_READY] * 30)
    assert [step() for _ in range(25)] == ["calibrates"] * 24 + ["ended"]
    assert len(reef.keys) == 25 and slot["result"] == "variant_refused" and "model_not_ready" in slot["reason"]

    # Any other conflict is an error of the script.
    _, _, step = calibrating(ReefClientError(409, "action_conflict: the run used the key for another request"))
    with pytest.raises(ReefClientError, match="action_conflict"):
        step()

    # The legacy plain-text prefix also waits on rollback to an older Control.
    legacy = ReefClientError(409, "model_not_ready: scenario 's' does not serve its active artifact v1 yet")
    _, slot, step = calibrating(legacy, [1.0, 0.0, 1.0, 0.0])
    assert step() == "calibrates" and slot["calibration"]["waits"] == 1

    assert step() == "ended" and slot["result"] == "variant"


@pytest.mark.integration
def test_a_round_switch_discards_partial_scores_and_resumes_the_new_attempt_after_serialization(
    calibrating: Callable[..., Any],
) -> None:
    reef, slot, step = calibrating([1.0, None, None, 1.0], None, None, [1.0, 0.0, 0.0, 0.0], [1.0] * 4)
    assert step() == "calibrates" and slot["calibration"]["rewards"] == [1.0, 1.0]
    reef.round.serving_artifact = "v2"
    assert step() == "calibrates" and slot["calibration"]["rewards"] == []
    deadline = slot["calibration"]["until"]
    snapshot = json.loads(json.dumps(slot))
    slot.clear()
    slot.update(snapshot)
    assert slot["calibration"]["until"] == deadline
    # The mean of the first four, 0.25, is on the edge: four more run, all with the new version.
    assert step() == "ended" and slot["result"] == "variant"
    first, retry, started, again, extra = reef.keys
    assert started == again and len({first, retry, started, extra}) == 4
    assert first.endswith("-0") and retry == f"{first[:-1]}1" and extra == f"{started[:-1]}1"

    assert not reef.answers


@pytest.mark.integration
def test_a_replayed_mismatched_answer_reuses_the_evaluation_and_the_new_version_recovers(
    calibrating: Callable[..., Any],
) -> None:
    # A person activates v2 after the round opened with v1.
    reef, slot, step = calibrating([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0])
    reef.serving = "v2"
    saved = json.dumps(slot)
    assert step() == "calibrates" and slot["after"] > time.time()
    until = slot["calibration"]["until"]
    assert (slot["calibration"]["artifact"], slot["calibration"]["rewards"]) == ("v2", [])
    # The next round opens with v2, and its rollouts run there.
    reef.round.serving_artifact = "v2"
    assert step() == "ended" and slot["result"] == "variant" and len(set(reef.keys)) == 2

    # An attempt after a stop reads the same evaluation, so it decides the same.
    reef.answers, reef.round.serving_artifact = [[1.0, 0.0, 1.0, 0.0]], "v1"
    slot.clear()
    slot.update(json.loads(saved))
    assert step() == "calibrates" and reef.keys[2] == reef.keys[0]
    assert slot["calibration"]["artifact"] == "v2" and slot["calibration"]["until"] >= until

    reef.round.serving_artifact = "v2"
    reef.answers = [[1.0, 0.0, 1.0, 0.0]]
    assert step() == "ended" and slot["result"] == "variant"
    assert reef.keys[2:] == reef.keys[:2]


@pytest.mark.property
def test_every_sequence_of_round_and_answer_switches_preserves_the_original_deadline(
    calibrating: Callable[..., Any],
) -> None:
    from itertools import product

    for seen in product((False, True), repeat=4):
        reef, slot, step = calibrating(*(None if visible else [1.0, 0.0, 1.0, 0.0] for visible in seen))
        ends = set()
        for number, is_seen in enumerate(seen):
            reef.round.serving_artifact = f"v{2 * number}"
            reef.serving = reef.round.serving_artifact if is_seen else f"v{2 * number + 1}"
            assert step() == "calibrates"
            assert slot["calibration"]["rewards"] == []
            ends.add(slot["calibration"]["until"])
        assert len(ends) == 1 and len(set(reef.keys)) == 4
        slot["calibration"]["until"] = time.time()
        reef.round.serving_artifact = reef.serving = "v9"
        # No more rollouts start.
        assert step() == "ended" and "did not end in time" in slot["reason"] and len(reef.keys) == 4


@pytest.mark.property
def test_a_replayed_calibration_reuses_its_key_only_for_the_same_version(calibrating) -> None:
    from itertools import product

    for history in product(("v1", "v2", "v3"), repeat=3):
        reef, slot, step = calibrating(*[None] * len(history))
        saved = json.dumps(slot)
        keys = {}
        for version in history:
            slot.clear()
            slot.update(json.loads(saved))
            reef.round.serving_artifact = version
            assert step() == "calibrates"
            assert keys.setdefault(version, reef.keys[-1]) == reef.keys[-1]
            assert len(set(keys.values())) == len(keys)


@pytest.mark.property
def test_expired_calibrations_only_accept_decisive_results_from_the_open_request(calibrating) -> None:
    from itertools import product

    for answer in (None, NOT_READY, *product((0.0, 1.0), repeat=4)):
        late = list(answer) if isinstance(answer, tuple) else answer
        reef, slot, step = calibrating(None, late, [1.0] * 4)
        assert step() == "calibrates"
        slot["calibration"]["until"] = time.time()
        assert step() == "ended"
        assert len(reef.keys) == 2 and len(set(reef.keys)) == 1
        passed = sum(late) if isinstance(late, list) else None
        if passed == 2:
            assert slot["result"] == "variant"
        else:
            assert slot["result"] == "variant_refused"
            if passed in (0, 4):
                assert "the band" in slot["reason"]
            else:
                assert "did not end in time" in slot["reason"]


@pytest.mark.property
def test_measurement_and_enforcement_agree_on_the_calibration_failure(calibrating, capsys) -> None:
    failures = (
        ([ReefClientError(400, "the scenario serves no model")], "the policy cannot run it"),
        ([[1.0] * 4], "is above the band"),
        ([[0.0] * 4], "is below the band"),
        ([None, None], "did not end in time"),
        (["the service has no sandboxes", "the same again"], "0 of 8 calibration rollouts gave a score"),
    )
    for answers, found in failures:
        for enforcing in (True, False):
            reef, slot, step = calibrating(*answers, is_refusing=enforcing)
            if step() == "calibrates":
                slot["calibration"]["until"] = time.time()
                step()
            output = capsys.readouterr().out
            assert slot["stage"] == "ended"
            if enforcing:
                assert slot["result"] == "variant_refused"
                diagnostic = slot["reason"]
            else:
                assert (slot["result"], slot["task"]) == ("variant", "t")
                diagnostic = output
            assert found in diagnostic
            if isinstance(answers[0], str):
                assert len(set(reef.keys)) == 2
                assert answers[0] in diagnostic and answers[1] not in diagnostic


NO_SCORE = [None] * 4


@pytest.mark.integration
@pytest.mark.parametrize(
    ("band", "policy", "counts", "rewards", "defect"),
    [
        # A rollout without a score runs once more, also one of those near an edge.
        ((0.25, 0.75), [None, 1, 0, 1, 0], [4, 1], 4, None),
        ((0.25, 0.75), [None, 1, 0, 1, None, 1, 0, 1, 0, 1], [4, 1, 5], 8, None),
        ((0.25, 0.75), [1, 1, 1, 0, None, 1, 0, 0, None], [4, 4, 1], 7, None),
        ((0.25, 0.75), NO_SCORE * 2, [4, 4], 0, "0 of 8 calibration rollouts gave a score, too few"),
        ((0.25, 0.75), [*NO_SCORE, None, 1, None, None], [4, 4], 1, "too few to measure it: sandbox failed"),
    ],
)
def test_a_calibration_retries_only_the_unscored_rollouts(
    monkeypatch: pytest.MonkeyPatch,
    band: tuple[float | None, float | None],
    policy: list[float | None],
    counts: list[int],
    rewards: int,
    defect: str | None,
) -> None:
    monkeypatch.syspath_prepend(str(SRC))
    from calibration import CalibrationRule
    from pool import Band

    rule = CalibrationRule(4, 8, 0.15, 0.1, Band(*band), True, {})
    calibration, asked, left = rule.new("v1"), [], list(policy)
    while True:
        asked.append(calibration["count"])
        scores = [left.pop(0) if left else None for _ in range(calibration["count"])]
        if not rule.take(calibration, [{"score": score, "error": "sandbox failed"} for score in scores]):
            break
    assert asked == counts and len(calibration["rewards"]) == rewards
    assert calibration["asked"] == sum(counts)
    assert calibration["rewards"] == [score for score in policy if score is not None]
    found = rule.defect(calibration)
    assert found is None if defect is None else defect in str(found)


@pytest.mark.property
def test_calibration_takes_extra_scores_only_near_an_enabled_edge(monkeypatch) -> None:
    from itertools import product

    monkeypatch.syspath_prepend(str(SRC))
    from calibration import CalibrationRule
    from pool import Band

    # With rewards expressed in tenths, the 0.15 margin is six points in four rollouts.
    for low, high in product((None, 0.25), (None, 0.75)):
        rule = CalibrationRule(4, 8, 0.15, 0.1, Band(low, high), True, {})
        for points in product((0, 5, 7, 10), repeat=4):
            scores = [{"score": value / 10, "error": ""} for value in points]
            state = rule.new("v1")
            total = sum(points)
            extra = (low is not None and 4 <= total <= 16) or (high is not None and 24 <= total <= 36)
            assert rule.take(state, scores) is extra, (low, high, points)
            if extra:
                assert state["count"] == 4
                assert not rule.take(state, scores[::-1])
            assert state["asked"] == len(state["rewards"]) == (8 if extra else 4)
            defect = rule.defect(state)
            if low is not None and total < 10:
                assert "below the band" in defect
            elif high is not None and total > 30:
                assert "above the band" in defect
            # Population variance in tenths, compared against one squared tenth.
            elif 4 * sum(value**2 for value in points) - total**2 < 16:
                assert "do not vary" in defect
            else:
                assert defect is None, (low, high, points)


# ------------------------------------------------------------------------------------------- the batches and the jobs


@pytest.mark.integration
def test_a_deleted_seed_leaves_the_variant_of_its_job_which_is_a_parent_later(start: Callable[..., Rounds]) -> None:
    rounds = start(GOOD_AGENT, "b")
    drain(rounds, lambda: (rounds.progress().get("batch") or {}).get("seeds") == {"b": True})
    assert rounds.store.delete(SCENARIO, "b")
    drain(rounds, lambda: has_job(rounds))
    assert [name[-14:] for name in rounds.job() or []] == ["-variant-00000"]
    assert rounds.progress()["results"] == {"variant": 1, "lost": 1}
    # Outside the band, the variant is a parent too.
    [variant] = rounds.job() or []
    rounds.end_job({variant: (0.0, 0.0)})
    rounds.step()
    [slot] = slots(rounds)
    assert slot["parent"] == {"task": variant, "pass_rate": 0.0, "rollouts": 2, "direction": "simpler"}
    assert "Write a simpler task" in (designers_of(rounds).roots()[1] / "inputs" / "variant.md").read_text()


@pytest.mark.integration
def test_a_variant_that_is_held_out_leaves_the_seed_of_its_job(start: Callable[..., Rounds]) -> None:
    rounds = start(PLAIN_AGENT, "b")
    drain(rounds, lambda: bool(slots(rounds)) and slots(rounds)[0]["candidate"] is not None)
    rounds.hold_out(slots(rounds)[0]["candidate"]["task"])
    drain(rounds, lambda: has_job(rounds))
    assert rounds.job() == ["b"] and rounds.progress()["results"] == {"variant": 1, "lost": 1}


@pytest.mark.integration
def test_the_end_of_a_run_stops_the_agents_that_still_work(start: Callable[..., Rounds]) -> None:
    rounds = start("Path('hold').touch()\nwait_for('go')\n", "bcdefg", {}, refill_tasks=9)
    drain(rounds, lambda: has_job(rounds))
    parent = {"task": "b", "pass_rate": 1.0, "rollouts": 4, "direction": "harder"}
    write_progress(rounds, {**rounds.progress(), "parents": [parent], "failed_jobs": 2})
    # The variant is written while a job trains.
    drain(rounds, lambda: designers_of(rounds).events() == ["create", "run"])
    rounds.end_job({}, error="out of memory")
    rounds.step()
    assert rounds.run_state() == ("finished", "3 jobs in a row failed: out of memory")
    assert designers_of(rounds).events() == ["create", "run", "kill"]


@pytest.mark.integration
def test_the_newest_parents_take_their_share_of_the_slots(start: Callable[..., Rounds]) -> None:
    names, rewards = "abcdefg", ((1.0, 1.0), (0.5, 0.5), (0.0, 0.25), (1.0, 1.0))
    rounds = start(PLAIN_AGENT, names, {}, count=4, job_tasks=4, min_job_tasks=4, jobs_per_batch=1)
    drain(rounds, lambda: has_job(rounds))
    # The queue has room for a batch, but the job still runs.
    assert rounds.job() == ["a", "b", "c", "d"] and rounds.progress()["batch"] is None
    assert rounds.resume() == {"done": "job-0"}
    rounds.end_job(dict(zip("abcd", rewards, strict=True)))
    rounds.step()
    new = [slot["parent"] for slot in slots(rounds)]
    assert [(parent["task"], parent["direction"], parent["pass_rate"]) for parent in new] == [
        ("a", "harder", 1.0),
        ("c", "simpler", 0.125),
    ]
    assert list(rounds.progress()["batch"]["seeds"]) == ["e", "f"]
    # The third parent keeps its place for a later batch.
    assert [parent["task"] for parent in rounds.progress()["parents"]] == ["d"]
    # The next batch waits for a job of its own again.
    assert rounds.progress()["batch_jobs"] == 0


# ------------------------------------------------------------------------------------------------- the agent's time


def run_agent(tmp_path: Path, script: str, *, agent_seconds: float, total_seconds: float, **changes: str) -> Path:
    """Write a run of ``run_claude.py`` with ``script`` as Claude Code, and return its directory. ``changes`` maps a
    setting of ``run_claude.py`` to its value here."""
    root = tmp_path / "run"
    for name in ("tools", "checks", "answers", "workspace/task"):
        (root / name).mkdir(parents=True)
    changes = {"POLL_SECONDS": "0.02", **changes}
    for path in (SRC / "sandbox").glob("*.py"):
        text = path.read_text()
        for name, value in changes.items():
            text = re.sub(rf"(?m)^{name} = .*$", f"{name} = {value}", text)
        (root / "tools" / path.name).write_text(text)
    run = {
        "argv": [sys.executable, "-c", script],
        "token_variable": "TOKEN",
        "env": {},
        "agent_seconds": agent_seconds,
        "total_seconds": total_seconds,
    }
    (root / "run.json").write_text(json.dumps(run))
    return root


def supervise(root: Path) -> subprocess.Popen[bytes]:
    command = [sys.executable, str(root / "tools" / "run_claude.py")]
    return subprocess.Popen(command, env={"TOKEN": "the-token"})


def end_of(root: Path) -> dict[str, Any]:
    end: dict[str, Any] = json.loads((root / "end.json").read_text())
    return end


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "the run did not go on"
        time.sleep(0.01)


def made_directory(path: Path) -> bool:
    try:
        path.mkdir()
    except FileExistsError:
        return False
    return True


def is_alive(pid: int) -> bool:
    return subprocess.run(["kill", "-0", str(pid)], capture_output=True, check=False).returncode == 0


ASKING = "import pathlib, time; pathlib.Path('../checks/{}.request.json').write_text('{{}}'); "
#: Writes its process ID, then works without an end.
WORKING = "import os, pathlib, time; pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(60)"


@pytest.mark.integration
def test_the_time_that_an_agent_waits_for_a_check_does_not_count(tmp_path: Path) -> None:
    waiting = "\nwhile not pathlib.Path('../answers/1.json').exists(): time.sleep(0.01)\nprint('went on')"
    root = run_agent(tmp_path, ASKING.format(1) + waiting, agent_seconds=0.6, total_seconds=30)
    process = supervise(root)
    time.sleep(1.5)
    assert process.poll() is None, "the run ended while its check ran"
    (root / "answers" / "1.json").write_text("{}")
    assert process.wait(10) == 0
    assert (end_of(root)["is_timeout"], end_of(root)["exit_code"], end_of(root)["stdout"]) == (False, 0, "went on\n")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "agent_seconds", "total_seconds", "check_seconds"),
    [
        ("import time; time.sleep(60)", 0.5, 60, "60"),
        (ASKING.format(1) + "time.sleep(60)", 60, 0.5, "60"),
        # Only the request that a round answers next stops the time, and only for so long.
        (ASKING.format(9999) + "time.sleep(60)", 0.5, 60, "60"),
        (ASKING.format(1) + "time.sleep(60)", 0.3, 60, "0.3"),
    ],
    ids=("agent", "total", "another request", "a check without an end"),
)
def test_a_run_ends_when_its_time_is_up(
    tmp_path: Path, script: str, agent_seconds: float, total_seconds: float, check_seconds: str
) -> None:
    root = run_agent(
        tmp_path, script, agent_seconds=agent_seconds, total_seconds=total_seconds, CHECK_SECONDS=check_seconds
    )
    write_workspace_task(root / "workspace" / "task", 9500)
    assert supervise(root).wait(10) == 0
    # What the agent left stands.
    assert end_of(root)["is_timeout"] and end_of(root)["task"]["instruction"].startswith("A service on this machine")


# ---------------------------------------------------------------------------------------------- a run that breaks down


@pytest.mark.integration
def test_a_run_that_fails_before_or_after_its_start_writes_its_end(tmp_path: Path) -> None:
    root = run_agent(tmp_path / "before", WORKING, agent_seconds=60, total_seconds=60)
    run = json.loads((root / "run.json").read_text())
    (root / "run.json").write_text(json.dumps({**run, "argv": ["/missing/bwrap"]}))
    assert supervise(root).wait(10) == 0
    assert "FileNotFoundError" in end_of(root)["error"] and not (root / "started").exists()

    root = run_agent(tmp_path / "after", WORKING, agent_seconds=60, total_seconds=60)
    process = supervise(root)
    agent = written_pid(root / "workspace" / "pid")
    # The clock cannot be written any more: a directory has the name of its file, once that is not there for a moment.
    wait_until(lambda: made_directory(root / "seconds-left.json.part"))
    assert process.wait(10) == 0
    assert "Error: " in end_of(root)["error"] and end_of(root)["task"] == {}
    assert not is_alive(agent), "the agent goes on"


@pytest.mark.integration
def test_a_second_start_of_a_run_starts_no_second_agent(tmp_path: Path) -> None:
    root = run_agent(tmp_path, WORKING, agent_seconds=60, total_seconds=60)
    first = supervise(root)
    agent = written_pid(root / "workspace" / "pid")
    assert supervise(root).wait(30) == 0 and first.poll() is None
    os.kill(agent, signal.SIGKILL)
    assert first.wait(30) == 0 and written_pid(root / "workspace" / "pid") == agent


@pytest.mark.integration
def test_a_sandbox_in_which_nothing_starts_is_an_outage_at_once(start: Callable[..., Rounds]) -> None:
    rounds = start(GOOD_AGENT)
    designers = designers_of(rounds)
    (designers.programs / "python3").write_text("#!/bin/sh\nexit 1\n")
    designers.set(start_looks=1)
    rounds.step()
    assert rounds.progress()["results"] == {"variant_outage": 1} and designers.events() == ["create", "kill"]
    assert [parent["task"] for parent in rounds.progress()["parents"]] == ["a"]


@pytest.mark.integration
def test_a_run_whose_clock_died_ends_at_its_time(start: Callable[..., Rounds]) -> None:
    rounds = start("Path('hold').touch()\nwait_for('go')\n")
    designers = designers_of(rounds)
    rounds.step()
    designers.settle()
    [root] = designers.roots()
    subprocess.run(["pkill", "-9", "-f", str(root / "tools")], check=True)
    # E2B answers, the sandbox lives, and nothing will ever come.
    rounds.step()
    assert slots(rounds)[0]["stage"] == "runs"
    [slot] = slots(rounds)
    batch = {**rounds.progress()["batch"], "variants": [{**slot, "until": time.time()}]}
    write_progress(rounds, {**rounds.progress(), "batch": batch})
    rounds.step()
    assert "the run did not end in its time" in rounds.output
    assert rounds.progress()["results"] == {"variant_outage": 1} and designers.events()[-1] == "kill"


@pytest.mark.integration
def test_the_check_command_crosses_its_finish_threshold_without_duplicating_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(task_check, "WAIT_SECONDS", 0.0)
    (tmp_path / "left.json").write_text("421")
    (tmp_path / "answers").mkdir()
    environ = {
        "REEF_DESIGNER_CHECKS": str(tmp_path),
        "REEF_DESIGNER_ANSWERS": str(tmp_path / "answers"),
        "REEF_DESIGNER_CLOCK": str(tmp_path / "left.json"),
    }
    assert task_check.main([], environ) == 0
    assert capsys.readouterr().out == (
        "state: running\ncheck_id: 1\n"
        'The check still runs. Run `python3 "$REEF_DESIGNER_CHECK" --wait 1` to wait for its result.\n'
        "Remaining time: 421 seconds.\n"
    )
    # While a check runs, the command starts no other.
    (tmp_path / "left.json").write_text("420")
    task_check.main([], environ)
    assert "check_id: 1\n" in (printed := capsys.readouterr().out) and printed.endswith(task_check.FINISH_TEXT + "\n")
    (tmp_path / "answers" / "1.json").write_text('{"state": "done"}')
    task_check.main([], environ)
    assert (tmp_path / "2.request.json").exists()

    capsys.readouterr()
    for left in (419, 1, 0):
        (tmp_path / "left.json").write_text(str(left))
        assert task_check.main([], environ) == 0
        text = capsys.readouterr().out
        assert "check_id: 2" in text and task_check.FINISH_TEXT in text
        assert len(list(tmp_path.glob("*.request.json"))) == 2


# ----------------------------------------------------------------------- what Claude Code gets, and what is admitted


@pytest.mark.integration
def test_claude_code_gets_the_parent_its_pass_rate_and_the_rules(start: Callable[..., Rounds]) -> None:
    rounds = start("Path('hold').touch()\nwait_for('go')\n")
    rounds.step()
    designers_of(rounds).settle()
    [root] = designers_of(rounds).roots()
    seen = json.loads((root / "seen.json").read_text())
    parent = task_of(rounds, "a")
    environment = {name: data for name, data in parent.items() if name.startswith("environment/")}
    assert "environment/fixtures/data.txt" in environment
    # The task starts with the environment of its parent.
    assert admission.files_of(root / "workspace" / "task") == environment
    inputs = admission.files_of(root / "inputs")
    wish = inputs.pop("variant.md").decode()
    assert inputs == {f"parent/{name}": data for name, data in parent.items()}
    assert "../inputs/parent/ (a) is 1.00 over 4 rollouts" in wish
    assert "Write a harder task: the solver passes the parent too often to learn from it." in wish
    style = (root / "plugin" / "output-styles" / "reef.md").read_text()
    assert "force-for-plugin: true" in style and "You have at most 6 checks" in style and "{" not in style
    assert json.loads((root / "plugin/.claude-plugin/plugin.json").read_text()) == {"name": "reef"}
    assert json.loads((root / "claude/settings.json").read_text())["includeCoAuthoredBy"] is False

    argv = seen["argv"]
    assert argv[0] == "-p" and argv[1].startswith("Write a harder variant of the task in ../inputs/parent/")
    options = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert options["--output-format"] == "json" and options["--model"] == "opus" and options["--max-turns"] == "250"
    assert options["--tools"] == options["--allowedTools"] == "Read,Glob,Grep,Write,Edit,Bash"
    assert options["--disallowedTools"] == "Read(//proc/**)"
    assert argv[-4:] == ["--disable-slash-commands", "--strict-mcp-config", "--plugin-dir", str(root / "plugin")]
    environ = seen["env"]
    assert environ["CLAUDE_CODE_OAUTH_TOKEN"] == CLAUDE_TOKEN and "E2B_API_KEY" not in environ
    # Claude Code removes the token from its Bash commands, and its state stays in the directory of the run.
    assert environ["CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"] == "1"
    assert (environ["HOME"], environ["CLAUDE_CONFIG_DIR"]) == (str(root / "home"), str(root / "claude"))
    pinned = yaml.safe_load((RECIPE.parents[3] / "reef/harness/adapters/claude/adapter.yaml").read_text())["install"]
    assert f"{pinned['package']}@{pinned['version']}" == claude.PACKAGE
    assert pinned["version"].replace(".", "-") in claude.TEMPLATE


def changed(document: Mapping[str, Any], part: str, name: str | None, text: str | None) -> dict[str, Any]:
    """``document`` with one of its texts replaced, or left out for None."""
    made = json.loads(json.dumps(document))
    place, key = (made, part) if name is None else (made[part], name)
    if text is None:
        del place[key]
    else:
        place[key] = text
    return made


FROM = "FROM python:3.12-slim\nRUN apt-get install -y tmux\n"


@pytest.mark.property
def test_admission_reports_independent_task_defects_together() -> None:
    from itertools import product

    dockerfiles = (
        (DOCUMENT["environment"]["Dockerfile"], []),
        ("FROM python:3.12-slim\nRUN apt-get install -y curl\n", ["does not install tmux"]),
        ("FROM tmux\n", ["needs FROM and one of RUN, COPY, ADD or ENV"]),
        (
            FROM + "RUN cat > /x <<EOF\nhello there\nEOF\n",
            ["Dockerfile: hello there (a heredoc body", "Dockerfile: EOF (a heredoc body"],
        ),
        (
            FROM + "COPY a.txt b.txt /x/\nCOPY ./fixtures/ /f/\nCOPY --from=x /a /b\n",
            ["COPY 'a.txt' names no file", "COPY 'b.txt' names no file", "COPY './fixtures/' names no file"],
        ),
        (
            FROM + 'COPY ["missing.txt", "/x"]\nADD https://example.com/x /x\nCOPY *.md /x\n',
            ["COPY 'missing.txt' names no file", "COPY '*.md' names no file"],
        ),
        (
            FROM + "# Install or copy over any environment dependencies here\n",
            ["an untouched scaffold line in Dockerfile"],
        ),
    )
    solutions = (
        (DOCUMENT["solution"]["solve.sh"], []),
        ("#!/bin/sh\n# nothing\n", ["solution/solve.sh has no command"]),
        ("# Use this file to solve the task\nls\n", ["an untouched scaffold line in solution/solve.sh"]),
    )
    for (dockerfile, image_errors), (solution, script_errors), length, score in product(
        dockerfiles, solutions, (10, 79, 80, 81), (True, False)
    ):
        task = {
            **DOCUMENT,
            "instruction": "x" * length,
            "environment": {"Dockerfile": dockerfile},
            "solution": {"solve.sh": solution},
            "tests": DOCUMENT["tests"] if score else {"test.sh": "exit 0\n"},
        }
        reasons = [*image_errors, *script_errors]
        if length < 80:
            reasons.append("the instruction has fewer than 80 characters")
        if not score:
            reasons.append("no file under tests/ names /logs/verifier/reward.txt or reward.json")
        if not reasons:
            assert admission.task_files(task)["instruction.md"] == task["instruction"] + "\n"
            continue
        with pytest.raises(admission.AdmissionError) as refusal:
            admission.task_files(task)
        found = str(refusal.value).removeprefix("the reply is not a substantive task: ").split("; ")
        assert len(found) == len(reasons), found
        for reason in reasons:
            assert sum(reason in defect for defect in found) == 1, found


@pytest.mark.property
def test_admission_refuses_missing_or_misplaced_files_in_every_section() -> None:
    for section, required in (("solution", "solve.sh"), ("environment", "Dockerfile"), ("tests", "test.sh")):
        for content in (None, "", " \t "):
            with pytest.raises(
                admission.AdmissionError, match=f"the reply's {section} must hold a non-empty {required}"
            ):
                admission.task_files(changed(DOCUMENT, section, required, content))
        for invalid in ("../x", "a/b/c/d/e", "a/../b"):
            with pytest.raises(admission.AdmissionError) as refusal:
                admission.task_files(changed(DOCUMENT, section, invalid, "text"))
            assert f"{section} names a file the task cannot hold: {invalid!r}" in str(refusal.value)
    with pytest.raises(admission.AdmissionError, match="the reply's instruction must be non-empty text"):
        admission.task_files(changed(DOCUMENT, "instruction", None, None))
    with pytest.raises(admission.AdmissionError, match=r"solution must not name hint\.txt; the hint has its own key"):
        admission.task_files(changed(DOCUMENT, "solution", "hint.txt", "text"))


@pytest.mark.integration
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"agent": {"timeout_sec": 900.0}, "verifier": {"timeout_sec": 60}, "environment": {"cpus": 2, "gpus": 0}},
        {"environment": {"memory_mb": 4096, "storage_mb": 9}},
    ],
)
def test_the_harbor_reader_reopens_admitted_files_with_inherited_limits_and_no_parent_network(
    tmp_path: Path, limits: dict[str, dict[str, Any]]
) -> None:
    directory = write_workspace_task(tmp_path / "task", 9500)
    (directory / "tests" / "linked.txt").symlink_to(directory / "hint.txt")
    (directory / "notes.txt").write_text("not a part of the task")
    files = admission.task_files(task_check.task_document(directory))
    hint = (directory / "hint.txt").read_text()
    assert files == {
        "instruction.md": (directory / "instruction.md").read_text() + "\n",
        **{name: (directory / name).read_text() for name in ("environment/Dockerfile", "tests/test.sh")},
        "tests/linked.txt": hint,
        "solution/solve.sh": (directory / "solution" / "solve.sh").read_text(),
        "solution/hint.txt": hint + "\n",
    }
    # The network of a variant is not the one of its parent.
    parent = {**limits, "environment": {**limits.get("environment", {}), "network_mode": "public"}}
    made = tomllib.loads(admission.task_toml(parent, {"variant": "harder"}))
    assert made.pop("metadata") == {"variant": "harder"} and made.pop("version") == "1.0"
    assert made == {
        **({"agent": limits["agent"]} if "agent" in limits else {}),
        "verifier": {"user": "root", **limits.get("verifier", {})},
        "environment": {
            "network_mode": "no-network",
            "build_timeout_sec": 1200,
            **limits.get("environment", {}),
        },
    }

    from harbor.models.task.task import Task

    output = tmp_path / "published"
    for name, text in {**files, "task.toml": admission.task_toml(parent, {"variant": "harder"})}.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    restored = Task(output).config
    assert restored.metadata == {"variant": "harder"}
    assert all((output / name).read_text() == text for name, text in files.items())
    assert restored.environment.network_mode == "no-network"
    for section, fields in limits.items():
        assert {key: getattr(getattr(restored, section), key) for key in fields} == fields


@pytest.mark.property
def test_the_last_complete_result_determines_run_outcome_unless_time_expires() -> None:
    from itertools import product

    designer = claude.Designer(token=CLAUDE_TOKEN, api_key="k", model="opus", max_turns=1, agent_seconds=1)
    results = {
        result_json(): None,
        result_json("error_max_turns", True): None,
        result_json("error_during_execution", True, errors=["the plan is spent"]): claude.OutageError,
        result_json(
            is_error=True, result="API Error: Opus's safeguards flagged this message. Try"
        ): claude.RunRefusedError,
        result_json(is_error=True, result="API Error: 529 overloaded"): claude.OutageError,
        result_json(result="API Error: 500"): claude.OutageError,
        result_json(result="Not logged in. Please run /login"): claude.OutageError,
        result_json(is_error=True, stop_reason="refusal", result="declined"): claude.RunRefusedError,
        result_json(api_error_status=429): claude.OutageError,
    }
    # Logging, partial final lines, and older results cannot replace the last valid answer.
    for first, last, timeout, noise in product(
        ["", "some output", *results], ["", "no json", *results], (False, True), (False, True)
    ):
        expected = results.get(last, results.get(first, claude.OutageError))
        lines = [first, last]
        if noise:
            lines.extend(['{"type":"progress"}', '{"type":'])
        stdout = "\n".join(lines).strip()
        end = {"stdout": stdout, "stderr": "", "exit_code": 1, "is_timeout": timeout}
        if timeout or expected is None:
            designer.check_end(end)
        else:
            with pytest.raises(expected):
                designer.check_end(end)


@pytest.mark.integration
def test_raw_and_encoded_size_refusals_leave_the_original_task_readable_after_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_workspace_task(tmp_path, 9500)
    monkeypatch.setattr(task_check, "TASK_BYTES", 2000)
    assert "error" not in task_check.task_document(tmp_path)
    original = admission.task_files(task_check.task_document(tmp_path))
    # Each byte of a binary file has six bytes as JSON.
    (tmp_path / "tests" / "data.bin").write_bytes(b"\xff" * 400)
    with pytest.raises(admission.AdmissionError, match="the task has more than 2000 bytes as JSON"):
        admission.task_files(task_check.task_document(tmp_path))
    (tmp_path / "tests" / "data.bin").write_bytes(b"\xff" * 2000)
    with pytest.raises(admission.AdmissionError, match=r"the task has more than 2000 bytes$"):
        admission.task_files(task_check.task_document(tmp_path))

    (tmp_path / "tests" / "data.bin").unlink()
    assert admission.task_files(task_check.task_document(tmp_path)) == original
