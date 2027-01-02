"""A harness job whose agent leaves links in its workspace: Reef follows none of them on this host."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app
from reef.execution.sandbox.process import LocalExecutor
from reef.train.harness_backend.agent.method import AgentMethod
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from tests.support.harness_jobs import harness_jobs
from tests.support.harness_service import (
    catalog,
    create_harness_scenario,
    harness_dispatcher,
    train_request,
    wait_for_rows,
)

SECRET = '{"password": "operator-only"}\n'

#: A stand-in for pi: it changes the rules, then replaces each path of ``links`` in the workspace by a link.
AGENT = textwrap.dedent(
    """\
    #!{python}
    import json, os, pathlib

    if pathlib.Path.cwd().name == "harness":  # Reefine starts its agent in the tree.
        os.chdir("..")
    pathlib.Path("harness/rules.md").write_text("marker rules\\n")
    sessions = pathlib.Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
    sessions.mkdir(parents=True, exist_ok=True)
    event = {{"type": "message", "message": {{"role": "assistant", "content": [{{"type": "text", "text": "done"}}]}}}}
    (sessions / "s.jsonl").write_text(json.dumps(event) + "\\n")
    os.symlink({target!r}, sessions / "t.jsonl")
    for path in {links!r}:
        link = pathlib.Path(path)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to({target!r})
    """
)


def agent_method(tmp_path: Path) -> AgentMethod:
    folder = tmp_path / "method"
    folder.mkdir()
    (folder / "START.md").write_text("Improve the rules.\n")
    return AgentMethod.from_config({"prompts": str(folder)})


def run_job(tmp_path: Path, method: HarnessAlgorithm, links: list[str], target: Path) -> tuple[dict, dict[str, dict]]:
    """The metrics of one request job whose agent leaves ``links`` to ``target``, and what the API serves of its
    record: the listing under ``""``, and each path of ``links``."""
    binary = tmp_path / "bin" / "agent"
    binary.parent.mkdir()
    binary.write_text(AGENT.format(python=sys.executable, links=links, target=str(target)))
    binary.chmod(0o755)
    agent = AgentSettings("pi", LocalExecutor(), 60.0, str(binary))
    jobs, live = harness_jobs(tmp_path, method, evaluation={"policy": "none"}, agent=agent)
    dispatcher = harness_dispatcher(tmp_path, live)
    scenario = create_harness_scenario(dispatcher, "agents")

    async def go() -> dict[str, dict]:
        client = TestClient(TestServer(create_app(dispatcher, tokens="test-token")))
        await client.start_server()
        headers = {"Authorization": "Bearer test-token", "x-reef-scenario": "agents"}
        try:
            body = train_request("add a rule", jobs)
            assert (await client.post("/reef/train", json=body, headers=headers)).status == 200
            await wait_for_rows(scenario, 2)
            served = {}
            for path in ("", *links):
                params = {"path": path} if path else {}
                answer = await client.get("/reef/harness/artifacts/1/records", params=params, headers=headers)
                served[path] = await answer.json()
            return served
        finally:
            await client.close()

    try:
        served = asyncio.run(go())
        return catalog(scenario)[0]["metrics"], served
    finally:
        dispatcher.close()


#: Files that Reef reads or writes in ``output/``, one that it only stores, and links beside them.
LINKS = [
    "output/summary.md",
    "output/notes.json",
    "output/design.md",
    "output/agent-session.jsonl",
    "output/agent-checks.jsonl",
    "output/extra.json",
    "scratch/left/extra.json",
]


@pytest.mark.integration
@pytest.mark.parametrize("reefine", [False, True])
@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("extra", ["harness/extra.json", "state/extra.json"])
def test_a_link_that_the_agent_leaves_neither_reads_nor_changes_a_host_file(
    tmp_path: Path, reefine: bool, exists: bool, extra: str
) -> None:
    target = tmp_path / "operator" / "credentials.json"
    target.parent.mkdir()
    if exists:
        target.write_text(SECRET)
    method = ReefineMethod() if reefine else agent_method(tmp_path)
    metrics, served = run_job(tmp_path, method, [*LINKS, extra], target)
    assert "operator-only" not in json.dumps([metrics, served])
    assert [path.name for path in target.parent.iterdir()] == ([target.name] if exists else [])
    assert not exists or target.read_text() == SECRET
    # The job keeps the record of what the agent did.
    assert "calls.json" in json.dumps(served[""])
    record = Path(metrics["step_record"])
    assert '"done"' in (record / "output" / "agent-session.jsonl").read_text()
    assert not [path for path in record.rglob("*") if path.is_symlink()]
