"""The sync routes through the real HTTP app: install a snapshot as a layer, merge a client's changes, call the model.

``GET /reef/harness`` with ``form=client`` renders a snapshot as a layer bound to the scenario's route, with the command
that runs the agent on it; that route records the call, and ``POST /reef/harness/import`` merges a client's changes.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from urllib.parse import quote

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from reef_client import ReefClient
from reef_client.harness import SYNC_LOG, HarnessInstall, HarnessSyncError, commands_root, connect
from tests.api.harness.harness_channel import HEADERS, JOBS, PATCHES, channel_dispatcher, evaluated_step
from tests.api.harness.harness_channel import served as served_client
from tests.support.harness_jobs import PI_SEED, harness_live
from tests.support.harness_service import EchoInference, create_harness_scenario, harness_dispatcher, train_request
from tests.support.serving import wait_for_serving

from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects, ServedEndpoint
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.sync import TOKEN_PLACEHOLDER
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.inference.local_engine import LocalEngineRuntime
from reef.train.harness_backend.settings import HarnessDeploymentSettings, HarnessJobSettings

SKILL = "---\nname: fix\ndescription: Fix the failing test first.\n---\n\nRun the tests, then fix.\n"
MINE = {"plugin/rules.md": "Mine.\n", "plugin/skills/fix/SKILL.md": SKILL, "pi-agent/auth.json": "{}\n"}


def test_a_clients_changes_merge_onto_the_head_and_the_next_step_evolves_them(tmp_path) -> None:
    async def run() -> None:
        async with served_client(channel_dispatcher(tmp_path, PATCHES[:1], seed=PI_SEED)) as client:
            base = (await (await client.get("/reef/harness", headers=HEADERS)).json())["artifact_id"]
            body = {"files": MINE, "base_artifact_id": base}
            response = await client.post("/reef/harness/import", headers=HEADERS, json=body)
            assert response.status == 200
            imported = await response.json()
            assert imported["changed"] is True and imported["parent_artifact_id"] == base
            assert imported["ignored"] == ["pi-agent/auth.json"]
            # The head serves the person's files, with the seed's config: the binding owns the config.
            source = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            assert source["artifact_id"] == imported["artifact_id"]
            assert source["files"] == {
                "config/primary.json": PI_SEED.files["config/primary.json"],
                "rules.md": "Mine.\n",
                "skills/fix/SKILL.md": SKILL,
            }
            rows = (await (await client.get("/reef/scenarios/delivery/artifacts")).json())["artifacts"]
            assert rows[0]["operation"] == "sync" and rows[0]["metrics"]["patch_parts"] == {
                "rules.md": "rules",
                "skills/fix/SKILL.md": "skill",
            }
            # The same files again publish nothing.
            again = await client.post(
                "/reef/harness/import", headers=HEADERS, json={**body, "base_artifact_id": imported["artifact_id"]}
            )
            assert (await again.json())["changed"] is False
            # A client still on the seed merges onto the head: its new skill joins the person's files.
            other = SKILL.replace("name: fix", "name: other")
            on_seed = {"plugin/rules.md": "Answer briefly.\n", "plugin/skills/other/SKILL.md": other}
            response = await client.post(
                "/reef/harness/import", headers=HEADERS, json={"files": on_seed, "base_artifact_id": base}
            )
            merged = await response.json()
            assert merged["merged"] is True and merged["parent_artifact_id"] == imported["artifact_id"]
            # A line that both sides changed since the seed is refused by the file's name; a client names its base.
            conflicting = {**on_seed, "plugin/rules.md": "Theirs.\n"}
            for files, stale, status, named in (
                (conflicting, base, 409, "plugin/rules.md"),
                (MINE, None, 400, "base_artifact_id"),
            ):
                refused = await client.post(
                    "/reef/harness/import", headers=HEADERS, json={"files": files, "base_artifact_id": stale}
                )
                assert refused.status == status and named in await refused.text()
            # The next step builds on the merge: its method's patch applies to the person's files.
            head = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            evolved = await evaluated_step(client)
            assert evolved["evaluation"]["head_checksum"] == HarnessTree(head["files"]).checksum()
            source = await (await client.get("/reef/harness", params={"form": "source"}, headers=HEADERS)).json()
            assert (
                source["files"]["skills/other/SKILL.md"] == other and source["files"]["rules.md"] == "marker rules\n"
            )

    asyncio.run(run())


def test_a_client_install_calls_the_scenario_route_and_the_call_is_recorded(tmp_path) -> None:
    async def run() -> None:
        async with served_client(channel_dispatcher(tmp_path, (), seed=PI_SEED)) as client:
            params = {"form": "client", "service_url": "http://reef.example:8900/", "root": "/home/a/install"}
            manifest = await (await client.get("/reef/harness", params=params, headers=HEADERS)).json()
            provider = json.loads(manifest["files"]["pi-agent/models.json"])["providers"]["reef"]
            assert provider["baseUrl"] == "http://reef.example:8900/reef/scenarios/delivery/v1"
            assert provider["apiKey"] == TOKEN_PLACEHOLDER
            # pi's own command installs the package in the person's ~/.pi/agent, and a session Reef starts picks the
            # served model.
            assert manifest["run"]["binary"] == "pi" and manifest["run"]["args"] == ["--model", "reef/qwen3-8b"]
            assert manifest["run"]["register"] == [["install", "/home/a/install/plugin"]]
            assert "plugin/skills/{name}/SKILL.md" in manifest["synced"]
            # The agent's pinned install, so a client without pi can install the version the tasks run.
            assert manifest["run"]["install"]["package"] == "@earendil-works/pi-coding-agent"
            for missing in ("service_url", "root"):
                partial = {key: value for key, value in params.items() if key != missing}
                assert (await client.get("/reef/harness", params=partial, headers=HEADERS)).status == 400
            # The installed harness sends no scenario header: the path names the scenario.
            body = {"messages": [{"role": "user", "content": "hi"}]}
            response = await client.post("/reef/scenarios/delivery/v1/chat/completions", json=body)
            assert response.status == 200
            receipt = response.headers["x-reef-agent-record-id"]
            record = await client.get(f"/reef/scenarios/delivery/records/{receipt}")
            assert record.status == 200
            unknown = await client.post("/reef/scenarios/delivery/v1/models", json={})
            assert unknown.status == 404

    asyncio.run(run())


def test_a_client_install_routes_special_scenario_names_to_their_own_scenario(tmp_path) -> None:
    """Scenario names with spaces, ``#``, ``?``, or ``%20`` are percent-encoded so model calls stay isolated."""
    body = {"messages": [{"role": "user", "content": "hi"}]}

    async def run() -> None:
        names: list[str] = []
        async with served_client(channel_dispatcher(tmp_path, (), seed=PI_SEED)) as client:
            service_url = str(client.make_url("")).rstrip("/")
            for name in ("team", "a b", "team#1", "ready?", "a%20b"):
                names.append(name)
                made = await client.post("/reef/scenarios", json={"name": name})
                assert made.status in (200, 201), await made.text()
                params = {"form": "client", "service_url": service_url, "root": "/home/a/i"}
                answer = await client.get("/reef/harness", params=params, headers={"x-reef-scenario": name})
                assert answer.status == 200, await answer.text()
                base = json.loads((await answer.json())["files"]["pi-agent/models.json"])["providers"]["reef"][
                    "baseUrl"
                ]
                assert base == f"{service_url}/reef/scenarios/{quote(name, safe='')}/v1"
                quoted = quote(name, safe="")
                deadline = asyncio.get_running_loop().time() + 10.0
                while True:
                    status = await client.get(f"/reef/scenarios/{quoted}/inference/status")
                    if status.status == 200 and (await status.json())["state"] == "ready":
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        pytest.fail(f"scenario {name!r} inference did not become ready")
                    await asyncio.sleep(0.05)
                called = await client.session.post(f"{base}/chat/completions", json=body)
                assert called.status == 200, f"{name!r}: {called.status} {await called.text()}"
                receipt = called.headers["x-reef-agent-record-id"]
                kept = []
                for other in names:
                    listed = await (await client.get(f"/reef/scenarios/{quote(other, safe='')}/records")).json()
                    if receipt in [row["agent_record_id"] for row in listed["records"]]:
                        kept.append(other)
                assert kept == [name], f"{name!r}: receipt {receipt} recorded in {kept}"

    asyncio.run(run())


@contextlib.contextmanager
def served(dispatcher) -> Iterator[str]:
    """The service over ``dispatcher`` on a free local port, in its own thread, as a client reaches it."""
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(create_app(dispatcher, inference_handler=EchoInference(), close_dispatcher=True))
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, "127.0.0.1", 0)
    loop.run_until_complete(site.start())
    port = site._server.sockets[0].getsockname()[1]
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        wait_for_serving(dispatcher, "delivery")
        yield f"http://127.0.0.1:{port}"
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


FAKE_PI = """#!{python}
import json, pathlib, sys
# pi install and pi remove record the package in the person's own settings.json, as pi does.
settings = pathlib.Path.home() / ".pi" / "agent" / "settings.json"
packages = json.loads(settings.read_text())["packages"] if settings.exists() else []
if sys.argv[1] in ("install", "remove"):
    kept = [path for path in packages if path != sys.argv[2]]
    settings.write_text(json.dumps({{"packages": kept + [sys.argv[2]] if sys.argv[1] == "install" else kept}}))
    sys.exit(0)
# A session writes a skill into the installed package and exits 3.
package = pathlib.Path(packages[0])
(package / "skills" / "learned").mkdir(parents=True)
(package / "skills" / "learned" / "SKILL.md").write_text({learned!r})
print(" ".join(sys.argv[1:]))
sys.exit(3)
"""


def test_a_person_connects_and_each_run_syncs_with_reef_client(tmp_path, monkeypatch) -> None:
    """The client's whole round: connect sets the machine up so that the person's own pi command runs through Reef,
    pi runs on the layer and the run sends what the session wrote when it exits, an edit merges onto a snapshot a
    step made, a line both changed is refused, discard, and disconnect gives pi back."""
    home = tmp_path / "home"
    (home / ".pi" / "agent").mkdir(parents=True)
    (home / ".pi" / "agent" / "AGENTS.md").write_text("My own rules.\n")
    learned = SKILL.replace("name: fix", "name: learned")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pi").write_text(FAKE_PI.format(python=sys.executable, learned=learned))
    (bin_dir / "pi").chmod(0o755)
    install_dir = tmp_path / "install"
    for name, value in {"HOME": home, "XDG_DATA_HOME": tmp_path / "data", "SHELL": "/bin/zsh"}.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    dispatcher = channel_dispatcher(tmp_path, PATCHES[:1], seed=PI_SEED)
    with served(dispatcher) as url:
        # One harness on this Reef and a token-free deployment: connect asks nothing and says one line.
        assert connect("delivery", url, install_dir) == "Done. Open a new terminal and run pi."
        assert str(commands_root()) in (home / ".zshrc").read_text()
        install = HarnessInstall.open(install_dir)
        assert install.record["agent"] == str(bin_dir / "pi")
        agents = install_dir / "plugin" / "rules.md"
        provider = json.loads((install_dir / "pi-agent" / "models.json").read_text())["providers"]["reef"]
        assert provider["baseUrl"] == f"{url}/reef/scenarios/delivery/v1" and provider["apiKey"] == "reef"
        # The person types pi as before. It runs with the layer's arguments and the person's own, and the run sends
        # the skill the session wrote.
        environment = {**os.environ, "PATH": f"{commands_root()}{os.pathsep}{os.environ['PATH']}"}
        shown = subprocess.run(["pi", "--resume"], capture_output=True, text=True, env=environment)
        assert shown.returncode == 3, shown.stderr
        assert shown.stdout.strip() == "--model reef/qwen3-8b --resume"
        assert "sending plugin/skills/learned/SKILL.md to Reef in the background" in shown.stderr
        # The send runs from a process of its own after the session, and reports to the log the next run prints.
        log = install_dir / SYNC_LOG
        deadline = time.monotonic() + 10
        while "sent" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert "sent plugin/skills/learned/SKILL.md as artifact" in log.read_text()
        assert install.head()["files"]["plugin/skills/learned/SKILL.md"] == learned
        # The person's own rules stay; pi's own command recorded the package beside them.
        assert (home / ".pi" / "agent" / "AGENTS.md").read_text() == "My own rules.\n"
        assert json.loads((home / ".pi" / "agent" / "settings.json").read_text())["packages"] == [
            str(install_dir / "plugin")
        ]
        install = HarnessInstall.open(install_dir)
        assert install.changed() == []
        # A step evolves the rules while the person edits the same line and adds a skill.
        agents.write_text("Answer briefly, always.\n")
        other = install_dir / "plugin" / "skills" / "other" / "SKILL.md"
        other.parent.mkdir()
        other.write_text(SKILL.replace("name: fix", "name: other"))
        client = ReefClient(url)
        client.post("/reef/train", "delivery", train_request("improve the rules", JOBS))
        # Wait for both the new artifact (commit 2) and the step to settle (commit 3 clears pending/running state).
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            scenario = dispatcher.lifecycle.registry.require("delivery")
            step_busy = any(part.trainer.has_pending_commit or part.trainer.job_running for part in scenario.trainers)
            if install.head()["artifact_id"] != install.record["artifact_id"] and not step_busy:
                break
            time.sleep(0.05)
        assert install.head()["artifact_id"] != install.record["artifact_id"]
        assert not any(
            part.trainer.has_pending_commit or part.trainer.job_running
            for part in dispatcher.lifecycle.registry.require("delivery").trainers
        )
        with pytest.raises(HarnessSyncError, match=r"both changed plugin/rules\.md"):
            install.sync()
        assert agents.read_text() == "Answer briefly, always.\n"
        # Back to the base text, the rules take the step's, and the new skill merges onto its snapshot.
        agents.write_text("Answer briefly.\n")
        assert "merged onto artifact" in install.sync()
        assert agents.read_text() == "marker rules\n" and other.exists() and install.changed() == []
        agents.write_text("Dropped.\n")
        assert "installed artifact" in install.sync(discard=True)
        assert agents.read_text() == "marker rules\n"
        assert "pi runs on its own again" in install.disconnect() and not install_dir.exists()
        assert json.loads((home / ".pi" / "agent" / "settings.json").read_text())["packages"] == []
        assert not commands_root().exists() and "reef-client" not in (home / ".zshrc").read_text()
    publisher = dispatcher.lifecycle.publisher
    assert publisher is not None and publisher.thread is None and not publisher.held


@pytest.mark.parametrize("converted", [True, False])
def test_codex_client_manifest_sets_context_window_and_disables_web_search_only_when_converted(
    tmp_path, converted: bool
) -> None:
    runtime = (
        LocalEngineRuntime(
            command=["serve", "{model_path}", "{served_model_name}"],
            base_url="http://127.0.0.1:1",
            health_path="/health",
            ready_timeout_seconds=1,
        )
        if converted
        else InferenceProxyRuntime(model_path="m1", base_url="http://upstream.invalid", apis=("responses",))
    )
    deployment = HarnessDeploymentSettings(
        adapter="codex",
        state_dir=str(tmp_path / "harness"),
        model_metadata={"m1": {"context_window": 65536, "reasoning": False}},
    )
    seed = HarnessTree({"skills/fix/SKILL.md": SKILL})
    live = harness_live(
        HarnessJobSettings("tests.support.harness_jobs:IdleMethod", EvaluationSettings(tasks=("task one",))),
        lambda workspace, services: None,
        live=LiveObjects(runtime=runtime, served_endpoint=ServedEndpoint("http://reef.example:8900")),
        deployment=deployment,
    )
    assert live.harness_models is not None
    live = replace(live, harness_models=replace(live.harness_models, model_name="m1"))
    dispatcher = harness_dispatcher(tmp_path, live)
    create_harness_scenario(dispatcher, "delivery", seed)

    async def run() -> None:
        client = TestClient(TestServer(create_app(dispatcher, inference_handler=EchoInference())))
        await client.start_server()
        try:
            params = {"form": "client", "service_url": "http://reef.example:8900/", "root": "/home/a/install"}
            response = await client.get("/reef/harness", params=params, headers=HEADERS)
            assert response.status == 200, await response.text()
            args = (await response.json())["run"]["args"]
            if converted:
                assert args[-4:] == ["-c", "model_context_window=65536", "-c", 'web_search="disabled"']
            else:
                assert args[-2:] == ["-c", "model_context_window=65536"]
                assert 'web_search="disabled"' not in args
        finally:
            await client.close()
            dispatcher.close()

    asyncio.run(run())
