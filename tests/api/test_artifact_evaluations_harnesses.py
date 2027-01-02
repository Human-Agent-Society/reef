"""Artifact evaluations with a harness tree, a Harbor package or an uploaded harness item."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.core.work.evaluation import EVALUATIONS_QUEUE
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.task_environment import HARBOR_MODAL_ENVIRONMENT
from reef.storage.data.items import NewItem
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    TreeCallingLab,
    created,
    evaluating_server,
    finished,
    harness_tree,
    tree_item,
)
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_a_model_artifact_is_evaluated_with_a_harness_tree_from_an_artifact_item(
    dispatcher_stack, tmp_path: Path
) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    lab = TreeCallingLab(tmp_path / "logs")
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
            worker_id="trees",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            rule = {
                "activation": {"module": "evaluated", "config": {"min_mean_score": 0.5}},
                "artifact_evaluation": {"harness": {"name": "terminus-2"}},
            }
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=rule)
            assert response.status == 200, await response.text()
            activated: list[str] = []
            evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
            item_id = tree_item(dispatcher, harness_tree(tmp_path / "tree"))
            (tmp_path / "tree" / "reef-deps.json").write_text('{"deps":["rg"]}')
            harness = {
                "item": item_id,
                "env": {"REEF_MAX_OUTPUT_TOKENS": "8192", "TASK_MODE": "fast"},
                "config": {"primary": {"defaultTools": []}},
            }
            body = {"artifact_id": artifact_id, "harness": harness}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert activated == [], "a score with a harness from an item activates nothing"
            # The reads of the rollouts read no payload, which holds the tree, and answer as before.
            route = f"/reef/scenarios/s/evaluations/{answer['evaluation_id']}"
            for query in ("", "?calls=false", "?limit=10", "?limit=10&state=failed", "?limit=10&sort=score"):
                rollouts = await client.get(f"{route}/rollouts{query}", headers=AUTH)
                assert rollouts.status == 200, await rollouts.text()
                rows = (await rollouts.json())["rollouts"]
                assert [(row["task"], row["task_index"], row["repeat"]) for row in rows] == (
                    [] if "failed" in query else [("add", 0, 0)]
                )
            status = await (await client.get(f"{route}?score_levels=true", headers=AUTH)).json()
            assert status["progress"]["score_levels"]["full"] == 1
            [stored_rollout] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            [read_rollout] = evaluations.reads.rollouts(answer["evaluation_id"], "s", payload=False)
            assert stored_rollout.payload["tree"] is not None
            assert read_rollout == replace(stored_rollout, payload={})

        assert answer["state"] == "finished", answer
        assert answer["request"]["harness"] == harness
        assert lab.agent is not None and lab.agent.deps == ("rg",)
        assert "reef-deps.json" not in lab.rendered
        assert lab.agent.extra_env["TASK_MODE"] == "fast", "the agent's commands get the env"
        assert '"maxTokens": 8192' in lab.rendered["pi-agent/models.json"], "the env sets the binding's reply budget"
        assert json.loads(lab.rendered["plugin/settings.json"]) == {"defaultTools": []}, "the config merges in"
        evaluation = answer["policy_evaluation"]
        assert evaluation["harness"]["base"] == "pi"
        assert json.loads(evaluation["harness"]["plugin"]["reef-deps.json"]) == {"deps": ["rg"]}
        assert evaluation["scores"] == [{"task": "add", "scores": [1.0]}]
        assert runtime.handler.artifact_ids == [artifact_id]
        rendered = "".join(lab.rendered.values())
        assert "Call {model} once." in rendered, "the runner fills no placeholder in the tree's own text"
        assert "http://127.0.0.1:" in rendered, "the rendered binding names the address of the capture proxy"
        assert "127.0.0.1" not in json.dumps(evaluation["harness"]["plugin"]), "the result keeps no endpoint"

    asyncio.run(run())


@pytest.mark.integration
def test_a_harbor_package_requires_a_catalog(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse packages on a deployment without releases, even with an adapter."""
    monkeypatch.delenv("REEF_HARBOR_RELEASES", raising=False)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            store = dispatcher.data.require_store()
            for adapter in ({}, {"adapter": "harbor"}):
                item_id = "upload-source" if not adapter else "upload-conflict"
                source = NewItem(
                    item_id,
                    {"source_uri": (tmp_path / "unopened").as_uri() + "/", "kind": "harness", "component": None},
                    {"kind": "artifact", "harbor_package": {"services": 2}, **adapter},
                )
                store.create("s", [source])
                reference = {"item": item_id}
                for action, request in (
                    ("artifacts", reference),
                    ("evaluations", {"artifact_id": artifact_id, "harness": reference}),
                ):
                    response = await client.post(f"/reef/scenarios/s/{action}", headers=AUTH, json=request)
                    expected = "cannot initialize" if action == "artifacts" else "release catalog"
                    assert response.status == 400 and expected in await response.text()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("deps", [False, True])
def test_an_uploaded_harbor_item_uses_the_existing_agent_rollout(dispatcher_stack, tmp_path: Path, deps: bool) -> None:
    """Keep the item in the request and snapshot its bound config in the rollout, without a tree."""
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    root = tmp_path / "agent"
    root.mkdir()
    profile = root / "agent.json"
    profile.write_text('{"name":"terminus-2","kwargs":{"max_turns":7}}')

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            item = NewItem(
                "upload-agent",
                {"source_uri": root.as_uri() + "/", "kind": "harness", "component": None},
                {"kind": "artifact", "name": "Short run", "adapter": "harbor"},
            )
            dispatcher.data.require_store().create("s", [item])
            route = "/reef/scenarios/s/evaluations"
            body = {"artifact_id": artifact_id, "harness": {"item": "upload-agent"}}
            for extra in ({"env": {"X": "y"}}, {"config": {"primary": {"k": 1}}}):
                refused = await client.post(
                    route, headers=AUTH, json={**body, "harness": {**body["harness"], **extra}}
                )
                assert refused.status == 400 and "overrides" in await refused.text()
            other = root / "other"
            other.touch()
            refused = await client.post(route, headers=AUTH, json=body)
            assert refused.status == 400 and "exactly one" in await refused.text()
            other.unlink()
            if deps:
                manifest = root / "reef-deps.json"
                manifest.write_text('{"deps":["../rg"]}')
                refused = await client.post(route, headers=AUTH, json=body)
                assert refused.status == 400 and "command names" in await refused.text()
                manifest.write_text('{"deps":["rg"]}')
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            profile.unlink()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["request"]["harness"] == body["harness"]
            policy = answer["policy_evaluation"]["harness"]
            assert policy["base"] == "terminus-2"
            if deps:
                assert json.loads(policy["plugin"]["reef-deps.json"]) == {"deps": ["rg"]}
            else:
                assert policy["plugin"] == {}
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            assert row.payload.get("tree") is None
            if deps:
                assert row.payload["agent"]["import_path"].endswith(":Terminus2WithDeps")
                assert row.payload["agent"]["kwargs"]["deps"] == ["rg"]
            else:
                assert row.payload["agent"]["name"] == "terminus-2"
            assert row.payload["agent"]["kwargs"]["max_turns"] == 7
            assert row.payload["agent"]["kwargs"]["api_base"] == "{base_url}/v1"

    asyncio.run(run())


@pytest.mark.integration
def test_a_tree_in_a_remote_environment_bridges_its_container_to_the_proxy(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    lab = TreeCallingLab(tmp_path / "logs")

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            item_id = tree_item(dispatcher, harness_tree(tmp_path / "tree"))
            body = {"artifact_id": artifact_id, "harness": {"item": item_id}, "sandbox": "modal"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer

    asyncio.run(run())
    assert lab.overrides["environment"] == {
        "type": "modal",
        "import_path": HARBOR_MODAL_ENVIRONMENT,
        "kwargs": {"sandbox_timeout_secs": 7200},
    }
    assert lab.agent is not None and lab.agent.bridge_port is not None
    assert f"http://127.0.0.1:{lab.agent.bridge_port}" in "".join(lab.rendered.values())


@pytest.mark.integration
def test_an_artifact_item_that_cannot_run_is_refused_before_any_rollout(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    tree = harness_tree(tmp_path / "tree")
    refused_items = (
        ({"kind": "model"}, "not an artifact of the kind harness"),
        ({"uri": None}, "only a published artifact"),
        ({"adapter": None}, "names no adapter"),
        ({"adapter": "missing"}, "unknown harness adapter"),
        ({"adapter": "native"}, "cannot run in a task's container"),
        ({"adapter": "claude"}, "cannot call this runtime's API dialect"),
        ({"env": {"REEF_CONTEXT_WINDOW": "big"}}, "REEF_CONTEXT_WINDOW must be a positive number of tokens"),
        ({"env": {"TOKEN": "${REEF_TOKEN}"}}, "text values without ${"),
        ({"env": {"1BAD": "x"}}, "maps variable names"),
        ({"config": {"primary": "x"}}, "maps config target names to JSON objects"),
        ({"config": {"missing": {}}}, "declares no config target 'missing'"),
        ({"config": {"models": {"providers": {"evil": {}}}}}, "the harness config fails validation"),
        ({"config": {"primary": {"defaultTools": ["bash"]}}}, "the harness config fails validation"),
        ({"owner": "stranger"}, "stores no item"),
    )

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            for options, reason in refused_items:
                stored = {key: value for key, value in options.items() if key not in ("env", "config")}
                overrides = {key: value for key, value in options.items() if key in ("env", "config")}
                item_id = tree_item(dispatcher, **{"uri": tree, **stored})
                body = {"artifact_id": artifact_id, "harness": {"item": item_id, **overrides}}
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                assert (response.status, reason in await response.text()) == (400, True), options
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()

            settings = {"artifact_evaluation": {"harness": {"item": tree_item(dispatcher, tree)}}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=settings)
            assert response.status == 400 and "not an artifact item" in await response.text()

    asyncio.run(run())


@pytest.mark.integration
def test_evaluation_admission_selects_adapter_dialect_from_multi_protocol_runtime(
    dispatcher_stack, tmp_path: Path
) -> None:
    from reef.control.evaluations.admission.admission import select_adapter_api
    from reef.harness.adapters import get_adapter

    assert select_adapter_api(get_adapter("pi"), ("openai", "responses", "anthropic")) == "openai"
    assert select_adapter_api(get_adapter("claude"), ("openai", "responses", "anthropic")) == "anthropic"
    assert select_adapter_api(get_adapter("codex"), ("openai", "responses", "anthropic")) == "responses"
    with pytest.raises(ValueError, match="cannot call this runtime's API dialect"):
        select_adapter_api(get_adapter("claude"), ("openai", "responses"))

    class MultiApiArtifactRuntime(ArtifactRuntime):
        @property
        def apis(self) -> tuple[str, ...]:
            return ("openai", "responses", "anthropic")

    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(MultiApiArtifactRuntime()))
    )
    evaluations = assemble_evaluations(dispatcher)

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})

            claude_dir = tmp_path / "claude-tree"
            claude_dir.mkdir()
            (claude_dir / "rules.md").write_text("Follow the task.\n", encoding="utf-8")
            codex_dir = tmp_path / "codex-tree"
            (codex_dir / "skills" / "demo").mkdir(parents=True)
            (codex_dir / "skills" / "demo" / "SKILL.md").write_text("# Demo\nFollow the task.\n", encoding="utf-8")

            claude_item = tree_item(dispatcher, f"file://{claude_dir}/", adapter="claude")
            codex_item = tree_item(dispatcher, f"file://{codex_dir}/", adapter="codex")
            pi_item = tree_item(dispatcher, harness_tree(tmp_path / "pi-tree"), adapter="pi")

            supported = ("openai", "responses", "anthropic")
            claude_harness = evaluations.admission.item_harness("s", claude_item, supported, {}, {}, "docker")
            codex_harness = evaluations.admission.item_harness("s", codex_item, supported, {}, {}, "docker")
            pi_harness = evaluations.admission.item_harness("s", pi_item, supported, {}, {}, "docker")
            assert claude_harness.api == "anthropic"
            assert codex_harness.api == "responses"
            assert pi_harness.api == "openai"

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    "sandbox, source, acp, compose",
    [
        # Each deployment runs a package with services and one without. The agent format depends on neither.
        ("docker", "catalog", True, True),
        ("docker", "catalog", True, False),
        ("docker", "workspace", False, True),
        ("docker", "workspace", True, False),
        ("e2b", "workspace", True, True),
        ("e2b", "workspace", True, False),
        ("modal", "catalog", False, True),
        ("modal", "catalog", True, False),
        ("modal", "workspace", True, True),
        ("modal", "workspace", True, False),
    ],
)
def test_harbor_package_evaluation(
    dispatcher_stack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    acp: bool,
    compose: bool,
    sandbox: str,
    source: str,
) -> None:
    """A ZIP resolves by content, the worker binds the model, and the evaluation receives the score."""
    import shutil
    import zipfile

    from reef.artifact.files import directory_checksum
    from reef.artifact.sources import ArtifactSources, FileReader
    from reef.evaluation.service.endpoints import LocalCandidateEndpoints
    from reef.evaluation.service.template_worker import TaskTemplateWorker
    from reef.harness.harbor.releases import PACKAGE, release_root, scope_of
    from tests.support import artifact_evaluations as support

    # Source CI has no Modal SDK. Exercise Harbor's provider class without constructing a cloud sandbox.
    if sandbox == "modal":
        monkeypatch.setattr(
            "reef.execution.sandbox.task_environment.HARBOR_MODAL_ENVIRONMENT",
            "harbor.environments.modal:ModalEnvironment",
        )
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", json.dumps({sandbox: source}))
    task = support.task_for("add", "record-1", 9000)
    task = replace(task, config={"verifier": {"environment_mode": "separate"}})
    monkeypatch.setattr(support, "task_for", lambda *args: task)
    releases = tmp_path / "releases"
    (releases / "runner").mkdir(parents=True)
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(releases))
    root = tmp_path / "app"
    root.mkdir()
    if source == "workspace":
        (root / "reef-deps.json").write_text('{"deps":["rg"]}')
    if acp:
        (root / "harbor-agent.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "add",
                    "version": "1",
                    "protocol": "acp",
                    "runtime": {"kind": "python-uv", "python": "3.12", "entrypoint": ["add"]},
                }
            )
        )
        (root / "uv.lock").touch()
        (root / "pyproject.toml").touch()
    else:
        (root / "agent.json").write_text('{"name":"terminus-2"}')
    if compose:
        (root / "compose.yaml").write_text("services:\n  index:\n    image: index@sha256:" + "a" * 64)
    digest = directory_checksum(root)
    upload = tmp_path / "upload"
    upload.mkdir()
    with zipfile.ZipFile(upload / "add.harbor.zip", "w") as archive:
        for path in root.iterdir():
            archive.write(path, "add/" + path.name)

    class ApplicationLab(ModelCallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            environment = overrides["environment"]
            if sandbox == "e2b":
                assert environment["kwargs"]["builds_templates"] is False
            if source == "workspace":
                assert directory_checksum(release_root(scope_of("s"), digest, isolated=True)) == digest
            if sandbox == "modal":
                assert environment.get("kwargs", {}).get("offline_agent", False) is (not compose)
            if compose or sandbox == "docker":
                [path] = environment["extra_docker_compose"]
                overlay = json.loads(Path(path).read_text())
                assert overlay["networks"]["default"]["internal"]
                if compose:
                    assert overlay["services"]["index"]["read_only"]
            else:
                assert "extra_docker_compose" not in environment
            assert "harbor_application" not in environment.get("kwargs", {})
            if source == "workspace":
                assert agent["kwargs"]["deps"] == ["rg"]
            else:
                assert "deps" not in agent["kwargs"]
            if acp:
                assert agent["import_path"].endswith(":ReleaseAgent")
                assert agent["kwargs"]["release"] == digest
                agent = {"kwargs": {"api_base": agent["kwargs"]["capture_url"] + "/v1"}}
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    reads = []

    def authorized(reader, uri, owner):
        reads.append((uri, owner))
        return reader.open(uri)

    if sandbox == "e2b":
        monkeypatch.setenv("REEF_E2B_TRIAL_ENVIRONMENT", "harbor.environments.e2b:E2BEnvironment")
        dispatcher.workers.add(
            TaskTemplateWorker(
                dispatcher.coordination.work_queue,
                LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
                support.OwnerTemplates(),
                worker_id="templates",
            )
        )

    async def run() -> None:
        server, evaluations = evaluating_server(
            dispatcher,
            ApplicationLab({"add": 1.0}),
            task_sandbox_provider=sandbox,
            requires_prepared_templates=sandbox == "e2b",
            sources=ArtifactSources.from_setting(()),
        )
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            item = NewItem(
                "upload-app",
                {"source_uri": upload.as_uri() + "/", "kind": "harness", "component": None},
                {"kind": "artifact", "harbor_package": {"services": 1, "deps_manifest": source == "workspace"}},
            )
            dispatcher.data.require_store().create("s", [item])
            route = "/reef/scenarios/s/evaluations"
            body = {"artifact_id": artifact_id, "harness": {"item": "upload-app"}}
            refused = await client.post(route, headers=AUTH, json=body)
            assert refused.status == 400, await refused.text()
            if source == "workspace":
                assert "does not authorize" in await refused.text()
                monkeypatch.setattr(FileReader, "open_harbor_package", authorized)
            else:
                assert "not approved" in await refused.text()
                shutil.copytree(root, releases / scope_of("s") / digest[7:])
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            pin = {"digest": digest, "deps": ["rg"]} if source == "workspace" else digest
            files = answer["policy_evaluation"]["harness"]["plugin"]
            assert json.loads(files["release.json"]) == {"release": digest}
            if source == "workspace":
                assert json.loads(files["reef-deps.json"]) == {"deps": ["rg"]}
            else:
                assert "reef-deps.json" not in files
            expected = {"scope": scope_of("s"), "release": pin}
            if source == "workspace":
                expected["item"] = "upload-app"
                assert reads == [(upload.as_uri() + "/", "s")] * 2
            assert row.payload["agent"] == {"name": PACKAGE, "kwargs": expected}

    asyncio.run(run())
