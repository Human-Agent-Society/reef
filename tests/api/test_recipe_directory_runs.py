"""A scenario runs a recipe directory (RFC #2370): control reads its manifest from a recipe source at the start of
the run, checks it against the deployment, imports nothing from it, and runs at most one recipe at a time."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.recipe_sources import tar_gz

from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import REQUEST_HANDLING_KEY
from reef.control.api.routes import scenarios as scenario_routes
from reef.control.operations.recipe_rounds import RecipeRunStart, check_recipe_run
from reef.control.recipe.directory import RecipeDirectory, read_recipe_directory
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.sources import DirectorySources, RecipeSourceError, source_digest
from reef.core.plugins import PluginConfigError
from reef.core.recipe_rounds.manifest import RecipeManifest
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import startup as assembly
from reef.train.harness_backend.facts import HarnessFacts

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
MANIFEST = b"""\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.sh, timeout_sec: 600}
config: {lr: 1.0e-5, agent: {model: glm5.3}}
permissions: {actions: [train]}
"""


def deployment(tmp_path: Path) -> ServiceSettings:
    """A CPU training deployment under ``tmp_path`` that keeps recipe sources in a directory (``reef.recipe-sources``)
    and runs recipe directories."""
    config, _ = resolve_deployment_config(
        {"training": {"backend": "tests.support.training_deployment:LocalDeployment"}}, None, tmp_path / "serve.yaml"
    )
    return replace(
        service_config_from_mapping(config),
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "memory"},
        },
        tokens=(TOKEN,),
        recipe_sources={"module": "directory", "config": {"path": str(tmp_path / "sources")}},
        recipe_api_url="http://reef.test",
    )


def directory_source(manifest: bytes = MANIFEST, files: Mapping[str, bytes] | None = None) -> bytes:
    """A recipe directory with ``manifest`` as ``recipe.yml`` and also ``files``, as the tar.gz of a recipe source."""
    dockerfile, script = b"FROM python:3.12-slim\n", b"#!/bin/bash\n"
    return tar_gz(
        {"recipe.yml": manifest, "environment/Dockerfile": dockerfile, "src/run.sh": script, **(files or {})}
    )


RUNS = "/reef/scenarios/a/recipe-runs"


@pytest.mark.integration
def test_a_scenario_starts_reads_and_stops_a_recipe_run(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source()
    digest = source_digest(source)
    # A nested object is open: agent has no key "effort" in the manifest.
    start = {
        "source": digest,
        "config": {"agent": {"model": "glm6", "effort": "low"}},
        "deadline": 4_000_000_000,
        "labels": {"started_by": "user-1"},
    }

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            refused = await client.post(RUNS, headers=AUTH, json=start)
            assert refused.status == 400 and "keeps no recipe source" in await refused.text()
            assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)).status == 200

            started = await client.post(RUNS, headers=AUTH, json=start)
            assert started.status == 201, await started.text()
            first = await started.json()
            assert first["state"] == "running" and first["source"] == digest
            assert (first["name"], first["version"]) == ("demo", "1")
            assert first["started_at"] > 0 and first["ended_at"] is None
            assert (first["deadline"], first["labels"]) == (4_000_000_000, {"started_by": "user-1"})
            # The run's config replaces the manifest's config key by key.
            assert first["config"] == {"agent": {"model": "glm6", "effort": "low"}, "lr": 1e-5}
            # One run at a time.
            busy = await client.post(RUNS, headers=AUTH, json=start)
            assert busy.status == 409 and "run_conflict" in await busy.text()

            stopped = await client.post(f"{RUNS}/{first['run_id']}/stop", headers=AUTH)
            ended = await stopped.json()
            assert ended["state"] == "stopped" and ended["ended_at"] >= first["started_at"]
            assert (await client.post(f"{RUNS}/{first['run_id']}/stop", headers=AUTH)).status == 409
            second = await (await client.post(RUNS, headers=AUTH, json={"source": digest})).json()
            assert (second["deadline"], second["labels"]) == (None, {})
            assert second["run_id"] != first["run_id"] and second["config"] == {
                "agent": {"model": "glm5.3"},
                "lr": 1e-5,
            }

            listed = await (await client.get(RUNS, headers=AUTH)).json()
            assert sorted(item["run_id"] for item in listed["runs"]) == sorted([first["run_id"], second["run_id"]])
            assert (await (await client.get(f"{RUNS}/{first['run_id']}", headers=AUTH)).json())["state"] == "stopped"
            assert (await client.get(f"{RUNS}/{'f' * 32}", headers=AUTH)).status == 404
            # The scenario's settings hold no recipe: the run is its own object.
            settings = await (await client.get("/reef/scenarios/a/settings", headers=AUTH)).json()
            assert "recipe" not in settings

    asyncio.run(run())


@pytest.mark.integration
def test_a_recipe_run_that_fails_a_check_is_refused(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            for files, start, message in (
                ({"recipe.yml": b"schema: reef.recipe/1\nname: demo\n"}, {}, "src is a mapping"),
                ({"README.md": b"no manifest"}, {}, "has no recipe.yml"),
                (None, {"implementation": "recipe"}, "takes source, config, deadline and labels"),
                (None, {"config": []}, "config of a recipe run is an object"),
                (None, {"deadline": 1.0}, "deadline of a recipe run is a Unix time in seconds that is still to come"),
                (None, {"deadline": True}, "deadline of a recipe run is a Unix time"),
                (None, {"deadline": "2027-01-31T00:00:00Z"}, "deadline of a recipe run is a Unix time"),
                (None, {"deadline": 1e300}, "deadline of a recipe run is a Unix time"),
                (None, {"labels": {"Title": "x"}}, "the label name 'Title' is not"),
                (None, {"labels": ["x"]}, "labels must be an object of strings"),
                (None, {"source": "not-a-digest"}, "SHA-256"),
                (None, {"config": {"LR": 1}}, "the recipe takes no config key 'LR'; it takes agent, lr"),
                (None, {"config": {"b": 1, "a": 2}}, "the recipe takes no config keys 'a', 'b'; it takes agent, lr"),
                (
                    {
                        "recipe.yml": MANIFEST.replace(b"config:", b"#"),
                        "environment/Dockerfile": b"FROM python:3.12-slim\n",
                        "src/run.sh": b"#!/bin/bash\n",
                    },
                    {"config": {"lr": 1}},
                    "key 'lr'; it takes none",
                ),
                (
                    {"recipe.yml": b"schema: reef.recipe/1\nname: [\napi_key: sk-secret\n"},
                    {},
                    "not valid YAML at line",
                ),
                ({"recipe.yml": b"config: " + b"[" * 5000 + b"]" * 5000 + b"\n"}, {}, "nested too deeply"),
            ):
                source = directory_source() if files is None else tar_gz(files)
                digest = source_digest(source)
                stored = await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)
                assert stored.status == 200, message
                refused = await client.post(RUNS, headers=AUTH, json={"source": digest, **start})
                text = await refused.text()
                assert refused.status == 400 and message in text, (message, text)
                assert "sk-secret" not in text
            # No refused start left a run.
            assert await (await client.get(RUNS, headers=AUTH)).json() == {"runs": []}

    asyncio.run(run())


@pytest.mark.integration
def test_one_request_creates_a_scenario_and_starts_a_run_and_a_refused_run_creates_none(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source()
    digest = source_digest(source)
    undeclared = directory_source(MANIFEST.replace(b"version:", b"target: harness\nversion:"))
    start = {"source": digest, "config": {"lr": 2.0e-5}}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            for data in (source, undeclared):
                path = f"/reef/recipe-sources/{source_digest(data)}"
                assert (await client.put(path, headers=AUTH, data=data)).status == 200
            for refused, message in (
                ({"source": "f" * 64}, "keeps no recipe source"),
                ({"source": source_digest(undeclared)}, "does not declare"),
                ({**start, "config": []}, "config of a recipe run is an object"),
                ({**start, "config": {"learning_rate": 1}}, "takes no config key 'learning_rate'"),
                ({**start, "implementation": "recipe"}, "takes source, config, deadline and labels"),
                (None, "is an object with source, config, deadline and labels"),
            ):
                answer = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe_run": refused})
                assert answer.status == 400 and message in await answer.text()
                assert (await (await client.get("/reef/scenarios", headers=AUTH)).json())["scenarios"] == []

            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe_run": start})
            assert created.status == 201, await created.text()
            body = await created.json()
            assert body["scenario"] == "a" and body["recipe_run"]["config"]["lr"] == 2.0e-5
            run_id = body["recipe_run"]["run_id"]
            assert (await (await client.get(f"{RUNS}/{run_id}", headers=AUTH)).json())["state"] == "running"

            # An existing scenario starts the run too, one at a time.
            busy = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe_run": start})
            assert busy.status == 409 and "run_conflict" in await busy.text()
            # A refused run changes nothing of the scenario.
            owned = {"name": "a", "owner": "acme", "recipe_run": start}
            assert (await client.post("/reef/scenarios", headers=AUTH, json=owned)).status == 409
            (listed,) = (await (await client.get("/reef/scenarios", headers=AUTH)).json())["scenarios"]
            assert listed["owner"] == "a"
            assert (await client.post(f"{RUNS}/{run_id}/stop", headers=AUTH)).status == 200
            again = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe_run": start})
            assert again.status == 200 and (await again.json())["recipe_run"]["run_id"] != run_id

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("exists", [False, True])
def test_no_other_run_starts_between_the_check_of_a_request_and_its_run(tmp_path: Path, monkeypatch, exists) -> None:
    """Another caller tries to start a run right before this request starts its own. The request holds the
    scenario's lock since its check, so the other caller waits, and the request does what it answers."""
    app = assembly.build_app(deployment(tmp_path), environ={})
    dispatcher = app[REQUEST_HANDLING_KEY].dispatcher
    source = directory_source()
    start = {"source": source_digest(source)}
    start_run = scenario_routes.start_recipe_run
    waited: list[bool] = []

    def other_caller() -> None:
        # It starts a run only when it needs not wait for the lock.
        with dispatcher.lifecycle.registry.lock_for("a", blocking=False) as acquired:
            waited.append(not acquired)
            if acquired:
                start_run(dispatcher.lifecycle.access, "a", check_recipe_run(dispatcher.live, "a", start))

    def start_after_the_other_caller(*args):
        other = threading.Thread(target=other_caller)
        other.start()
        other.join()
        return start_run(*args)

    monkeypatch.setattr(scenario_routes, "start_recipe_run", start_after_the_other_caller)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            path = f"/reef/recipe-sources/{start['source']}"
            assert (await client.put(path, headers=AUTH, data=source)).status == 200
            if exists:
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            request = {"name": "a", "owner": "acme", "recipe_run": start}
            answer = await client.post("/reef/scenarios", headers=AUTH, json=request)
            assert answer.status == (200 if exists else 201), await answer.text()
            body = await answer.json()
            assert waited == [True] and body["owner"] == "acme"
            (listed,) = (await (await client.get(RUNS, headers=AUTH)).json())["runs"]
            assert listed["run_id"] == body["recipe_run"]["run_id"]
            # The lock is free again: the other caller now gets the conflict.
            assert (await client.post(RUNS, headers=AUTH, json=start)).status == 409

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("missing", "setting"), [("recipe_api_url", "reef.recipe-api-url"), ("recipe_sources", "reef.recipe-sources")]
)
def test_a_deployment_that_cannot_run_a_round_refuses_the_start_of_a_run(
    tmp_path: Path, missing: str, setting: str
) -> None:
    app = assembly.build_app(replace(deployment(tmp_path), **{missing: None}), environ={})
    source = directory_source()
    start = {"source": source_digest(source)}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            upload = await client.put(f"/reef/recipe-sources/{start['source']}", headers=AUTH, data=source)
            if missing == "recipe_sources":
                assert upload.status == 501 and setting in await upload.text()
            else:
                assert upload.status == 200
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe_run": start})
            assert created.status == 501 and f"set {setting}" in await created.text()
            assert (await (await client.get("/reef/scenarios", headers=AUTH)).json())["scenarios"] == []
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            refused = await client.post(RUNS, headers=AUTH, json=start)
            error = (await refused.json())["error"]
            assert (refused.status, error["code"], error["retryable"]) == (501, "not_implemented", False)
            assert f"set {setting}" in error["message"]
            assert (await (await client.get(RUNS, headers=AUTH)).json())["runs"] == []

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("sandbox", [None, {"provider": "e2b", "e2b_template": "reef-recipe-round"}])
@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            directory_source(MANIFEST.replace(b"timeout_sec: 600", b"timeout_sec: 600, secrets: [HF_TOKEN]")),
            "src.secrets names ['HF_TOKEN']",
        ),
        (
            directory_source(files={"environment/docker-compose.yaml": b"services: {}\n"}),
            "remove environment/docker-compose.yaml",
        ),
    ],
    ids=["secrets", "compose"],
)
def test_a_recipe_that_a_sandbox_of_its_own_cannot_run_does_not_start(
    tmp_path: Path, sandbox: dict[str, str] | None, source: bytes, reason: str
) -> None:
    """Control reads the setting alone: only the evaluation service needs the provider's credentials."""
    settings = replace(deployment(tmp_path), recipe_round_sandbox=sandbox)
    app = assembly.build_app(settings, environ={}, components=frozenset({"control", "data"}))
    # Control queues the rounds of such a deployment for the workers that have these sandboxes.
    kind = "recipe_round" if sandbox is None else "recipe_round_isolated"
    assert app[REQUEST_HANDLING_KEY].dispatcher.lifecycle.round_loop.round_kind == kind
    start = {"source": source_digest(source)}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            await client.put(f"/reef/recipe-sources/{start['source']}", headers=AUTH, data=source)
            answer = await client.post(RUNS, headers=AUTH, json=start)
            text = await answer.text()
            runs = (await (await client.get(RUNS, headers=AUTH)).json())["runs"]
            if sandbox is None:
                assert answer.status == 201 and len(runs) == 1, text
            else:
                assert answer.status == 400 and runs == [], text
                assert "sandbox.recipe-rounds" in text and reason in text

    asyncio.run(run())


@pytest.mark.integration
def test_a_run_start_names_a_source_and_holds_a_directory() -> None:
    directory = RecipeDirectory(RecipeManifest.parse(yaml.safe_load(MANIFEST)), None)
    assert RecipeRunStart("a" * 64, directory).directory is directory
    for source in ("", "A" * 64, None):
        with pytest.raises(RecipeSourceError, match="64 lowercase hex digits"):
            RecipeRunStart(source, directory)
    with pytest.raises(TypeError, match="RecipeDirectory"):
        RecipeRunStart("a" * 64, {"name": "demo"})


@pytest.mark.integration
def test_a_recipe_that_trains_an_undeclared_component_does_not_run(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source(MANIFEST.replace(b"version:", b"target: harness\nversion:"))
    digest = source_digest(source)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
            assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)).status == 200
            refused = await client.post(RUNS, headers=AUTH, json={"source": digest})
            assert refused.status == 400
            assert "does not declare" in await refused.text()
            # Only the service token starts a run.
            other = await client.post(RUNS, json={"source": digest})
            assert other.status == 401

    asyncio.run(run())


@pytest.mark.integration
def test_recipe_sources_take_either_form_of_a_reference_and_a_bad_one_stops_startup_first(tmp_path: Path) -> None:
    # A class reference as a string parses like the module-and-config form.
    named = service_config_from_mapping({"reef": {"recipe_sources": "reef.control.recipe.sources:DirectorySources"}})
    assert named.recipe_sources == "reef.control.recipe.sources:DirectorySources"
    # A directory without a path is refused before startup opens the coordination store or the live objects.
    opened: list[str] = []
    bad = replace(deployment(tmp_path), recipe_sources={"module": "directory", "config": {}})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(assembly, "open_service_coordination", lambda settings: opened.append("coordination"))
        with pytest.raises(PluginConfigError, match="take path"):
            assembly.build_dispatcher(bad, environ={})
    assert opened == []


@pytest.mark.integration
def test_a_recipe_names_only_objectives_of_the_backend_that_trains_its_target(tmp_path: Path) -> None:
    sources = DirectorySources(tmp_path / "sources")
    manifest = MANIFEST.replace(b"version:", b"target: harness\nversion:").replace(
        b"permissions: {actions: [train]}", b"permissions: {actions: [train], objectives: [reefine]}"
    )
    data = directory_source(manifest)
    sources.put(source_digest(data), data)
    components = {"weights": frozenset({"sft"}), "harness": HarnessFacts.builtin_algorithms}
    # The harness methods are the harness target's objectives; the weights backend's names are not.
    assert read_recipe_directory(source_digest(data), {}, sources, components).manifest.target == "harness"
    with pytest.raises(RecipeConfigError, match=r"names \['reefine'\], which the harness backend does not have"):
        read_recipe_directory(source_digest(data), {}, sources, {**components, "harness": frozenset({"another"})})
    # A backend that lists no names checks each job's objective itself.
    assert read_recipe_directory(source_digest(data), {}, sources, {"harness": None}).manifest.target == "harness"


# Fixes: 5cd2b1311, 4a3e2c936
@settings(max_examples=5, deadline=None)
@given(st.from_regex("demo-[a-z]{1,8}", fullmatch=True), st.integers(1, 4))
def test_rejected_starts_leave_the_name_free_but_deletion_retires_it(name, retries):
    with TemporaryDirectory() as temporary:
        app = assembly.build_app(deployment(Path(temporary)), environ={})

        async def run():
            async with TestClient(TestServer(app)) as client:
                for i in range(retries):
                    rejected = await client.post(
                        "/reef/scenarios", headers=AUTH, json={"name": name, "recipe_run": {"source": f"{i:064x}"}}
                    )
                    assert rejected.status == 400 and "keeps no recipe source" in await rejected.text()
                    assert (await (await client.get("/reef/scenarios", headers=AUTH)).json())["scenarios"] == []
                created = await client.post("/reef/scenarios", headers=AUTH, json={"name": name})
                assert created.status == 201
                removed = await client.delete(f"/reef/scenarios/{name}", headers=AUTH)
                assert removed.status == 200
                for _ in range(retries):
                    again = await client.post("/reef/scenarios", headers=AUTH, json={"name": name})
                    assert again.status == 409 and "was deleted" in await again.text()

        asyncio.run(run())
