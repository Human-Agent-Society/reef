"""A scenario mounts a recipe directory (RFC #2370): control reads its manifest from a recipe source, checks it
against the deployment, and imports nothing from it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.recipe_sources import tar_gz

from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.recipe.directory import DirectoryRecipe
from reef.control.recipe.sources import source_digest
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import startup as assembly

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
    """A CPU training deployment under ``tmp_path`` whose recipe host keeps recipe sources in a directory."""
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
        recipe_host={
            "module": "subprocess",
            "config": {"sources": {"module": "directory", "config": {"path": str(tmp_path / "sources")}}},
        },
    )


def directory_source(manifest: bytes = MANIFEST) -> bytes:
    """A recipe directory with ``manifest`` as ``recipe.yml``, as the tar.gz of a recipe source."""
    return tar_gz(
        {"recipe.yml": manifest, "environment/Dockerfile": b"FROM python:3.12-slim\n", "src/run.sh": b"#!/bin/bash\n"}
    )


@pytest.mark.unit
def test_a_scenario_mounts_a_recipe_directory_of_a_kept_source(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source()
    digest = source_digest(source)
    mount = {"schema": "reef.recipe/1", "source": digest, "config": {"agent": {"model": "glm6"}}}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe": mount})
            assert refused.status == 400 and "keeps no recipe source" in await refused.text()
            assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)).status == 200

            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe": mount})
            assert created.status == 201, await created.text()
            settings = await (await client.get("/reef/scenarios/a/settings", headers=AUTH)).json()
            assert settings["recipe"] == mount
            recipe = get_dispatcher(app).registry.scenario_recipe("a")
            assert isinstance(recipe, DirectoryRecipe) and recipe.source == digest
            # The mount's config replaces the manifest's config key by key.
            assert recipe.manifest.config == {"agent": {"model": "glm6"}, "lr": 1e-5}

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("files", "mount", "message"),
    [
        ({"recipe.yml": b"schema: reef.recipe/1\nname: demo\n"}, {}, "src is a mapping"),
        ({"README.md": b"no manifest"}, {}, "has no recipe.yml"),
        (None, {"implementation": "recipe"}, "takes the keys"),
        (None, {"schema": "reef.recipe/2"}, "has schema 'reef.recipe/1'"),
        (None, {"config": []}, "config must be an object"),
    ],
)
def test_a_recipe_directory_mount_that_fails_a_check_is_refused(tmp_path: Path, files, mount, message) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source() if files is None else tar_gz(files)
    digest = source_digest(source)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)).status == 200
            body = {"schema": "reef.recipe/1", "source": digest, **mount}
            refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe": body})
            assert refused.status == 400
            assert message in await refused.text()

    asyncio.run(run())


@pytest.mark.unit
def test_a_recipe_directory_that_trains_an_undeclared_component_is_refused(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    source = directory_source(MANIFEST.replace(b"version:", b"target: harness\nversion:"))
    digest = source_digest(source)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)).status == 200
            body = {"schema": "reef.recipe/1", "source": digest}
            refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "a", "recipe": body})
            assert refused.status == 400
            assert "does not declare" in await refused.text()

    asyncio.run(run())
