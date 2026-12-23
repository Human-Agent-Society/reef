"""``reef recipe``: pack a recipe directory, upload it, and start, read and stop a run of it on a running Reef."""

from __future__ import annotations

import asyncio
import io
import json
import os
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

from reef.artifact.backend import DefaultStart
from reef.cli import main as cli_main
from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.errors import DeployConfigError
from reef.deploy.recipe_cli import ReefServer, pack_recipe_directory, read_config, run_recipe

TOKEN = "service-token"
MANIFEST = """\
schema: reef.recipe/1
name: demo
version: "1"
src: {entry: src/run.py, timeout_sec: 60}
config: {min_score: 1.0}
permissions: {actions: [train], objectives: [sft]}
"""


def recipe_directory(root: Path) -> Path:
    directory = root / "demo"
    (directory / "environment").mkdir(parents=True)
    (directory / "src" / "__pycache__").mkdir(parents=True)
    (directory / "recipe.yml").write_text(MANIFEST)
    (directory / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (directory / "src" / "run.py").write_text("#!/usr/bin/env python3\n")
    (directory / "src" / "run.py").chmod(0o755)
    (directory / "src" / "__pycache__" / "run.cpython-312.pyc").write_bytes(b"cache")
    return directory


@pytest.mark.unit
def test_a_packed_directory_has_the_same_bytes_every_time_and_leaves_out_caches(tmp_path: Path) -> None:
    directory = recipe_directory(tmp_path)
    packed = pack_recipe_directory(directory)
    os.utime(directory / "recipe.yml", (1, 1))
    assert pack_recipe_directory(directory) == packed
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
    assert sorted(name for name, member in members.items() if member.isfile()) == [
        "environment/Dockerfile",
        "recipe.yml",
        "src/run.py",
    ]
    assert members["src/run.py"].mode == 0o755 and members["src/run.py"].mtime == 0
    (directory / "link").symlink_to(directory / "recipe.yml")
    with pytest.raises(DeployConfigError, match="symbolic link"):
        pack_recipe_directory(directory)


@pytest.mark.unit
def test_a_config_is_a_json_object_or_a_file_of_one(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"job_samples": 8}')
    assert read_config('{"min_score": 0.5}') == {"min_score": 0.5}
    assert read_config(f"@{tmp_path / 'config.json'}") == {"job_samples": 8}
    for bad in ("[1]", "not json", f"@{tmp_path / 'missing.json'}"):
        with pytest.raises(DeployConfigError, match="--config"):
            read_config(bad)


@pytest.mark.integration
def test_run_uploads_the_directory_creates_the_scenario_and_starts_a_run(tmp_path: Path, capsys) -> None:
    directory = recipe_directory(tmp_path)
    sources = DirectorySources(tmp_path / "sources")
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    live = live_objects(UploadComponent([], DefaultStart()), runtime)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=replace(live, recipe_sources=sources))
    dispatcher.lifecycle.round_loop.stop()

    async def scenario() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        await server.start_server()
        try:
            url = str(server.make_url("")).rstrip("/")
            reef = ReefServer(url, TOKEN)
            run = await asyncio.to_thread(run_recipe, reef, "s", directory, config={"min_score": 0.5})
            digest = source_digest(pack_recipe_directory(directory))
            assert sources.contains(digest)
            assert (run["source"], run["state"], run["config"]["min_score"]) == (digest, "running", 0.5)
            # The commands of the CLI read and stop it.
            base = ["--url", url, "--token", TOKEN]
            await asyncio.to_thread(cli_main, ["recipe", "status", "s", *base])
            assert json.loads(capsys.readouterr().out)["runs"][0]["run_id"] == run["run_id"]
            await asyncio.to_thread(cli_main, ["recipe", "stop", "s", run["run_id"], *base])
            assert json.loads(capsys.readouterr().out)["state"] == "stopped"
            # A run that Reef refuses creates no scenario: this deployment declares no harness.
            manifest = directory / "recipe.yml"
            manifest.write_text(MANIFEST.replace("config:", "target: harness\nconfig:").replace("[sft]", "[reefine]"))
            with pytest.raises(DeployConfigError, match="does not declare"):
                await asyncio.to_thread(run_recipe, reef, "refused", directory)
            assert dispatcher.lifecycle.registry.directory.names() == ("s",)
            # A refusal names what Reef said.
            with pytest.raises(DeployConfigError, match="Reef refused"):
                await asyncio.to_thread(run_recipe, ReefServer(url, "wrong-token"), "s", directory)
        finally:
            await server.close()

    try:
        asyncio.run(scenario())
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_run_refuses_a_directory_without_a_readable_recipe(tmp_path: Path) -> None:
    with pytest.raises(DeployConfigError, match=r"holds no recipe\.yml"):
        run_recipe(ReefServer("http://127.0.0.1:9", TOKEN), "s", tmp_path)
    directory = recipe_directory(tmp_path)
    (directory / "recipe.yml").write_text("schema: reef.recipe/1\nname: demo\nversion: 1\n")
    with pytest.raises(DeployConfigError, match=r"recipe\.yml"):
        run_recipe(ReefServer("http://127.0.0.1:9", TOKEN), "s", directory)
    # A schema that the start of a run refuses is refused before the upload.
    directory = recipe_directory(tmp_path / "schema")
    manifest = directory / "recipe.yml"
    manifest.write_text(manifest.read_text() + "report: report.schema.json\n")
    (directory / "report.schema.json").write_text('{"minProperties": 1}')
    with pytest.raises(DeployConfigError, match="which Reef does not check"):
        run_recipe(ReefServer("http://127.0.0.1:9", TOKEN), "s", directory)
