"""``reef recipe``: pack a recipe directory, upload it, and start, read and stop a run of it on a running Reef."""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import tarfile
import threading
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.backend import DefaultStart
from reef.cli import main as cli_main
from reef.control.api.app import create_app
from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.errors import DeployConfigError
from reef.core.work.recipe_rounds import RoundOutput, ScriptOutput
from reef.deploy.recipe_cli import ReefServer, pack_recipe_directory, run_recipe
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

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


@pytest.mark.integration
def test_a_packed_directory_has_the_same_bytes_every_time_and_leaves_out_caches(tmp_path: Path) -> None:
    directory = recipe_directory(tmp_path)
    packed = pack_recipe_directory(directory)
    from reef.control.recipe.sources import unpack_source

    for timestamp in (1, 100, 1_000_000):
        for path in directory.rglob("*"):
            os.utime(path, (timestamp, timestamp))
        assert pack_recipe_directory(directory) == packed
    unpacked = tmp_path / "unpacked"
    unpack_source(packed, unpacked)
    assert pack_recipe_directory(unpacked) == packed
    (unpacked / "src/run.py").write_text("print(42)")
    assert source_digest(pack_recipe_directory(unpacked)) != source_digest(packed)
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


@pytest.mark.integration
def test_recipe_run_refuses_bad_config_and_deadline_before_upload(tmp_path: Path, capsys) -> None:
    directory = recipe_directory(tmp_path)
    options = ["recipe", "run", "s", str(directory), "--url", "http://127.0.0.1:9"]
    for option, values, expected in (
        ("--config", ("[1]", "not json", f"@{tmp_path / 'missing.json'}"), "--config is a JSON object or @PATH"),
        ("--deadline", ("2027-01-31T00:00:00", "tomorrow", ""), "--deadline is an ISO 8601 time with a time zone"),
    ):
        for bad in values:
            with pytest.raises(SystemExit) as exited:
                cli_main([*options, option, bad])
            captured = capsys.readouterr()
            assert exited.value.code == 2 and captured.out == ""
            assert expected in captured.err


@pytest.mark.integration
def test_run_uploads_the_directory_creates_the_scenario_and_starts_a_run(tmp_path: Path, capsys, monkeypatch) -> None:
    directory = recipe_directory(tmp_path)
    sources = DirectorySources(tmp_path / "sources")
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    live = live_objects(UploadComponent([], DefaultStart()), runtime)
    dispatcher = dispatcher_for(
        tmp_path, live=replace(live, recipe_sources=sources, recipe_api_url="http://reef.test")
    )
    dispatcher.lifecycle.round_loop.stop()

    async def scenario() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        await server.start_server()
        try:
            url = str(server.make_url("")).rstrip("/")
            reef = ReefServer(url, TOKEN)
            base = ["--url", url, "--token", TOKEN]
            config = tmp_path / "config.json"
            config.write_text('{"min_score": 0.5}')
            digest = source_digest(pack_recipe_directory(directory))

            async def start(name: str, settings: str, deadline: str) -> dict:
                command = ["recipe", "run", name, str(directory), "--config", settings, "--deadline", deadline]
                await asyncio.to_thread(cli_main, [*command, *base])
                return json.loads(capsys.readouterr().out)

            # A file and an offset timestamp must give the same run settings as inline JSON and UTC.
            run = await start("s", config.read_text(), "2096-10-02T07:06:40Z")
            other = await start("other", f"@{config}", "2096-10-02T08:06:40+01:00")
            assert sources.contains(digest)
            for started in (run, other):
                assert (started["source"], started["state"], started["config"]["min_score"]) == (
                    digest,
                    "running",
                    0.5,
                )
                assert (started["deadline"], started["labels"]) == (4e9, {})
            # The commands of the CLI read and stop it.
            await asyncio.to_thread(cli_main, ["recipe", "status", "s", *base])
            assert json.loads(capsys.readouterr().out)["runs"][0]["run_id"] == run["run_id"]
            # The output of a round prints as text; a refusal names why there is none.
            with dispatcher.lifecycle.access.locked("s") as current:
                rounds = scenario_recipe_rounds(current, run["run_id"])
                rounds.write_output(
                    rounds.open(0, 1, None, None), RoundOutput(ScriptOutput("epoch 1\nloss 0.5", True))
                )
            show = ["recipe", "output", "s", run["run_id"], "0"]
            await asyncio.to_thread(cli_main, [*show, "--attempt", "1", *base])
            assert capsys.readouterr().out == (
                "== src, round 0, attempt 1: the end of a longer output ==\nepoch 1\nloss 0.5\n"
                "== tests, round 0, attempt 1: no output ==\n"
            )
            # On a terminal, a script's control characters show and do nothing.
            with dispatcher.lifecycle.access.locked("s") as current:
                rounds = scenario_recipe_rounds(current, run["run_id"])
                printed = RoundOutput(ScriptOutput("10%\r20%\r\n\x1b[2J\x9b1m\tdone\x07\n"))
                rounds.write_output(rounds.open(0, 2, None, None), printed)
            await asyncio.to_thread(cli_main, [*show, *base])
            assert "10%\r20%\r\n\x1b[2J\x9b1m\tdone\x07\n" in capsys.readouterr().out
            with monkeypatch.context() as terminal:
                terminal.setattr("sys.stdout.isatty", lambda: True)
                await asyncio.to_thread(cli_main, [*show, *base])
            assert "10%\n20%\n\\x1b[2J\\x9b1m\tdone\\x07\n" in capsys.readouterr().out
            with pytest.raises(SystemExit):
                await asyncio.to_thread(cli_main, [*show, "--attempt", "3", *base])
            assert "round 0 has no attempt 3" in capsys.readouterr().err
            await asyncio.to_thread(cli_main, ["recipe", "stop", "s", run["run_id"], *base])
            assert json.loads(capsys.readouterr().out)["state"] == "stopped"
            # Without the options, the commands read the environment.
            monkeypatch.setenv("REEF_URL", url)
            monkeypatch.setenv("REEF_TOKEN", TOKEN)
            await asyncio.to_thread(cli_main, ["recipe", "status", "s", run["run_id"]])
            assert json.loads(capsys.readouterr().out)["state"] == "stopped"
            # A key that the recipe does not take.
            with pytest.raises(DeployConfigError, match="no config key 'min-score'; it takes min_score"):
                await asyncio.to_thread(run_recipe, reef, "s", directory, config={"min-score": 0.5})
            # A run that Reef refuses creates no scenario: this deployment declares no harness.
            manifest = directory / "recipe.yml"
            manifest.write_text(MANIFEST.replace("config:", "target: harness\nconfig:").replace("[sft]", "[reefine]"))
            with pytest.raises(DeployConfigError, match="does not declare"):
                await asyncio.to_thread(run_recipe, reef, "refused", directory)
            assert set(dispatcher.lifecycle.registry.directory.names()) == {"s", "other"}
            # A refusal names what Reef said.
            unauthorized = r"^Reef refused PUT \S+ \(401\): unauthenticated: invalid service token"
            with pytest.raises(DeployConfigError, match=f"{unauthorized}$"):
                await asyncio.to_thread(run_recipe, ReefServer(url, "wrong-token"), "s", directory)
            with pytest.raises(DeployConfigError, match=rf"{unauthorized}\. Set REEF_TOKEN or --token"):
                await asyncio.to_thread(run_recipe, ReefServer(url, None), "s", directory)
        finally:
            await server.close()

    try:
        asyncio.run(scenario())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_recipe_repair_uploads_only_the_corrected_directory_and_starts_its_exact_digest(
    tmp_path: Path, capsys
) -> None:
    server = ReefServer("http://127.0.0.1:9", TOKEN)
    with patch.object(ReefServer, "call", autospec=True, side_effect=[{}, {"recipe_run": {"id": "ok"}}]) as send:
        with pytest.raises(DeployConfigError, match=r"holds no recipe\.yml"):
            run_recipe(server, "s", tmp_path)
        directory = recipe_directory(tmp_path)
        (directory / "recipe.yml").write_text("schema: reef.recipe/1\nname: demo\nversion: 1\n")
        with pytest.raises(DeployConfigError, match=r"recipe\.yml"):
            run_recipe(server, "s", directory)
        # A schema that the start of a run refuses is refused before the upload.
        manifest = directory / "recipe.yml"
        manifest.write_text(MANIFEST + "report: report.schema.json\n")
        (directory / "report.schema.json").write_text('{"minProperties": 1}')
        with pytest.raises(DeployConfigError, match="which Reef does not check"):
            run_recipe(server, "s", directory)
        manifest.write_text(MANIFEST)
        (directory / "report.schema.json").unlink()
        with pytest.raises(
            DeployConfigError, match=f"manifest of a recipe directory: give the directory, {directory}$"
        ):
            run_recipe(server, "s", directory / "recipe.yml")
        (directory / "recipe.yml").rename(directory / "recipe.yaml")
        with pytest.raises(DeployConfigError, match=r"rename \S+/recipe\.yaml to recipe\.yml$"):
            run_recipe(server, "s", directory)
        with pytest.raises(DeployConfigError, match="absent does not exist: give the recipe directory"):
            run_recipe(server, "s", tmp_path / "absent")
        (directory / "recipe.yaml").rename(manifest)
        archive = tmp_path / "recipe.tar.gz"
        archive.write_bytes(pack_recipe_directory(directory))
        (directory / "recipe.yml").write_bytes(archive.read_bytes())
        renamed = tmp_path / "recipe.yaml"
        renamed.write_bytes(archive.read_bytes())
        for path, message in (
            (archive, f"{archive} is a file: give the recipe directory, which holds recipe.yml"),
            (renamed, f"{renamed.resolve()} is not a text file"),
            (directory, "recipe.yml is not a text file in UTF-8"),
        ):
            with pytest.raises(SystemExit) as exited:
                cli_main(["recipe", "run", "s", str(path), "--url", "http://127.0.0.1:9"])
            assert exited.value.code == 2
            assert message in capsys.readouterr().err
        send.assert_not_called()
        manifest.write_text(MANIFEST)
        assert run_recipe(server, "s", directory) == {"id": "ok"}
        upload, start = send.call_args_list
        digest = source_digest(archive.read_bytes())
        assert upload.args == (
            server,
            "PUT",
            f"/reef/recipe-sources/{digest}",
            archive.read_bytes(),
            "application/gzip",
        )
        assert start.args[:3] == (server, "POST", "/reef/scenarios")
        assert json.loads(start.args[3]) == {"name": "s", "recipe_run": {"source": digest}}


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.sampled_from(["status", "output", "stop"]),
    st.sampled_from(["", "reef.test:8900", "http://", "http://[::1", "http://reef.test:port"]),
    st.sampled_from(["\n", "\r", "é", "\x1b"]),
)
@example("status", "", "\n")
@example("status", "reef.test:8900", "\n")
@example("status", "http://", "\n")
@example("status", "http://[::1", "\n")
@example("status", "http://reef.test:port", "\n")
@example("output", "http://", "\r")
@example("stop", "http://", "é")
def test_recipe_help_and_connection_diagnostics_are_safe_even_when_a_token_is_invalid(
    command: str, url: str, invalid: str
) -> None:
    def invoke(*args: str) -> str:
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output), pytest.raises(SystemExit) as caught:
            cli_main(["recipe", command, *args])
        assert caught.value.code == (0 if "--help" in args else 2)
        assert "secret-value" not in output.getvalue()
        return output.getvalue()

    with (
        patch.dict(os.environ, {"REEF_URL": "", "REEF_TOKEN": "secret-value" + invalid}),
        patch.object(ReefServer, "call", side_effect=AssertionError("unexpected request")),
    ):
        text = " ".join(invoke("--help").split())
        assert {
            "status": "Print the runs of a scenario",
            "output": "Print the end of what src and the tests of one attempt of a round printed, as text.",
            "stop": "Stop a run and cancel its current round.",
        }[command] in text
        assert "scenario The scenario's name." in text
        assert {
            "status": "run_id The run to print",
            "output": "run_id The run of the round",
            "stop": "run_id The run to stop",
        }[command] in text
        names = ["s", "run"] + (["0"] if command == "output" else [])
        error = invoke(*names, "--url", url)
        assert f"the address of Reef is {url!r}: set --url or REEF_URL to an http or https URL" in error
        assert "correct --token or REEF_TOKEN" in invoke(*names, "--url", "http://127.0.0.1:9")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (None, r"did not answer GET /x in 0\.5 seconds"),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{", r"did not answer GET /x in 0\.5 seconds"),
        (b"", "cannot reach Reef at"),
    ],
    ids=["silent", "breaks off", "closes"],
)
def test_interrupted_response_does_not_retry_or_corrupt_the_next_request(answer: bytes | None, message: str) -> None:
    done = threading.Event()
    requests: list[bytes] = []

    def serve(listener: socket.socket) -> None:
        for reply in (answer, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n42"):
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as incoming:
                requests.append(incoming.readline().rstrip())
                while incoming.readline().strip():
                    pass
                if reply:
                    connection.sendall(reply)
                if len(requests) == 1 and reply != b"":
                    done.wait(10)

    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        thread = threading.Thread(target=serve, args=(listener,), daemon=True)
        thread.start()
        server = ReefServer(f"http://127.0.0.1:{listener.getsockname()[1]}", TOKEN, timeout_s=0.5)
        try:
            with pytest.raises(DeployConfigError, match=message):
                server.call("GET", "/x")
            done.set()
            assert server.call("GET", "/next") == 42
        finally:
            done.set()
            thread.join(6)
        assert not thread.is_alive()
        assert requests == [b"GET /x HTTP/1.1", b"GET /next HTTP/1.1"]


@pytest.mark.integration
def test_recipe_commands_percent_encode_scenario_and_run_id() -> None:
    calls: list[tuple[str, str]] = []

    async def respond(request: web.Request) -> web.Response:
        calls.append((request.method, request.raw_path))
        if request.path.endswith("/output"):
            return web.json_response({"round": 0, "attempt": 1, "src": None, "tests": None})
        return web.json_response({})

    scenario = "org/team#1?a=b%20c d"
    run_id = "run/1#x?y=z%20w v"
    quoted_scenario = "org%2Fteam%231%3Fa%3Db%2520c%20d"
    quoted_run = "run%2F1%23x%3Fy%3Dz%2520w%20v"

    async def run() -> None:
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", respond)
        async with TestServer(app) as server:
            base = ["--url", str(server.make_url("")).rstrip("/"), "--token", TOKEN]
            await asyncio.to_thread(cli_main, ["recipe", "status", scenario, *base])
            await asyncio.to_thread(cli_main, ["recipe", "status", scenario, run_id, *base])
            await asyncio.to_thread(cli_main, ["recipe", "output", scenario, run_id, "0", *base])
            await asyncio.to_thread(cli_main, ["recipe", "stop", scenario, run_id, *base])

    asyncio.run(run())
    assert calls == [
        ("GET", f"/reef/scenarios/{quoted_scenario}/recipe-runs"),
        ("GET", f"/reef/scenarios/{quoted_scenario}/recipe-runs/{quoted_run}"),
        ("GET", f"/reef/scenarios/{quoted_scenario}/recipe-runs/{quoted_run}/rounds/0/output"),
        ("POST", f"/reef/scenarios/{quoted_scenario}/recipe-runs/{quoted_run}/stop"),
    ]
