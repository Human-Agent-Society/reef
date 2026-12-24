"""``reef scenario mount``: a recipe file becomes one recipe object, which the command sends to a running Reef."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from reef.core.errors import DeployConfigError
from reef.deploy.scenario_cli import main, read_recipe_file, recipe_object


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_a_recipe_file_is_one_recipe_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOB_SAMPLES", "4")
    path = write(
        tmp_path / "recipe.yaml",
        "recipe:\n"
        "  implementation: reef.plugins.samples:WeightTrainingRecipe\n"
        "  jobs:\n"
        "    job-samples: ${JOB_SAMPLES}\n"
        "pipeline:\n"
        "  samples: {module: reef.samples.scored_rollout:ScoredRolloutSamples}\n"
        "activation:\n"
        "  module: never\n",
    )
    assert recipe_object(path) == {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        # A reference expands to text; the recipe's checks read the number.
        "jobs": {"job-samples": "4"},
        "pipeline": {"samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples"}},
        "activation": {"module": "never"},
    }


def test_a_recipe_file_holds_only_recipe_sections(tmp_path: Path) -> None:
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: recipe}\ninference: {model-path: m}\n")
    with pytest.raises(DeployConfigError, match="holds inference"):
        recipe_object(path)
    with pytest.raises(DeployConfigError, match="needs a recipe section"):
        recipe_object(write(tmp_path / "activation.yaml", "activation: {module: never}\n"))


class Reef(BaseHTTPRequestHandler):
    """A Reef that answers ``POST /reef/scenarios`` with ``status``, and keeps each request body and header."""

    status = 201
    received: list[tuple[dict, str | None]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.received.append((body, self.headers.get("Authorization")))
        answer = {"scenario": body["name"], "recipe": body["recipe"]} if self.status < 400 else {"error": "refused"}
        data = json.dumps(answer).encode()
        self.send_response(self.status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def reef():
    Reef.received = []
    server = HTTPServer(("127.0.0.1", 0), Reef)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_mount_sends_the_recipe_object_with_the_service_token(
    tmp_path: Path, reef: str, capsys: pytest.CaptureFixture[str]
) -> None:
    Reef.status = 201
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: reef.plugins.samples:WeightTrainingRecipe}\n")
    main(["mount", "math", str(path), "--url", reef, "--token", "secret"])
    assert Reef.received == [
        ({"name": "math", "recipe": {"implementation": "reef.plugins.samples:WeightTrainingRecipe"}}, "Bearer secret")
    ]
    assert json.loads(capsys.readouterr().out)["scenario"] == "math"


def test_mount_sends_the_model_of_the_recipe_file_or_of_the_option(tmp_path: Path, reef: str) -> None:
    Reef.status = 201
    path = write(
        tmp_path / "recipe.yaml",
        "model: ' code-student '\nrecipe: {implementation: reef.plugins.samples:WeightTrainingRecipe}\n",
    )
    assert read_recipe_file(path).model == "code-student"
    # The model is the scenario's, not the recipe's: the recipe object holds no model.
    assert recipe_object(path) == {"implementation": "reef.plugins.samples:WeightTrainingRecipe"}
    main(["mount", "math", str(path), "--url", reef, "--token", "secret"])
    main(["mount", "code", str(path), "--url", reef, "--token", "secret", "--model", "code-teacher"])
    assert [(body["name"], body["model"]) for body, _ in Reef.received] == [
        ("math", "code-student"),
        ("code", "code-teacher"),
    ]
    with pytest.raises(DeployConfigError, match="model is a non-empty string"):
        read_recipe_file(write(tmp_path / "bad.yaml", "model: {name: m}\nrecipe: {implementation: r}\n"))


def test_mount_raises_reef_s_refusal(tmp_path: Path, reef: str) -> None:
    Reef.status = 400
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: reef.plugins.samples:WeightTrainingRecipe}\n")
    with pytest.raises(DeployConfigError, match=r"Reef refused POST /reef/scenarios \(400\): .*refused"):
        main(["mount", "math", str(path), "--url", reef, "--token", "secret"])


def test_mount_reads_the_address_of_reef_from_the_environment(
    tmp_path: Path, reef: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    Reef.status = 201
    monkeypatch.setenv("REEF_URL", reef)
    monkeypatch.setenv("REEF_TOKEN", "secret")
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: reef.plugins.samples:WeightTrainingRecipe}\n")
    main(["mount", "math", str(path)])
    assert [(body["name"], token) for body, token in Reef.received] == [("math", "Bearer secret")]


def test_mount_of_a_recipe_directory_names_the_command_that_runs_it(tmp_path: Path) -> None:
    file = write(tmp_path / "recipe.yaml", "recipe: {implementation: recipe}\n")
    with pytest.raises(DeployConfigError, match=f"is a directory: give the recipe file, {file}$"):
        read_recipe_file(tmp_path)
    manifest = write(tmp_path / "recipe.yml", "schema: reef.recipe/1\nname: demo\n")
    for given in (tmp_path, manifest):
        with pytest.raises(DeployConfigError, match=f"run: reef recipe run SCENARIO {tmp_path}$"):
            read_recipe_file(given)


def test_mount_of_a_binary_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "recipe.tar.gz"
    path.write_bytes(b"\x1f\x8b\x08\x00")
    with pytest.raises(DeployConfigError, match=r"recipe\.tar\.gz is not a text file"):
        read_recipe_file(path)


def test_an_unset_variable_of_a_recipe_file_is_named_without_another_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("JOB_SAMPLES", raising=False)
    path = write(tmp_path / "recipe.yaml", "recipe: {jobs: {job-samples: '${JOB_SAMPLES:?}'}}\n")
    with pytest.raises(DeployConfigError, match=r"JOB_SAMPLES \(recipe\.jobs\.job-samples\)") as refused:
        read_recipe_file(path)
    assert "reef serve" not in str(refused.value)
