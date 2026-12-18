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
        "  implementation: reef.control.recipe:WeightTrainingRecipe\n"
        "  jobs:\n"
        "    job-samples: ${JOB_SAMPLES}\n"
        "pipeline:\n"
        "  samples: {module: reef.samples.scored_rollout:ScoredRolloutSamples}\n"
        "activation:\n"
        "  module: never\n"
        "recipes:\n"
        "  agent: {protocol: reef.recipe/v1, entrypoint: reef.control.recipe.directed:Directed.run, config: {max_steps: 3}}\n"
        "run-policy: {entrypoints: [agent]}\n",
    )
    assert recipe_object(path) == {
        "implementation": "reef.control.recipe:WeightTrainingRecipe",
        # A reference expands to text; the recipe's checks read the number.
        "jobs": {"job-samples": "4"},
        "pipeline": {"samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples"}},
        "activation": {"module": "never"},
        "recipes": {
            "agent": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 3},
            }
        },
        "run_policy": {"entrypoints": ["agent"]},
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
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: reef.control.recipe:WeightTrainingRecipe}\n")
    main(["mount", "math", str(path), "--url", reef, "--token", "secret"])
    assert Reef.received == [
        ({"name": "math", "recipe": {"implementation": "reef.control.recipe:WeightTrainingRecipe"}}, "Bearer secret")
    ]
    assert json.loads(capsys.readouterr().out)["scenario"] == "math"


def test_mount_sends_the_model_of_the_recipe_file_or_of_the_option(tmp_path: Path, reef: str) -> None:
    Reef.status = 201
    path = write(
        tmp_path / "recipe.yaml",
        "model: ' code-student '\nrecipe: {implementation: reef.control.recipe:WeightTrainingRecipe}\n",
    )
    assert read_recipe_file(path).model == "code-student"
    # The model is the scenario's, not the recipe's: the recipe object holds no model.
    assert recipe_object(path) == {"implementation": "reef.control.recipe:WeightTrainingRecipe"}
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
    path = write(tmp_path / "recipe.yaml", "recipe: {implementation: reef.control.recipe:WeightTrainingRecipe}\n")
    with pytest.raises(DeployConfigError, match=r"Reef refused the recipe \(400\)"):
        main(["mount", "math", str(path), "--url", reef, "--token", "secret"])
