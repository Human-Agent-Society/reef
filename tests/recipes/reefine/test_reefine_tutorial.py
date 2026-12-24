"""Guarantees of the recipes/beta/reefine/examples demos, hermetic: the deployment files run recipe directories and
answer in text or with an agent, the driver parses and installs a source tree locally, the demo requests and the
measurement's fixed list pass the request screens, the bugfix fixture fails its one test, and the README examples have
valid shell syntax and local links resolve."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from tests.support.config_helpers import load_deployment

from reef.config.parsing import service_config_from_mapping
from reef.control.ingest import training_request_refusal
from reef.harness.tree.checks import directive_shaped, secret_shaped
from reef.train.harness_backend.methods.reefine import answer as reefine_answer

REPO_ROOT = Path(__file__).resolve().parents[3]
TUTORIAL = REPO_ROOT / "recipes" / "beta" / "reefine" / "examples"
#: Additional retired concepts in the tutorial; check-doc-contracts.mjs checks simplified terminology repository-wide.
DROPPED_WORDS = (
    r"\blineage\b",
    r"\battribution\b",
    r"\bexecution runtime\b",
    r"\bTrack [AB]\b",
    r"\bscored records\b",
    r"\bnever stops\b",
    r"\bnever pauses\b",
)


@pytest.fixture
def run_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """recipes/beta/reefine/examples/run.py as a module, loaded from its path: it is a script, not a package."""
    monkeypatch.setenv("REEFINE_MODEL", "provider/model-a")
    spec = importlib.util.spec_from_file_location("harness_requests_run", TUTORIAL / "run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("run.py could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The variables that the deployment files read."""
    monkeypatch.setenv("REEF_UPSTREAM_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("REEF_UPSTREAM_API_KEY", "dummy")
    monkeypatch.setenv("REEF_TOKEN", "example-token")


@pytest.mark.usefixtures("deployment")
@pytest.mark.parametrize("name", ["serve.yaml", "serve-demo.yaml"])
def test_the_deployment_files_run_recipe_directories(name: str) -> None:
    path = TUTORIAL / "configs" / name
    service = service_config_from_mapping(load_deployment(path))
    assert service.port == 8901 and tuple(service.tokens) == ("example-token",)
    assert service.recipe_api_url == "http://host.docker.internal:8901"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["reef"]["recipe-sources"]["module"] == "reef.plugins.recipe_host:DirectorySources"
    assert config["harness"]["adapter"] == "pi"


def test_the_demos_answer_in_text_and_keep_their_state_under_work() -> None:
    config = yaml.safe_load((TUTORIAL / "configs" / "serve-demo.yaml").read_text(encoding="utf-8"))
    assert config["harness"]["agent"] is None
    work = "recipes/beta/reefine/examples/work/"
    storage = config["storage"]
    for key in ("agent-record-dir", "artifact-repository", "artifact-work-dir", "artifact-cache-dir"):
        assert storage[key].startswith(work)
    assert config["reef"]["run-dir"].startswith(work) and config["harness"]["state_dir"].startswith(work)
    assert config["reef"]["recipe-sources"]["config"]["path"].startswith(work)
    # The agent of serve.yaml works in a step's directory, and pi reads every AGENTS.md above it: not this checkout's.
    serve = yaml.safe_load((TUTORIAL / "configs" / "serve.yaml").read_text(encoding="utf-8"))
    assert not Path(serve["harness"]["state_dir"]).expanduser().resolve().is_relative_to(REPO_ROOT)


def test_run_py_help_names_the_modes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def help_of(*arguments: str) -> str:
        """What ``python run.py <arguments> --help`` prints."""
        monkeypatch.setattr(sys, "argv", ["run.py", *arguments, "--help"])
        with pytest.raises(SystemExit) as ended:
            runpy.run_path(str(TUTORIAL / "run.py"), run_name="__main__")
        assert ended.value.code == 0
        return capsys.readouterr().out

    modes = help_of()
    for mode in ("install", "bugfix", "research", "measure"):
        assert mode in modes
    assert "--n" in help_of("measure")


def test_run_sh_refuses_an_unknown_mode_before_touching_anything() -> None:
    for argv in ([], ["nope"]):
        done = subprocess.run(["bash", str(TUTORIAL / "run.sh"), *argv], capture_output=True, text=True)
        assert done.returncode == 2
        assert "usage: ./run.sh bugfix | research | measure" in done.stderr


def test_the_measurement_requests_pass_the_request_screens(run_module) -> None:
    """The fixed list becomes the method's input: none of it may trip the directive or
    credential screen, and the default --n has that many to send."""
    requests = run_module.MEASURE_REQUESTS
    assert len(requests) >= 10 and len(set(requests)) == len(requests)
    for text in requests:
        assert not directive_shaped(text), text
        assert not secret_shaped(text), text
        assert training_request_refusal(text) is None, text
        assert "\n" not in text and len(text) <= 4000


def test_the_demo_requests_are_the_fenced_text_and_pass_the_request_screens(run_module) -> None:
    for demo in ("bugfix", "research"):
        text = run_module.request_text(demo)
        assert text and "\n" not in text
        assert text in (TUTORIAL / "demos" / f"{demo}.md").read_text(encoding="utf-8")
        assert training_request_refusal(text) is None
        assert demo in run_module.SHOW_PROMPTS
    assert "reproduce it first with a failing test" in run_module.request_text("bugfix")
    assert "answer with citations" in run_module.request_text("research")


def test_the_driver_reads_the_patch_of_a_job_as_the_page_does(run_module) -> None:
    patch = {"rules.md": None, "extensions/speak.ts": "export default function (pi) {}", "notes.txt": "x"}
    metrics = {"patch": patch, "patch_parts": {"rules.md": "rules", "extensions/speak.ts": "extension"}}
    assert run_module.changes_of(metrics) == ["write extensions/speak.ts", "write notes.txt", "remove rules.md"]
    # A path that no part takes has no part: the page shows it as "?".
    assert run_module.parts_of(metrics) == ["?", "extension", "rules"]
    assert run_module.changes_of({}) == [] and run_module.parts_of({}) == []
    row = {"artifact_id": "a", "metrics": {"training_request": {"id": "ask"}}}
    assert run_module.request_row([{"metrics": None}, row], "ask") is row
    assert run_module.request_row([row], "other") is None


def test_the_measurement_counts_how_the_requests_ended(run_module) -> None:
    ends = ("served", "served", "waits", "unhealthy", "no version", "no end", "refused")
    results = [{"filed": True, "result": result} for result in ends] + [{"filed": False, "result": "refused"}]
    assert run_module.totals_of(results) == {"filed": 7, "answered": 4, "served": 2, "waiting": 1}


def test_install_renders_the_source_tree_for_pi_with_a_binding_at_this_reef(run_module, tmp_path, monkeypatch) -> None:
    """The demo is the client: it pulls the source tree, checks what the snapshot requires on this machine, and
    renders the tree locally with its own model binding; a snapshot that requires what the machine lacks stops it."""
    manifest: dict = {"artifact_id": "r1", "files": {"rules.md": "Answer briefly.\n"}, "requires": []}
    paths: list[str] = []

    class Client:
        def get(self, path, extra_headers=None):
            paths.append(path)
            return manifest

    monkeypatch.setattr(run_module, "service_client", Client)
    monkeypatch.setattr(run_module, "INSTALL_ROOT", tmp_path / "harness")
    assert run_module.install() == "r1" and paths == ["/reef/harness?form=source"]
    rendered = tmp_path / "harness" / "pi-agent"
    assert "Answer briefly." in (tmp_path / "harness" / "plugin" / "rules.md").read_text()
    models = json.loads((rendered / "models.json").read_text())
    assert run_module.SERVICE_URL in models["providers"]["reef"]["baseUrl"]
    assert models["providers"]["reef"]["headers"] == {"x-reef-scenario": run_module.SCENARIO}
    record = json.loads((tmp_path / "harness" / run_module.SNAPSHOT_FILE).read_text())
    assert record["artifact_id"] == "r1" and "plugin/rules.md" in record["files"]
    assert "release_id" not in record
    assert run_module.installed_artifact() == "r1"
    # An older install names no artifact: it reads as nothing installed, and the next install replaces it.
    (tmp_path / "harness" / run_module.SNAPSHOT_FILE).write_text(json.dumps({"release_id": "storage:old"}))
    assert run_module.installed_artifact() is None
    monkeypatch.delenv("REEF_DEMO_PHONE", raising=False)
    manifest["requires"] = [{"name": "REEF_DEMO_PHONE", "kind": "env", "prompt": "The phone number to text"}]
    assert run_module.install("r2") is None and paths[-1] == "/reef/harness?form=source&artifact_id=r2"


def test_the_workspace_fixture_fails_exactly_one_test() -> None:
    workspace = TUTORIAL / "demos" / "workspace"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(workspace)],
        cwd=workspace,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    assert re.search(r"\b1 failed\b", done.stdout), done.stdout
    assert "passed" not in done.stdout.splitlines()[-1]


def test_readme_shell_examples_have_valid_syntax() -> None:
    readme = (TUTORIAL / "README.md").read_text(encoding="utf-8")
    commands = re.findall(r"```bash\n(.*?)```", readme, re.DOTALL)
    assert commands
    for command in commands:
        done = subprocess.run(["bash", "-n"], input=command, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_readme_local_links_and_terminology() -> None:
    readme = (TUTORIAL / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", readme)
    assert links
    for link in links:
        if link.startswith(("https://", "http://", "#")):
            continue
        assert (TUTORIAL / link.partition("#")[0]).exists(), link
    for pattern in DROPPED_WORDS:
        assert re.search(pattern, readme, re.IGNORECASE) is None, pattern


def test_the_example_is_listed_with_the_beta_recipes() -> None:
    listing = (REPO_ROOT / "recipes" / "README.md").read_text(encoding="utf-8")
    assert "beta/reefine/README.md" in listing
    for name in (
        "run.sh",
        "run.py",
        "pyproject.toml",
        "configs/serve-demo.yaml",
        "demos/bugfix.md",
        "demos/research.md",
    ):
        assert (TUTORIAL / name).is_file(), name
    assert os.access(TUTORIAL / "run.sh", os.X_OK)


def test_the_model_call_budget_follows_the_environment(monkeypatch) -> None:
    """run.sh exports REEF_REEFINE_CALL_TIMEOUT_S because the method package's defaults (60 s for a failure step,
    120 s for a request) are short of what a local 26B model needs, and pins REEF_REEFINE_CALL_MAX_TOKENS at the
    package's request default of 16384, the budget a thinking model needs; unset, the defaults stand."""
    monkeypatch.delenv("REEF_REEFINE_CALL_TIMEOUT_S", raising=False)
    assert reefine_answer.timeout_s(120.0) == 120.0
    monkeypatch.setenv("REEF_REEFINE_CALL_TIMEOUT_S", "900")
    assert reefine_answer.timeout_s(120.0) == 900.0
    monkeypatch.setenv("REEF_REEFINE_CALL_TIMEOUT_S", " ")
    assert reefine_answer.timeout_s(60.0) == 60.0
    monkeypatch.delenv("REEF_REEFINE_CALL_MAX_TOKENS", raising=False)
    assert reefine_answer.max_tokens(16384) == 16384
    monkeypatch.setenv("REEF_REEFINE_CALL_MAX_TOKENS", "32768")
    assert reefine_answer.max_tokens(16384) == 32768
    monkeypatch.setenv("REEF_REEFINE_CALL_MAX_TOKENS", "16k")
    assert reefine_answer.max_tokens(16384) == 16384
    run_sh = (TUTORIAL / "run.sh").read_text(encoding="utf-8")
    assert 'REEF_REEFINE_CALL_TIMEOUT_S="${REEF_REEFINE_CALL_TIMEOUT_S:-900}"' in run_sh
    assert 'REEF_REEFINE_CALL_MAX_TOKENS="${REEF_REEFINE_CALL_MAX_TOKENS:-16384}"' in run_sh
