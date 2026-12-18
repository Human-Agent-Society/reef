"""Run the Python protocol examples and check the source and deployment excerpts in the guides."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from tests.support.activation_rule_plugin import ComponentRule
from tests.support.artifact_backend_plugin import MemoryArtifactBackend
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines
from tests.support.remote_sandbox_plugin import StandInRemoteExecutor
from tests.support.training_deployment import LocalDeployment, LocalServingFactory

from reef.artifact.repository import ConfigurableRepositoryBackendFactory
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.serving import serving_mode, serving_runtime_config
from reef.deploy.server.startup import DeploymentRecipes
from reef.execution.sandbox.config import build_executor
from reef.harness.adapters import get_adapter
from reef.inference.registry import runtime_factory_for

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDES = (
    REPO_ROOT / "docs" / "developer-guide" / "production-interfaces.rst",
    REPO_ROOT / "docs" / "user-guide" / "connect-an-agent.rst",
)
DEPLOYMENTS = Path(__file__).parent / "data" / "production_interfaces"
#: The directories whose Python modules a Python block of the guide can show.
PYTHON_SOURCES = ("reef", "tests", "recipes", "tutorials")
#: The directories whose YAML files a YAML block of the guide can show: the deployment files that ship, the
#: descriptors of the built-in harness adapters, and the deployment files of this suite.
YAML_SOURCES = ("recipes", "tutorials", "reef/harness/adapters", "tests/contributing/data")
ENVIRONMENT = {
    "REEF_TOKEN": "test-token",
    "REEF_RECORD_DATABASE_URL": "postgresql://reef:secret@database.example/reef",
    "REEF_UPSTREAM_API_KEY": "test-key",
}


@pytest.mark.unit
def test_python_protocol_examples_run_independently_without_site_packages() -> None:
    page = (REPO_ROOT / "docs/reference/python-protocols.rst").read_text(encoding="utf-8")
    examples = code_blocks(page, "python")
    assert examples
    for example, output in zip(examples, code_blocks(page, "text"), strict=True):
        result = subprocess.run(
            [sys.executable, "-E", "-S", "-c", example],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.stdout == output, example


def loaded(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ServiceSettings:
    """The settings of the deployment file ``name`` of this suite, as ``reef serve`` reads them."""
    for variable, value in ENVIRONMENT.items():
        monkeypatch.setenv(variable, value)
    raw = yaml.safe_load((DEPLOYMENTS / name).read_text(encoding="utf-8"))
    # The source is a path outside the repository, so that the load adds no directory of the tests to sys.path.
    config, _ = resolve_deployment_config(raw, None, tmp_path / name)
    return service_config_from_mapping(config)


@pytest.mark.unit
@pytest.mark.parametrize("guide", GUIDES, ids=lambda guide: guide.name)
def test_each_code_block_of_the_guide_is_code_of_the_repository(guide: Path) -> None:
    """A Python block is a run of lines of a module, and a YAML block a run of lines of a YAML file."""
    sources = {
        "python": [path for directory in PYTHON_SOURCES for path in (REPO_ROOT / directory).rglob("*.py")],
        "yaml": [path for directory in YAML_SOURCES for path in (REPO_ROOT / directory).rglob("*.yaml")],
    }
    text = guide.read_text(encoding="utf-8")
    for language, paths in sources.items():
        files = [stripped_lines(path.read_text(encoding="utf-8")) for path in paths]
        blocks = code_blocks(text, language)
        assert blocks, f"{guide.name} shows no {language} block"
        for block in blocks:
            assert any(holds(lines, stripped_lines(block)) for lines in files), f"{guide.name}:\n{block}"


@pytest.mark.unit
def test_the_weights_deployment_names_a_class_that_reef_accepts_at_each_plug_point(monkeypatch, tmp_path) -> None:
    settings = loaded("weights.yaml", monkeypatch, tmp_path)

    # training.backend names the deployment class of the training backend.
    backend = training_deployment_for(settings.training_backend)
    assert isinstance(backend, LocalDeployment)

    # inference.serving names the factory of the serving runtime, which gets inference.serving-config.
    serving = serving_mode(settings, backend)
    assert isinstance(runtime_factory_for(serving), LocalServingFactory)
    assert serving_runtime_config(settings, backend, None)["replicas"] == 2

    # The activation section of the recipe file names the rule, and its config goes to from_config. The rule is the
    # recipe's, as a scenario that mounts the recipe file loads it.
    recipe = DeploymentRecipes(settings, {}).load(recipe_object(DEPLOYMENTS / "weights.recipe.yaml"))
    rule = recipe.activation_rule()
    assert isinstance(rule, ComponentRule) and rule.component == "weights"

    # storage.artifact-backend names the factory of the artifact backend, with its config.
    backend_reference = ConfigurableRepositoryBackendFactory.reference(
        settings.artifact_backend, setting="storage.artifact_backend"
    )
    assert backend_reference.plugin_class is MemoryArtifactBackend and backend_reference.config == {"label": "demo"}
    assert settings.record_backend == "postgres"
    assert settings.record_database_url == ENVIRONMENT["REEF_RECORD_DATABASE_URL"]


@pytest.mark.unit
def test_the_harness_deployment_names_an_adapter_and_a_cloud_sandbox_class(monkeypatch, tmp_path) -> None:
    settings = loaded("harness.yaml", monkeypatch, tmp_path)
    harness = settings.harness_settings
    assert harness is not None and get_adapter(harness["adapter"]).name == "pi"
    executor = build_executor(settings.harness_run_sandbox)
    assert isinstance(executor, StandInRemoteExecutor) and executor.region == "eu"
