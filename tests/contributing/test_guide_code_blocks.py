"""Run the Python protocol examples and check the source and deployment excerpts in the guides."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from reef.artifact.backend import ArtifactBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.serving import serving_mode, serving_runtime_config
from reef.evaluation.activation import activation_reference, build_activation_rule
from reef.execution.sandbox.config import build_executor
from reef.harness.adapters import get_adapter
from reef.inference.registry import RuntimeFactory
from tests.support.activation_rule_plugin import ComponentRule
from tests.support.artifact_backend_plugin import MemoryArtifactBackend
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines
from tests.support.remote_sandbox_plugin import StandInRemoteExecutor
from tests.support.training_deployment import LocalDeployment, LocalServingFactory

REPO_ROOT = Path(__file__).resolve().parents[2]
GUIDES = (
    REPO_ROOT / "docs" / "developer-guide" / "production-interfaces.rst",
    REPO_ROOT / "docs" / "user-guide" / "connect-an-agent.rst",
)
DEPLOYMENTS = Path(__file__).parent / "data" / "production_interfaces"
#: The directories and the suffix of the files that a block of the guide can show, by the block's language. The YAML
#: files are the deployment files that ship, the descriptors of the built-in harness adapters, and the deployment
#: files of this suite.
SOURCES = {
    "python": (("reef", "tests", "recipes", "tutorials"), "*.py"),
    "yaml": (("recipes", "tutorials", "reef/harness/adapters", "tests/contributing/data"), "*.yaml"),
}
ENVIRONMENT = {
    "REEF_TOKEN": "test-token",
    "REEF_RECORD_DATABASE_URL": "postgresql://reef:secret@database.example/reef",
    "REEF_UPSTREAM_API_KEY": "test-key",
}


@pytest.mark.integration
def test_the_protocol_examples_run_without_site_packages_and_give_the_same_results_together() -> None:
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

    combined = subprocess.run(
        [sys.executable, "-E", "-S", "-c", "\n".join(examples)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert combined.stdout == "".join(code_blocks(page, "text"))


def loaded(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ServiceSettings:
    """The settings of the deployment file ``name`` of this suite, as ``reef serve`` reads them."""
    for variable, value in ENVIRONMENT.items():
        monkeypatch.setenv(variable, value)
    raw = yaml.safe_load((DEPLOYMENTS / name).read_text(encoding="utf-8"))
    # The source is a path outside the repository, so that the load adds no directory of the tests to sys.path.
    config, _ = resolve_deployment_config(raw, None, tmp_path / name)
    return service_config_from_mapping(config)


@pytest.mark.integration
def test_guide_excerpts_match_source_lines_exactly_and_reject_a_changed_line() -> None:
    """A Python block is a run of lines of a module, and a YAML block a run of lines of a YAML file."""
    for language, (directories, pattern) in SOURCES.items():
        files = [
            stripped_lines(path.read_text(encoding="utf-8"))
            for directory in directories
            for path in (REPO_ROOT / directory).rglob(pattern)
        ]
        for guide in GUIDES:
            blocks = code_blocks(guide.read_text(encoding="utf-8"), language)
            assert blocks, f"{guide.name} shows no {language} block"
            for block in blocks:
                edited = [*stripped_lines(block), f"obsolete {guide.name} {language}"]
                assert not any(holds(lines, edited) for lines in files)
                assert any(holds(lines, stripped_lines(block)) for lines in files), f"{guide.name}:\n{block}"


@pytest.mark.integration
def test_switching_between_harness_and_weight_deployments_preserves_each_resolved_plugin(monkeypatch, tmp_path):
    weights = loaded("weights.yaml", monkeypatch, tmp_path)

    # training.backend names the deployment class of the training backend.
    backend = training_deployment_for(weights.training_backend)
    assert isinstance(backend, LocalDeployment)

    # inference.serving names the factory of the serving runtime, which gets inference.serving-config.
    serving = serving_mode(weights, backend)
    assert isinstance(RuntimeFactory.named(serving), LocalServingFactory)
    assert serving_runtime_config(weights, backend, None)["replicas"] == 2

    # The activation setting of a scenario names the rule, and its config goes to from_config.
    section = yaml.safe_load((DEPLOYMENTS / "weights.activation.yaml").read_text(encoding="utf-8"))["activation"]
    rule = build_activation_rule(activation_reference(section))
    assert isinstance(rule, ComponentRule) and rule.component == "weights"

    # storage.artifact-backend names the factory of the artifact backend, with its config.
    backend_reference = ArtifactBackend.reference(weights.artifact_backend, setting="storage.artifact_backend")
    assert backend_reference.plugin_class is MemoryArtifactBackend and backend_reference.config == {"label": "demo"}
    assert weights.record_backend == "postgres"
    assert weights.record_database_url == ENVIRONMENT["REEF_RECORD_DATABASE_URL"]
    settings = loaded("harness.yaml", monkeypatch, tmp_path)
    harness = settings.harness_settings
    assert harness is not None and get_adapter(harness["adapter"]).name == "pi"
    executor = build_executor(settings.harness_run_sandbox)
    assert isinstance(executor, StandInRemoteExecutor) and executor.region == "eu"
    again = loaded("weights.yaml", monkeypatch, tmp_path)
    assert again == weights and again != settings
    assert loaded("harness.yaml", monkeypatch, tmp_path) == settings
    assert serving_runtime_config(again, training_deployment_for(again.training_backend), None)["replicas"] == 2
    assert build_executor(settings.harness_run_sandbox).region == "eu"
