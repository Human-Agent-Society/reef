"""The harness backend's facts: what it states from its settings without a method or an executor, and that the
component agrees."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from reef.artifact.artifact import Artifact
from reef.core.errors import ConfigError
from reef.core.snapshot import RootSource
from reef.execution.sandbox.config import build_executor
from reef.harness.runs.harness_models import HarnessModels
from reef.harness.tree.tree import HarnessTree
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings
from tests.support.harness_jobs import PI_SEED
from tests.support.scenario_roots import refusal

ITEM = RootSource("item", item="upload-1", uri="file:///upload/", version="")


def settings_of(tmp_path: Path, adapter: str) -> HarnessDeploymentSettings:
    return HarnessDeploymentSettings(adapter=adapter, state_dir=str(tmp_path / "harness"))


def tree_root(directory: Path, files: dict[str, str]) -> ScenarioRoot:
    """A root whose files are ``files``, in ``directory``."""
    for relative, text in files.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return ScenarioRoot(Artifact.local(directory), ITEM)


@pytest.mark.integration
@pytest.mark.parametrize("adapter", ["pi", "codex"])
def test_adapter_repair_restores_agreement_between_facts_and_materialized_starts(tmp_path, adapter) -> None:
    with pytest.raises(ConfigError, match="no-such-adapter"):
        HarnessFacts.from_settings(settings_of(tmp_path, "no-such-adapter"))
    settings = settings_of(tmp_path, adapter)
    facts = HarnessFacts.from_settings(settings)
    assert (facts.name, facts.artifact_format, facts.descriptor.name) == ("harness", None, adapter)
    # The seed tree is the scenario's: the backend alone starts from the empty tree.
    assert facts.default_start_inputs == {"seed": HarnessTree({}).checksum()}
    component = HarnessTrainingComponent(settings, HarnessModels(None, adapter), executor=build_executor(None))
    try:
        assert component.facts == facts
        assert facts.default_start_inputs == facts.default_start().inputs
        assert facts.default_start().files == {}
        roots = [
            tree_root(tmp_path / "pi-seed", dict(PI_SEED.files)),
            tree_root(tmp_path / "unknown", {"not-a-part/file.txt": "x\n"}),
        ]
        answers = [(refusal(facts.check_root_start, root), refusal(component.root_start, root)) for root in roots]
        assert all(mine == theirs for mine, theirs in answers)
        # The pi seed is a pi tree; a file outside every part of the layout is no tree of either adapter.
        assert [mine is None for mine, _ in answers] == [adapter == "pi", False]
        if adapter == "pi":
            start = Path(component.root_start(roots[0]))
            assert HarnessTree.read(start) == PI_SEED
            assert start.name == PI_SEED.checksum()
    finally:
        component.close()


def test_the_facts_need_no_gpu_dependency(tmp_path) -> None:
    code = (
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron', 'tinker'))); "
        "from reef.train.harness_backend.facts import HarnessFacts; "
        "from reef.train.harness_backend.settings import HarnessDeploymentSettings; "
        f"settings = HarnessDeploymentSettings(state_dir={str(tmp_path)!r}); "
        "assert HarnessFacts.from_settings(settings).name == 'harness'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)
