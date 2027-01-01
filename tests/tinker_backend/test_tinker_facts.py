"""The facts of the Tinker and the Spindle full-parameter backends: what each states from its settings without a
client, and that its component agrees."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.sources import REFERENCE_FILE, HuggingFaceRevision
from reef.core.snapshot import RootSource
from reef.core.weight_layout import ArtifactFormat
from reef.train.component import ScenarioRoot, TrainingBackendFacts, TrainingComponent, training_backend_facts
from reef.train.spindle_backend.component import SpindleFullTrainingComponent
from reef.train.spindle_backend.facts import SpindleFullFacts
from reef.train.spindle_backend.launch import SpindleFullDeployment
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.client import SingleModelClients
from reef.train.tinker_backend.component import TinkerTrainingComponent
from reef.train.tinker_backend.facts import TinkerFacts
from reef.train.tinker_backend.launch import TinkerDeployment
from reef.train.tinker_backend.parameters import TinkerJobDefaults, tinker_parameters_schema
from reef.train.tinker_backend.settings import TinkerSettings
from tests.support.hugging_face_hub import COMMIT
from tests.support.scenario_roots import refusal
from tests.support.spindle import BASE, SPINDLE, Exporter, SpindleClient
from tests.support.spindle import MODEL as SPINDLE_MODEL
from tests.support.spindle import settings as spindle_settings
from tests.support.tinker_client import MODEL, RemoteClient

ITEM = RootSource("item", item="upload-1", uri="file:///upload/", version="")
#: The job defaults of a deployment that sets none of them: the defaults of ``TinkerServiceSettings``.
DEFAULTS = TinkerJobDefaults(1, 1e-4, 0.0)


def manifest_root(directory: Path, checkpoint: TinkerCheckpoint) -> ScenarioRoot:
    """A root whose files are the manifest of ``checkpoint``, in ``directory``."""
    checkpoint.write(directory)
    return ScenarioRoot(Artifact.local(directory), ITEM)


def reference_root(directory: Path, revision: HuggingFaceRevision | None) -> ScenarioRoot:
    """A root whose files refer to ``revision``, or hold nothing of a start for None, in ``directory``."""
    directory.mkdir()
    if revision is None:
        (directory / "notes.txt").write_text("no start\n")
    else:
        (directory / REFERENCE_FILE).write_text(json.dumps(revision.to_dict()) + "\n")
    return ScenarioRoot(Artifact.local(directory), ITEM)


def default_root(directory: Path, facts: TrainingBackendFacts) -> ScenarioRoot:
    """The root of a new scenario: the files that ``facts.default_start()`` writes, in ``directory``."""
    default = facts.default_start()
    assert default.inputs == facts.default_start_inputs
    directory.mkdir()
    default.write(directory)
    return ScenarioRoot(Artifact.local(directory), RootSource("default", inputs=default.inputs))


def assert_same_answers(
    facts: TrainingBackendFacts, component: TrainingComponent, roots: list[ScenarioRoot], accepted: list[bool]
) -> None:
    """``component`` holds ``facts``, and of ``roots`` the facts and the component accept exactly the ``accepted``
    ones, with the same refusals."""
    assert component.facts == facts
    answers = [(refusal(facts.check_root_start, root), refusal(component.root_start, root)) for root in roots]
    assert [mine is None for mine, _ in answers] == accepted
    assert all(mine == theirs for mine, theirs in answers)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 64), st.sampled_from([None, SPINDLE]), st.integers(1, 16), st.floats(1e-6, 1e-2))
@example(8, None, 1, 1e-4)
@example(32, SPINDLE, 1, 1e-4)
@example(8, None, 4, 0.001)
def test_tinker_deployment_admits_the_same_models_and_defaults_as_its_component(rank, service, batch, rate):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        options = {
            "state_dir": str(root / "state"),
            "lora_rank": rank,
            "batch_size": batch,
            "learning_rate": rate,
            "base_url": service,
        }
        config = {"type": TinkerDeployment.component_type, **options}
        facts = training_backend_facts(config, model_path=MODEL, environ={})
        assert facts == TinkerFacts(MODEL, service, rank, TinkerJobDefaults(batch, rate, 0.0))
        assert facts.artifact_format is None
        assert facts.default_start_inputs == {
            "model": MODEL,
            "lora_rank": str(rank),
            **({} if service is None else {"service": service}),
        }
        assert dict(facts.default_start().files) == {BASE_FILE: BaseRoot(facts.default_start_inputs).to_text()}
        for kind in ("trajectory", "task"):
            assert facts.job_defaults(kind) == {"batch_size": batch, "learning_rate": rate, "kl_coef": 0.0}
            assert set(facts.job_defaults(kind)) <= set(tinker_parameters_schema(kind)["properties"])
        client = RemoteClient()
        with closing(
            TinkerTrainingComponent(MODEL, TinkerSettings(**options), SingleModelClients(MODEL, client))
        ) as component:
            same = TinkerCheckpoint(MODEL, rank, "tinker://a/state", "tinker://a/s", service=service)
            other = replace(same, base_model="other/model")
            roots = [
                manifest_root(root / "same", same),
                manifest_root(root / "rank", replace(same, lora_rank=4 if rank != 4 else 8)),
                manifest_root(root / "model", other),
                manifest_root(root / "service", replace(same, service=SPINDLE if service is None else None)),
                reference_root(root / "empty", None),
                default_root(root / "default", facts),
            ]
            assert_same_answers(facts, component, roots, [True, False, True, False, False, True])
            assert component.start_at(Path(component.root_start(roots[-1]))) == FreshStart(MODEL)
            assert component.start_at(Path(component.root_start(roots[0]))) == same
            assert component.start_at(Path(component.root_start(roots[2]))) == other
            assert client.initializations == 0


@pytest.mark.integration
def test_spindle_reference_and_default_converge_while_a_checkpoint_resumes(tmp_path) -> None:
    settings = spindle_settings(tmp_path)
    config = {
        "type": SpindleFullDeployment.component_type,
        "state_dir": settings.state_dir,
        "base_url": SPINDLE,
        "base": BASE,
        "release_repo": settings.release_repo,
    }
    facts = training_backend_facts(config, model_path=SPINDLE_MODEL, environ={})
    revision = HuggingFaceRevision(SPINDLE_MODEL, COMMIT)
    assert facts == SpindleFullFacts(SPINDLE_MODEL, SPINDLE, revision, DEFAULTS)
    assert facts.artifact_format == ArtifactFormat("full")
    assert facts.default_start_inputs == {"model": BASE, "service": SPINDLE}
    component = SpindleFullTrainingComponent(SPINDLE_MODEL, settings, SpindleClient(), Exporter())
    try:
        assert component.facts == facts
        roots = [
            manifest_root(
                tmp_path / "full",
                TinkerCheckpoint(SPINDLE_MODEL, None, "tinker://a/state", "tinker://a/s", service=SPINDLE),
            ),
            manifest_root(
                tmp_path / "lora",
                TinkerCheckpoint(SPINDLE_MODEL, 8, "tinker://b/state", "tinker://b/s", service=SPINDLE),
            ),
            reference_root(tmp_path / "base", revision),
            reference_root(tmp_path / "other", HuggingFaceRevision(SPINDLE_MODEL, "2" * 40)),
            reference_root(tmp_path / "files", None),
            default_root(tmp_path / "default", facts),
        ]
        assert_same_answers(facts, component, roots, [True, False, True, False, True, True])
        # The default start is the reference to the base revision, and a job from it starts the base's own weights.
        assert dict(facts.default_start().files) == {REFERENCE_FILE: json.dumps(revision.to_dict()) + "\n"}
        default = component.root_start(roots[-1])
        assert component.start_at(Path(default)) == FreshStart(SPINDLE_MODEL)
        assert component.start_at(Path(component.root_start(roots[2]))) == FreshStart(SPINDLE_MODEL)
        assert component.start_at(Path(component.root_start(roots[0]))) == TinkerCheckpoint(
            SPINDLE_MODEL, None, "tinker://a/state", "tinker://a/s", service=SPINDLE
        )
        assert component.root_start(roots[-1]) == default
    finally:
        component.close()


@pytest.mark.property
def test_the_facts_check_their_values() -> None:
    for invalid in (-1, 0, True):
        with pytest.raises(ValueError, match="lora_rank must be a positive int"):
            TinkerFacts(MODEL, None, invalid, DEFAULTS)
        with pytest.raises(ValueError, match="batch_size must be a positive int"):
            TinkerJobDefaults(invalid, 1e-4, 0.0)
    with pytest.raises(ValueError, match="model must be a non-empty string"):
        TinkerFacts("", None, 8, DEFAULTS)
    with pytest.raises(ValueError, match="is not the repo of the base"):
        SpindleFullFacts("other/model", SPINDLE, HuggingFaceRevision.parse(BASE), DEFAULTS)
    with pytest.raises(TypeError, match="defaults must be a TinkerJobDefaults"):
        TinkerFacts(MODEL, None, 8, json.loads("null"))
    with pytest.raises(ValueError, match="learning_rate must be positive"):
        TinkerJobDefaults(1, 0.0, 0.0)


def test_the_facts_need_no_sdk_or_training_framework(tmp_path) -> None:
    code = (
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron', 'tinker', 'modal'))); "
        "from reef.train.component import training_backend_facts; "
        f"tinker = {{'type': {TinkerDeployment.component_type!r}, 'state_dir': {str(tmp_path)!r}}}; "
        f"facts = training_backend_facts(tinker, model_path={MODEL!r}, environ={{}}); "
        "assert (facts.name, facts.builtin_algorithms) == ('tinker', {'sft', 'group_mean_baseline', 'tttd'}), facts; "
        f"spindle = {{**tinker, 'type': {SpindleFullDeployment.component_type!r}, 'base': {BASE!r}, "
        f"'base_url': {SPINDLE!r}, 'release_repo': 'org/releases'}}; "
        f"facts = training_backend_facts(spindle, model_path={SPINDLE_MODEL!r}, environ={{}}); "
        # Spindle runs Tinker's job loop, and so Tinker's built-in algorithms.
        "assert (facts.name, facts.builtin_algorithms) == ('spindle_full', {'sft', 'group_mean_baseline', 'tttd'}), facts"
    )
    subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)
