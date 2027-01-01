"""Slime's facts: what the backend states from its options without Slime's parser, and that the component agrees."""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest
from tests.support.job_data import job_data_ref
from tests.support.scenario_roots import refusal
from tests.support.slime_launch import MODEL, deployment_config, settings_of
from tests.support.slime_stack import worker_args

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.core.snapshot import RootSource
from reef.core.weight_layout import ArtifactFormat
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.component import ScenarioRoot, training_backend_facts
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend.arguments import startup_architecture_arguments
from reef.train.slime_backend.component import MODEL_FILE
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.launch import SlimeDeployment, component_factory

FULL: dict = {}
LORA = {"megatron-lora-rank": 8, "megatron-lora-target-modules": ["linear_qkv", "linear_proj"]}
#: What Slime's parser makes of the LoRA options above: the alpha defaults to the rank.
LORA_PARSED = {
    "megatron_lora_rank": 8,
    "megatron_lora_alpha": 8,
    "megatron_lora_target_modules": ["linear_qkv", "linear_proj"],
}


def component_config(tmp_path: Path, options: dict) -> dict:
    """The component config of a Slime deployment whose training options add ``options``."""
    config = deployment_config(tmp_path, training={"options": {"micro-batch-size": 1, **options}})
    return SlimeDeployment().component_config(settings_of(config))


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    """Slime's parse without Slime: ``parsed(values)`` sets the arguments that the component gets."""
    values: dict = {}
    for module in (slime_component, argument_module):
        monkeypatch.setattr(
            module,
            "prepare_slime_arguments",
            lambda arguments, **options: (worker_args(tmp_path, **values), None),
        )
    monkeypatch.setattr(
        slime_component, "prepare_checkpoint_storage", lambda args, retention, check_capacity=True: None
    )

    def use(**parsed_values: object) -> None:
        # The deployment names no model, so Slime parses no --hf-checkpoint.
        values.clear()
        values.update({"megatron_lora_rank": 0, "hf_checkpoint": None, **parsed_values})

    return use


def roots(tmp_path: Path, facts: SlimeFacts) -> list[ScenarioRoot]:
    """A root of the facts' start of ``MODEL``, one of its inputs with another model, one of other inputs, and one of
    an imported item."""
    artifact = Artifact.local(tmp_path)
    inputs = facts.model_start(MODEL).inputs
    return [
        ScenarioRoot(artifact, RootSource("default", inputs=inputs)),
        ScenarioRoot(artifact, RootSource("default", inputs={**inputs, "model": "/models/other"})),
        ScenarioRoot(artifact, RootSource("default", inputs={**inputs, "other": "input"})),
        ScenarioRoot(artifact, RootSource("item", item="upload-1", uri="file:///upload/", version="")),
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "parsed_values", "artifact_format"),
    [
        (FULL, {}, ArtifactFormat("full")),
        (LORA, LORA_PARSED, ArtifactFormat("adapter", 8, ("q_proj", "k_proj", "v_proj", "o_proj"))),
    ],
)
def test_scenario_roots_match_component_after_recovering_from_a_parser_mismatch(
    tmp_path, parsed, options, parsed_values, artifact_format
) -> None:
    config = component_config(tmp_path, options)
    facts = training_backend_facts(config, model_path=MODEL, environ={})
    assert isinstance(facts, SlimeFacts)
    assert facts.artifact_format == artifact_format
    # A driver using different adapter settings must fail before any roots are exposed.
    parsed(**({} if options else LORA_PARSED))
    expected = (8, 0) if options else (0, 8)
    with pytest.raises(
        RuntimeError, match=rf"as written state .*lora_rank={expected[0]}.* but Slime parsed .*lora_rank={expected[1]}"
    ):
        component_factory(config, MODEL, {})
    parsed(**parsed_values)
    component = component_factory(config, MODEL, {})
    try:
        assert isinstance(component, slime_component.SlimeTrainingComponent)
        assert component.facts == facts
        # Each scenario trains in its own save root, one job at a time: scenarios share the component and take turns.
        assert facts.shares_scenarios and not facts.concurrent_jobs
        # The deployment names no model, so each scenario starts from a base root of the model that it names.
        with pytest.raises(ValueError, match="names no model"):
            facts.default_start()
        start = facts.model_start(MODEL)
        assert dict(start.files) == {BASE_FILE: BaseRoot(start.inputs).to_text()}
        assert start.inputs == {**facts.default_start_inputs, "model": MODEL}
        answers = [
            (refusal(facts.check_root_start, root), refusal(component.root_start, root))
            for root in roots(tmp_path, facts)
        ]
        # Each scenario trains its own model, so only the inputs other than the model must be the configured ones.
        assert [mine is None for mine, _ in answers] == [True, True, False, False]
        assert all(mine == theirs for mine, theirs in answers)
        # Each model starts from startup weights of its own, which name the model, in a save root of each scenario
        # that trains it.
        model_root, other_root = roots(tmp_path, facts)[:2]
        model_start, other_start = Path(component.root_start(model_root)), Path(component.root_start(other_root))
        assert Path(component.root_start(model_root)) == model_start
        assert json.loads((model_start / MODEL_FILE).read_text()) == {"model": MODEL}
        assert model_start != other_start and model_start.parent == other_start.parent
        assert json.loads((other_start / MODEL_FILE).read_text()) == {"model": "/models/other"}
        job = TrainingJob("job-1", "slime", str(other_start), job_data_ref(JobData("data-1", ())), scenario="math")
        assert component.model_of(job) == "/models/other" and component.is_base_start(other_start)
    finally:
        component.close()


@pytest.mark.integration
def test_the_facts_read_each_option_as_the_deployment_writes_it() -> None:
    for rank, alpha, joined in product((1, 4, 16), (None, 8, 32), (False, True)):
        flags = ["--hf-checkpoint=/old", "--megatron-lora-rank=3", "--hf-checkpoint", "/m"]
        flags.extend([f"--megatron-lora-rank={rank}"] if joined else ["--megatron-lora-rank", str(rank)])
        if alpha is not None:
            flags.append(f"--megatron-lora-alpha={alpha}")
        assert SlimeFacts.from_arguments(flags) == SlimeFacts("/m", rank, alpha or rank)
    assert SlimeFacts.from_arguments(["--hf-checkpoint=/m", "--lr=1e-06"]) == SlimeFacts("/m")
    # A list option is a flag with its values after it; the last flag of a name counts, and the alpha defaults.
    arguments = [
        "--hf-checkpoint",
        "/m",
        "--megatron-lora-rank=4",
        "--megatron-lora-target-modules",
        "a",
        "b",
        "--lr=1",
    ]
    assert SlimeFacts.from_arguments([*arguments, "--megatron-lora-rank=16"]) == SlimeFacts("/m", 16, 16, ("a", "b"))
    assert SlimeFacts.from_arguments([*arguments, "--megatron-lora-alpha=32"]) == SlimeFacts("/m", 4, 32, ("a", "b"))
    # Options without --hf-checkpoint name no model: each scenario names its own.
    assert SlimeFacts.from_arguments(["--lr=1e-06"]) == SlimeFacts(None)
    with pytest.raises(ValueError, match="names no model"):
        SlimeFacts.from_arguments(["--hf-checkpoint"])
    with pytest.raises(ValueError, match="are integers"):
        SlimeFacts.from_arguments(["--hf-checkpoint=/m", "--megatron-lora-rank=eight"])
    with pytest.raises(ValueError, match="need a positive lora_rank"):
        SlimeFacts.from_arguments(["--hf-checkpoint=/m", "--megatron-lora-alpha=8"])
    with pytest.raises(ValueError, match="at least 0"):
        SlimeFacts("/m", -1)


@pytest.mark.integration
def test_scenario_models_canonicalize_local_aliases_and_isolate_adapter_roots(tmp_path) -> None:
    config = {"type": SlimeDeployment.component_type, "settings": {"training_backend_options": {"lr": 1e-6}}}
    facts = training_backend_facts(config, model_path="", environ={})
    assert isinstance(facts, SlimeFacts) and facts.hf_checkpoint is None and facts.trains_scenario_models
    # No default start: a scenario that names no model has nothing to start from.
    assert dict(facts.default_start_inputs) == {}
    with pytest.raises(ValueError, match="names no model"):
        facts.default_start()
    start = facts.model_start("org/coder")
    assert dict(start.inputs) == {"model": "org/coder"}
    facts.check_root_start(ScenarioRoot(Artifact.local(tmp_path), RootSource("default", inputs=start.inputs)))
    lora = SlimeFacts(None, 8, 8)
    assert dict(lora.model_start("org/coder").inputs)["lora_rank"] == "8"
    alias = tmp_path / "alias"
    model = tmp_path / "model"
    model.mkdir()
    alias.symlink_to(model)
    assert facts.model_start(str(alias)) == facts.model_start(str(model))
    for creator, other in ((facts, lora), (lora, facts)):
        root = ScenarioRoot(
            Artifact.local(tmp_path), RootSource("default", inputs=creator.model_start(str(alias)).inputs)
        )
        creator.check_root_start(root)
        with pytest.raises(ValueError, match="create the scenario again"):
            other.check_root_start(root)


@pytest.mark.property
def test_the_startup_parse_of_options_without_a_model_gets_a_layout_that_every_parallel_size_divides():
    for tensor, pipeline, virtual, experts in product((1, 3, 4), (3, 4, 6), (1, 2, 3), (1, 5, 8)):
        for first, last in product((0, 2), (0, 3)):
            options = [
                f"--tensor-model-parallel-size={tensor}",
                f"--pipeline-model-parallel-size={pipeline}",
                f"--num-layers-per-virtual-pipeline-stage={virtual}",
                f"--expert-model-parallel-size={experts}",
            ]
            if first:
                options.append(f"--decoder-first-pipeline-num-layers={first}")
            if last:
                options.append(f"--decoder-last-pipeline-num-layers={last}")
            assert startup_architecture_arguments(["--hf-checkpoint=/m", *options]) == ()
            flags = dict(flag[2:].split("=", 1) for flag in startup_architecture_arguments(options))
            heads, layers = int(flags["num-attention-heads"]), int(flags["num-layers"])
            assert heads > 0 and heads % tensor == int(flags["hidden-size"]) % heads == 0
            stages = pipeline - bool(first) - bool(last)
            assert layers > first + last and (layers - first - last) % (stages * virtual) == 0
            assert ("num-experts" in flags) == (experts > 1)
            if experts > 1:
                assert int(flags["num-experts"]) % experts == 0


def test_the_facts_need_no_training_framework() -> None:
    code = (
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron', 'tinker'))); "
        "from reef.core.weight_layout import ArtifactFormat; "
        "from reef.train.component import training_backend_facts; "
        "settings = {'model_path': None, 'training_backend_options': {'megatron-lora-rank': 8}}; "
        "config = {'type': 'reef.train.slime_backend.launch:component_factory', 'settings': settings}; "
        "facts = training_backend_facts(config, model_path='', environ={}); "
        "assert facts.artifact_format.adapter_rank == 8, facts; "
        "assert facts.model_start('org/coder').inputs['model'] == 'org/coder', facts; "
        "assert facts.parameters_schema('trajectory'); "
        "assert {'sft', 'sdpo', 'openclawrl'} <= facts.builtin_algorithms and 'importance_sampling' not in "
        "facts.builtin_algorithms"
    )
    subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)
