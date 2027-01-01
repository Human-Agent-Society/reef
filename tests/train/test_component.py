"""The training-job values: what a job, a saved checkpoint, a job status and a artifact format may hold."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.core.errors import InternalError, RuntimeConfigError
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.component import (
    JobFailedWithMetricsError,
    TrainingArtifactLayout,
    TrainingBackendFacts,
    TrainingComponentFactory,
    build_training_component,
    training_backend_facts,
)
from reef.train.local_jobs import CHECKPOINTS_FILE, saved_checkpoints, submitted_job
from reef.train.slime_backend.preparation import PreparedJob
from tests.support.job_data import job_data_ref
from tests.support.runtime_stubs import StubFacts, StubTrainingComponent


@pytest.mark.integration
@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"job_id": ""}, ValueError, "job_id must be a non-empty string"),
        ({"backend": ""}, ValueError, "backend must be a non-empty string"),
        ({"start": ""}, ValueError, "start must be a non-empty string"),
        ({"start": None}, ValueError, "start must be a non-empty string"),
        ({"data": ()}, TypeError, "data must be a JobDataRef"),
        ({"parameters": [("lr", 1.0)]}, TypeError, "parameters must be a mapping"),
        ({"parameters": {"lr": float("nan")}}, ValueError, "Out of range float"),
    ],
)
def test_a_training_job_checks_its_values_at_construction(changes, error, message):
    job = TrainingJob("job", "tinker", "/base", job_data_ref(JobData("b")), scenario="s")
    with pytest.raises(error, match=message):
        replace(job, **changes)
    # Restart reconstructs the data reference from its own representation.
    data = {
        **job.data.to_dict(),
        "path": str(job.data.path),
        "task_paths": [str(path) for path in job.data.task_paths],
    }
    submitted = {"data": data, "scenario": job.scenario, "start": job.start, "parameters": {}}
    if "data" in changes:
        restored = submitted_job(job.job_id, job.backend, submitted)
        assert restored.data.to_dict() == job.data.to_dict()
    else:
        with pytest.raises(error, match=message):
            submitted_job(
                changes.get("job_id", job.job_id), changes.get("backend", job.backend), {**submitted, **changes}
            )


@pytest.mark.property
def test_job_status_requires_an_error_exactly_for_failures_and_strictly_increasing_steps(tmp_path):
    for steps in product(range(4), repeat=3):
        # A replacement worker sees the original save order after relocating both paths.
        entries = [
            {
                "step": step,
                "path": f"/old/{step}",
                "artifact_path": f"/old/{step}/weights",
                "metrics": {"loss": 1 / (step + 1)},
                "directory": "/old",
            }
            for step in steps
        ]
        (tmp_path / CHECKPOINTS_FILE).write_text(json.dumps({"checkpoints": entries}))
        restored = saved_checkpoints(tmp_path)
        expected = tuple(
            SavedCheckpoint(step, f"{tmp_path}/{step}", f"{tmp_path}/{step}/weights", {"loss": 1 / (step + 1)})
            for step in steps
        )
        assert restored == expected
        for state in ("running", "finished", "failed"):
            error = "boom" if state == "failed" else None
            if steps[0] < steps[1] < steps[2]:
                status = JobStatus("job", state, restored, error=error)
                assert status.checkpoints == expected
                with pytest.raises(ValueError, match="error must be set exactly when the job failed"):
                    replace(status, error=None if error else "boom")
            else:
                with pytest.raises(ValueError, match="increasing step order"):
                    JobStatus("job", state, restored, error=error)


@pytest.mark.property
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"state": "paused"}, "running, finished or failed"),
        ({"state": "running", "job_id": ""}, "job_id must be a non-empty string"),
        ({"state": "failed", "error": ""}, "error must be a non-empty string"),
        ({"state": "finished", "metrics": {"loss": float("nan")}}, "Out of range float"),
    ],
)
def test_invalid_job_status_values_are_refused(values, message):
    for checkpoints in ((), (SavedCheckpoint(0, "/a", "/a"),)):
        with pytest.raises(ValueError, match=message):
            JobStatus(**{"job_id": "job", "checkpoints": checkpoints, **values})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"step": -1}, "non-negative int"),
        ({"step": True}, "non-negative int"),
        ({"path": ""}, "path must be a non-empty string"),
        ({"artifact_path": ""}, "exactly one"),
        ({"artifact_path": None}, "exactly one"),
        ({"content": "already-published"}, "exactly one"),
        ({"metrics": {"loss": float("inf")}}, "Out of range float"),
    ],
)
def test_invalid_saved_checkpoints_are_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        replace(SavedCheckpoint(0, "/a", "/a"), **changes)
    # Local checkpoints store a path. Only the queue knows the published content name.
    entry = {"step": 0, "path": "/a", "artifact_path": "/a", "metrics": {}, **changes}
    (tmp_path / CHECKPOINTS_FILE).write_text(json.dumps({"checkpoints": [entry]}), encoding="utf-8")
    if "content" in changes:
        assert saved_checkpoints(tmp_path) == (SavedCheckpoint(0, "/a", "/a"),)
    elif changes.get("artifact_path", "") is None:
        with pytest.raises(TypeError, match="NoneType"):
            saved_checkpoints(tmp_path)
    else:
        with pytest.raises(ValueError, match=message):
            saved_checkpoints(tmp_path)


@pytest.mark.property
@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ({"action": "retry"}, ValueError, "must be 'train' or 'skip'"),
        ({"action": "skip", "payload": {"rows": []}}, ValueError, "only a train job"),
        ({"action": "train", "payload": None}, ValueError, "only a train job"),
        ({"metrics": None}, TypeError, "must be mappings"),
    ],
)
def test_a_prepared_training_step_is_a_train_step_with_a_payload_or_a_skip(values, error, message):
    for action, payload in product(("train", "skip"), (None, {"rows": []})):
        if (action == "train") == (payload is not None):
            assert PreparedJob(action, {}, {}, payload).action == action
        else:
            with pytest.raises(ValueError, match="only a train job"):
                PreparedJob(action, {}, {}, payload)
    train = PreparedJob("train", {}, {}, {"rows": []})
    with pytest.raises(error, match=message):
        replace(train, **values)


@pytest.mark.property
@pytest.mark.parametrize(
    ("values", "message"),
    [
        (("shards",), "layout must be 'full' or 'adapter'"),
        (("full", 8), "no adapter rank or target modules"),
        (("full", None, ("all",)), "no adapter rank or target modules"),
        (("adapter", None, ("all",)), "positive int adapter_rank"),
        (("adapter", 0, ("all",)), "positive int adapter_rank"),
        (("adapter", True, ("all",)), "positive int adapter_rank"),
        (("adapter", 8), "non-empty tuple of module names"),
        (("adapter", 8, ["q_proj"]), "non-empty tuple of module names"),
        (("adapter", 8, ("q_proj", "")), "non-empty tuple of module names"),
    ],
)
def test_an_artifact_format_sets_the_adapter_rank_and_modules_exactly_for_adapters(values, message):
    with pytest.raises(ValueError, match=message):
        ArtifactFormat(*values)
    # The wire representation explicitly uses a list, even though the constructor takes a tuple.
    if len(values) < 3 or not isinstance(values[2], list):
        encoded = dict(zip(("layout", "adapter_rank", "adapter_target_modules"), values, strict=False))
        with pytest.raises(ValueError, match=message):
            ArtifactFormat.from_dict(json.loads(json.dumps(encoded)))


@pytest.mark.property
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"layout": "full", "dtype": "bf16"}, "an object of layout"),
        ({"layout": "adapter", "adapter_rank": 8, "adapter_target_modules": "all"}, "a list of module names"),
        ({"adapter_rank": 8}, "an object of layout"),
        ({"layout": "lora"}, "layout must be 'full' or 'adapter'"),
    ],
)
def test_an_artifact_format_refuses_another_shape(value, message):
    with pytest.raises(ValueError, match=message):
        ArtifactFormat.from_dict(value)
    for rank, modules in product((1, 8), (("q_proj",), ("q_proj", "v_proj"))):
        layout = ArtifactFormat("adapter", rank, modules)
        assert ArtifactFormat.from_dict(layout.to_dict()) == layout


@pytest.mark.integration
@pytest.mark.parametrize("max_rank", [8, 16])
def test_an_imported_artifact_must_have_the_layout_of_the_components_artifacts(tmp_path, max_rank):
    full, adapter = tmp_path / "full", tmp_path / "adapter"
    full.mkdir()
    (adapter / ADAPTER_DIR).mkdir(parents=True)

    def component_for(value):
        restored = ArtifactFormat.from_dict(json.loads(json.dumps(value.to_dict())))
        assert restored == value
        return StubTrainingComponent(artifact_format=restored)

    assert ArtifactFormat.from_dict({"layout": "full"}) == ArtifactFormat("full")
    full_weights = component_for(ArtifactFormat("full"))
    with pytest.raises(ValueError, match=r"config\.json and weight files"):
        full_weights.facts.check_artifact(DirectoryFiles(full))
    (full / "config.json").write_text("{}")
    (full / "model-00001-of-00002.safetensors").write_bytes(b"w")
    full_weights.facts.check_artifact(DirectoryFiles(full))

    projection = component_for(ArtifactFormat("adapter", max_rank, ("q_proj", "v_proj")))
    with pytest.raises(ValueError, match="holds a PEFT adapter in adapter/"):
        projection.facts.check_artifact(DirectoryFiles(adapter))
    with pytest.raises(ValueError, match="holds a PEFT adapter in adapter/"):
        projection.facts.check_artifact(DirectoryFiles(full))
    (adapter / ADAPTER_DIR / "adapter_model.safetensors").write_bytes(b"a")
    (adapter / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="weight files at its root"):
        full_weights.facts.check_artifact(DirectoryFiles(adapter))
    with pytest.raises(ValueError, match="no readable JSON object"):
        projection.facts.check_artifact(DirectoryFiles(adapter))
    any_module = component_for(ArtifactFormat("adapter", max_rank, ("all",)))
    for rank, modules in product(
        (True, 0, 1, 4, 8, 16, 17), (["q_proj"], ["v_proj", "q_proj"], ["q_proj", "o_proj"], ".*proj")
    ):
        config = {"r": rank, "target_modules": modules}
        (adapter / ADAPTER_DIR / "adapter_config.json").write_text(json.dumps(config))
        files = DirectoryFiles(adapter)
        if rank is True or not 1 <= rank <= max_rank:
            for component in (projection, any_module):
                with pytest.raises(ValueError, match=f"at most {max_rank}"):
                    component.facts.check_artifact(files)
            continue
        any_module.facts.check_artifact(files)
        if modules in (["q_proj"], ["v_proj", "q_proj"]):
            projection.facts.check_artifact(files)
        else:
            with pytest.raises(ValueError, match="within"):
                projection.facts.check_artifact(files)
    with pytest.raises(ValueError, match="takes no imported snapshots"):
        StubTrainingComponent(artifact_format=None).facts.check_artifact(DirectoryFiles(full))
    # Recover at the exact rank limit, then remove one required file from each layout.
    (adapter / ADAPTER_DIR / "adapter_config.json").write_text(
        json.dumps({"r": max_rank, "target_modules": ["q_proj"]})
    )
    projection.facts.check_artifact(DirectoryFiles(adapter))
    (adapter / ADAPTER_DIR / "adapter_model.safetensors").unlink()
    with pytest.raises(ValueError, match="holds a PEFT adapter in adapter/"):
        projection.facts.check_artifact(DirectoryFiles(adapter))
    (full / "config.json").unlink()
    with pytest.raises(ValueError, match=r"config\.json and weight files"):
        full_weights.facts.check_artifact(DirectoryFiles(full))


@pytest.mark.integration
def test_manifest_repair_rechecks_the_remote_reference_on_every_import(tmp_path):
    checked = []

    class NamingFacts(StubFacts):
        def check_artifact(self, files):
            if "manifest.json" not in files.paths():
                raise ValueError("an artifact holds manifest.json")
            return {"path": files.read_bytes("manifest.json").decode()}

    class Service(StubTrainingComponent):
        def __init__(self):
            super().__init__()
            self.facts = NamingFacts(self)

        def check_remote_artifact(self, names):
            checked.append(names["path"])
            if names["path"] != "known":
                raise ValueError(f"the service holds no {names['path']}")

    component = Service()
    facts = component.facts
    files = DirectoryFiles(tmp_path)
    # The facts refuse at once what the files show; nothing is asked then.
    with pytest.raises(ValueError, match=r"holds manifest\.json"):
        TrainingArtifactLayout(facts).check(files)
    (tmp_path / "manifest.json").write_text("known")
    TrainingArtifactLayout(component).check(files)
    # A process with no way to the training service cannot finish the check, and says so with no refusal.
    with pytest.raises(InternalError, match="the control service checks an import"):
        TrainingArtifactLayout(facts).check(files)
    (tmp_path / "manifest.json").write_text("lost")
    with pytest.raises(ValueError, match="the service holds no lost"):
        TrainingArtifactLayout(component).check(files)
    (tmp_path / "manifest.json").write_text("known")
    TrainingArtifactLayout(component).check(files)
    assert checked == ["known", "lost", "known"]
    # A component whose facts name nothing is never asked.
    with pytest.raises(InternalError, match="checks no artifact on a service"):
        StubTrainingComponent().check_remote_artifact({})


@pytest.mark.property
@pytest.mark.parametrize("artifact_format", [ArtifactFormat("full"), ArtifactFormat("adapter", 8, ("q_proj",))])
@settings(max_examples=20, deadline=None)
@given(
    model=st.sampled_from(["stub", "other"]),
    overrides=st.dictionaries(
        st.sampled_from(["lora_rank", "lora_alpha", "service"]), st.text(min_size=1, max_size=12)
    ),
)
@example(model="stub", overrides={})
@example(model="other", overrides={})
@example(model="stub", overrides={"lora_rank": "8"})
def test_both_import_paths_require_the_same_default_start(artifact_format, model, overrides):
    component = StubTrainingComponent(artifact_format=artifact_format)
    inputs = {"model": model, **overrides}
    assert component.facts.default_start_inputs == {"model": "stub"}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for check in (component.facts.check_artifact, TrainingArtifactLayout(component).check):
            (root / BASE_FILE).write_text("{}")
            with pytest.raises(ValueError, match=r"the object \{format, inputs\}"):
                check(DirectoryFiles(root))
            (root / BASE_FILE).write_text(BaseRoot(inputs).to_text())
            if inputs == {"model": "stub"}:
                check(DirectoryFiles(root))
            else:
                with pytest.raises(ValueError, match="another default start than this deployment's") as error:
                    check(DirectoryFiles(root))
                for key, value in inputs.items():
                    configured = component.facts.default_start_inputs.get(key)
                    if configured != value:
                        assert f"{key}: {value!r}, not {configured!r}" in str(error.value)


#: The factory of the stand-in backend of ``tests.support.training_deployment``.
LOCAL_FACTORY = "tests.support.training_deployment:component_factory"


@pytest.mark.integration
def test_factory_facts_match_a_later_explicit_build(tmp_path, monkeypatch):
    """``TrainingComponentFactory.facts`` is required: the facts are the one source of a default start."""

    class NoFacts(TrainingComponentFactory):
        kind = "no-facts"

        def __call__(self, config, model_path, environ):
            raise AssertionError("not built")

    with pytest.raises(TypeError, match="abstract"):
        NoFacts()
    marker = tmp_path / "built"
    config = {"type": LOCAL_FACTORY, "marker": str(marker)}
    facts = training_backend_facts(config, model_path="m", environ={})
    assert isinstance(facts, TrainingBackendFacts) and facts.default_start().inputs == facts.default_start_inputs
    assert not marker.exists()
    runtime = build_training_component(config, model_path="m", environ={})
    try:
        assert json.loads(marker.read_text())["model_path"] == "m"
        assert runtime.facts.default_start_inputs == facts.default_start_inputs
        assert runtime.facts.artifact_format == facts.artifact_format
    finally:
        runtime.close()
    assert marker.with_suffix(".closed").exists()
    with pytest.raises(RuntimeConfigError, match="dotted reference as type"):
        training_backend_facts({}, model_path="m", environ={})
    from tests.support.training_deployment import component_factory

    monkeypatch.setattr(type(component_factory), "facts", lambda *args: {"name": "local"})
    with pytest.raises(TypeError, match="must state TrainingBackendFacts"):
        training_backend_facts({"type": LOCAL_FACTORY}, model_path="m", environ={})


class DataFacts(TrainingBackendFacts):
    """Facts that set every data member and answer no start: a test changes one member at a time."""

    name = "data"
    artifact_format = None
    shares_scenarios = False
    concurrent_jobs = False
    builtin_algorithms = frozenset({"sft"})
    start_files = None

    @property
    def default_start_inputs(self):
        return {}

    def default_start(self):
        raise NotImplementedError

    def parameters_schema(self, kind):
        return None

    def check_root_start(self, root):
        return None

    def check_import_start(self, artifact_dir):
        return None


@pytest.mark.property
@pytest.mark.parametrize(
    ("member", "value", "message"),
    [
        *(
            (field, value, f"Broken.{field} must be a bool")
            for field in ("shares_scenarios", "concurrent_jobs", "trains_scenario_models")
            for value in (0, 1, None, "yes")
        ),
        ("builtin_algorithms", frozenset({"pkg:Name"}), "Broken.builtin_algorithms must be None or a frozenset"),
        ("name", "", "Broken.name must be a non-empty string"),
        ("artifact_format", "full", "Broken.artifact_format must be an ArtifactFormat"),
        ("start_files", ["a"], "Broken.start_files must be None or a tuple"),
        ("algorithm_backend", "", "Broken.algorithm_backend must be None or a non-empty string"),
    ],
)
def test_every_backend_fact_is_checked_on_both_entry_paths(member, value, message):
    broken = type("Broken", (DataFacts,), {member: value})
    for validate in (lambda facts: facts.check_data(), TrainingArtifactLayout):
        validate(DataFacts())
        with pytest.raises(TypeError, match=message):
            validate(broken())


@pytest.mark.property
@pytest.mark.parametrize(
    "member", ["name", "artifact_format", "shares_scenarios", "concurrent_jobs", "builtin_algorithms", "start_files"]
)
def test_facts_must_declare_every_required_member(monkeypatch, member):
    with monkeypatch.context() as patch:
        patch.delattr(DataFacts, member)
        for validate in (lambda facts: facts.check_data(), TrainingArtifactLayout):
            with pytest.raises(TypeError, match=f"DataFacts sets no data member {member}"):
                validate(DataFacts())
    TrainingArtifactLayout(DataFacts())


@pytest.mark.property
@pytest.mark.parametrize(
    "metrics",
    [{1: 0.5, "loss": 0.5}, {"rollout_rewards": {1: [1.0], "add": [0.0]}}, {"loss": float("nan")}],
)
def test_a_failed_job_refuses_metrics_that_its_result_file_cannot_hold(metrics):
    with pytest.raises((TypeError, ValueError)):
        json.dumps(metrics, allow_nan=False, sort_keys=True)
    with pytest.raises((TypeError, ValueError)):
        JobFailedWithMetricsError("refused", metrics)
    normalized = {"loss": 0.5, "rollout_rewards": {"add": [1.0]}}
    failure = JobFailedWithMetricsError("refused", normalized)
    assert JobStatus("job", "failed", error=str(failure), metrics=failure.metrics).metrics == normalized
