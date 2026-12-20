"""The training-job values: what a job, a saved checkpoint, a job status and a artifact format may hold."""

from __future__ import annotations

import json

import pytest
from tests.support.job_data import job_data_ref
from tests.support.runtime_stubs import StubFacts, StubTrainingComponent

from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.core.errors import InternalError, RuntimeConfigError
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.core.work.jobs import job_id_for
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.component import (
    JobFailedWithMetricsError,
    TrainingArtifactLayout,
    TrainingBackendFacts,
    TrainingComponent,
    TrainingComponentFactory,
    training_backend_facts,
)
from reef.train.slime_backend.preparation import PreparedJob


@pytest.mark.unit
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
    values = {
        "job_id": "job",
        "backend": "tinker",
        "start": "/base",
        "data": job_data_ref(JobData("b")),
        "parameters": {},
    }
    TrainingJob(**values, scenario="s")
    with pytest.raises(error, match=message):
        TrainingJob(**{**values, **changes}, scenario="s")


@pytest.mark.unit
def test_a_job_id_names_the_backend_start_data_and_parameters():
    job_id = job_id_for("tinker", "/base", ["row"], {"lr": 1.0})
    assert job_id == job_id_for("tinker", "/base", ["row"], {"lr": 1.0})
    assert job_id != job_id_for("slime", "/base", ["row"], {"lr": 1.0})
    assert job_id != job_id_for("tinker", "/weights", ["row"], {"lr": 1.0})
    assert job_id != job_id_for("tinker", "/base", ["other"], {"lr": 1.0})
    assert job_id != job_id_for("tinker", "/base", ["row"], {"lr": 2.0})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"state": "paused"}, "running, finished or failed"),
        ({"state": "failed"}, "error must be set exactly when the job failed"),
        ({"state": "running", "error": "boom"}, "error must be set exactly when the job failed"),
        (
            {"state": "running", "checkpoints": (SavedCheckpoint(2, "/b", "/b"), SavedCheckpoint(1, "/a", "/a"))},
            "increasing step order",
        ),
        ({"state": "failed", "error": ""}, "error must be a non-empty string"),
        ({"state": "finished", "metrics": {"loss": float("nan")}}, "Out of range float"),
    ],
)
def test_a_job_status_is_consistent(values, message):
    with pytest.raises(ValueError, match=message):
        JobStatus("job", **values)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("step", "path", "artifact_path"), [(-1, "/a", "/a"), (True, "/a", "/a"), (0, "", "/a"), (0, "/a", "")]
)
def test_a_saved_checkpoint_has_a_step_a_path_and_an_artifact_path(step, path, artifact_path):
    with pytest.raises(ValueError):
        SavedCheckpoint(step, path, artifact_path)


@pytest.mark.unit
def test_a_job_status_names_its_job_and_checkpoint_metrics_encode_as_json():
    with pytest.raises(ValueError, match="job_id must be a non-empty string"):
        JobStatus("", "running")
    with pytest.raises(ValueError, match="Out of range float"):
        SavedCheckpoint(0, "/a", "/a", {"loss": float("inf")})


@pytest.mark.unit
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
    defaults = {"action": "train", "next_algorithm_state": {}, "metrics": {}, "payload": {"rows": []}}
    PreparedJob(**defaults)
    PreparedJob("skip", {}, {})
    with pytest.raises(error, match=message):
        PreparedJob(**{**defaults, **values})


@pytest.mark.unit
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


@pytest.mark.unit
@pytest.mark.parametrize("value", [ArtifactFormat("full"), ArtifactFormat("adapter", 16, ("q_proj", "v_proj"))])
def test_an_artifact_format_reads_back_what_it_writes(value):
    assert ArtifactFormat.from_dict(value.to_dict()) == value
    assert ArtifactFormat.from_dict({"layout": "full"}) == ArtifactFormat("full")


@pytest.mark.unit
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


@pytest.mark.unit
def test_an_imported_artifact_must_have_the_layout_of_the_components_artifacts(tmp_path):
    full, adapter = tmp_path / "full", tmp_path / "adapter"
    full.mkdir()
    (adapter / ADAPTER_DIR).mkdir(parents=True)
    full_weights = StubTrainingComponent(artifact_format=ArtifactFormat("full"))
    with pytest.raises(ValueError, match=r"config\.json and weight files"):
        full_weights.facts.check_artifact(DirectoryFiles(full))
    (full / "config.json").write_text("{}")
    (full / "model-00001-of-00002.safetensors").write_bytes(b"w")
    full_weights.facts.check_artifact(DirectoryFiles(full))

    rank_8 = StubTrainingComponent(artifact_format=ArtifactFormat("adapter", 8, ("q_proj", "v_proj")))
    with pytest.raises(ValueError, match="holds a PEFT adapter in adapter/"):
        rank_8.facts.check_artifact(DirectoryFiles(adapter))
    (adapter / ADAPTER_DIR / "adapter_model.safetensors").write_bytes(b"a")
    for config, message in (
        ({"r": 16, "target_modules": ["q_proj"]}, "at most 8"),
        ({"r": 4, "target_modules": ["q_proj", "o_proj"]}, "within"),
        ({"r": 4, "target_modules": ".*proj"}, "within"),
    ):
        (adapter / ADAPTER_DIR / "adapter_config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match=message):
            rank_8.facts.check_artifact(DirectoryFiles(adapter))
    (adapter / ADAPTER_DIR / "adapter_config.json").write_text(json.dumps({"r": 4, "target_modules": ["q_proj"]}))
    rank_8.facts.check_artifact(DirectoryFiles(adapter))
    # ``("all",)`` takes any target modules.
    StubTrainingComponent(artifact_format=ArtifactFormat("adapter", 8, ("all",))).facts.check_artifact(
        DirectoryFiles(adapter)
    )
    with pytest.raises(ValueError, match="takes no imported snapshots"):
        StubTrainingComponent(artifact_format=None).facts.check_artifact(DirectoryFiles(full))


@pytest.mark.unit
def test_the_layout_asks_the_component_for_what_the_facts_leave_to_the_service(tmp_path):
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
    # A component whose facts name nothing is never asked.
    with pytest.raises(InternalError, match="checks no artifact on a service"):
        StubTrainingComponent().check_remote_artifact({})


@pytest.mark.unit
@pytest.mark.parametrize("artifact_format", [ArtifactFormat("full"), ArtifactFormat("adapter", 8, ("q_proj",))])
def test_a_base_root_is_admitted_exactly_for_the_default_start_that_it_names(tmp_path, artifact_format):
    component = StubTrainingComponent(artifact_format=artifact_format)
    assert component.facts.default_start_inputs == {"model": "stub"}
    (tmp_path / BASE_FILE).write_text(BaseRoot({"model": "stub"}).to_text())
    component.facts.check_artifact(DirectoryFiles(tmp_path))
    (tmp_path / BASE_FILE).write_text(BaseRoot({"model": "stub", "lora_rank": "8"}).to_text())
    with pytest.raises(ValueError, match=r"another default start than this deployment's \(lora_rank: '8', not None"):
        component.facts.check_artifact(DirectoryFiles(tmp_path))
    (tmp_path / BASE_FILE).write_text(BaseRoot({"model": "other"}).to_text())
    with pytest.raises(ValueError, match="model: 'other', not 'stub'"):
        component.facts.check_artifact(DirectoryFiles(tmp_path))
    (tmp_path / BASE_FILE).write_text("{}")
    with pytest.raises(ValueError, match=r"the object \{format, inputs\}"):
        component.facts.check_artifact(DirectoryFiles(tmp_path))


#: The factory of the stand-in backend of ``tests.support.training_deployment``.
LOCAL_FACTORY = "tests.support.training_deployment:component_factory"


@pytest.mark.unit
def test_every_factory_states_its_facts_and_stating_them_builds_no_component(tmp_path, monkeypatch):
    """``TrainingComponentFactory.facts`` is required: the facts are the one source of a default start."""

    class NoFacts(TrainingComponentFactory):
        kind = "no-facts"

        def __call__(self, config, model_path, environ):
            raise AssertionError("not built")

    with pytest.raises(TypeError, match="abstract"):
        NoFacts()
    assert not hasattr(TrainingComponent, "default_start")
    assert not hasattr(TrainingComponent, "default_start_inputs")
    marker = tmp_path / "built"
    facts = training_backend_facts({"type": LOCAL_FACTORY, "marker": str(marker)}, model_path="m", environ={})
    assert isinstance(facts, TrainingBackendFacts) and facts.default_start().inputs == facts.default_start_inputs
    assert not marker.exists()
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("member", "value", "message"),
    [
        ("shares_scenarios", "yes", "Broken.shares_scenarios must be a bool"),
        ("builtin_algorithms", frozenset({"pkg:Name"}), "Broken.builtin_algorithms must be None or a frozenset"),
        ("name", "", "Broken.name must be a non-empty string"),
        ("artifact_format", "full", "Broken.artifact_format must be an ArtifactFormat"),
        ("start_files", ["a"], "Broken.start_files must be None or a tuple"),
        ("algorithm_backend", "", "Broken.algorithm_backend must be None or a non-empty string"),
    ],
)
def test_facts_whose_data_member_is_outside_its_domain_are_refused_where_they_enter(member, value, message):
    DataFacts().check_data()
    broken = type("Broken", (DataFacts,), {member: value})
    with pytest.raises(TypeError, match=message):
        TrainingArtifactLayout(broken())


@pytest.mark.unit
def test_facts_that_miss_a_data_member_are_refused_where_they_enter():
    class Broken(TrainingBackendFacts):
        # Every member but builtin_algorithms, which has no default.
        name = "broken"
        artifact_format = None
        shares_scenarios = False
        concurrent_jobs = False
        start_files = None
        default_start_inputs = DataFacts.default_start_inputs
        default_start = DataFacts.default_start
        parameters_schema = DataFacts.parameters_schema
        check_root_start = DataFacts.check_root_start
        check_import_start = DataFacts.check_import_start

    with pytest.raises(TypeError, match="Broken sets no data member builtin_algorithms"):
        TrainingArtifactLayout(Broken())


@pytest.mark.unit
@pytest.mark.parametrize(
    "metrics",
    [{1: 0.5, "loss": 0.5}, {"rollout_rewards": {1: [1.0], "add": [0.0]}}, {"loss": float("nan")}],
)
def test_a_failed_job_refuses_metrics_that_its_result_file_cannot_hold(metrics):
    with pytest.raises((TypeError, ValueError)):
        JobFailedWithMetricsError("refused", metrics)
