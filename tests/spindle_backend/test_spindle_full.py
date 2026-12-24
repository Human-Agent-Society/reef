"""CPU contract tests for Spindle's full-parameter training component, its serving, and its deployment (RFC #996)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.hugging_face_hub import COMMIT, MemoryHub
from tests.support.job_data import job_data_ref
from tests.support.spindle import BASE, MODEL, RELEASES, SPINDLE, Exporter, SpindleClient, settings
from tests.support.tinker_client import SameSampler

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.artifact.sources import REFERENCE_FILE, HuggingFaceRevision, read_reference
from reef.config.training import training_deployment_for
from reef.core.errors import DeployConfigError
from reef.core.evaluation.policy import PolicyModel
from reef.core.weight_layout import ArtifactFormat
from reef.core.work.jobs import job_id_for
from reef.deploy.orchestrator import resolve_deployment_config
from reef.inference.tinker import TinkerInferenceRuntime
from reef.integration.tinker.checkpoint import MANIFEST
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.train.component import TrainingArtifactLayout
from reef.train.objectives import TrainingSignal
from reef.train.spindle_backend.component import SpindleFullTrainingComponent
from reef.train.spindle_backend.export import (
    BASE_CACHE_DIR,
    BASE_CACHE_READY,
    ModalCheckpointExporter,
    checkpoint_directory,
    checkpoint_upload,
)
from reef.train.spindle_backend.launch import SpindleFullDeployment
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend import client as client_module
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.client import TinkerSDKClient
from reef.train.tinker_backend.launch import service_settings
from reef.train.tinker_backend.objectives.base import TokenRow
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss

FILES = {"config.json": b"{}", "model.safetensors": b"base-weights"}


class Objective(ImportanceSamplingLoss):
    name = "spindle-full-test-objective"

    def prepare_job(self, batch, state):
        return TrainingSignal("train", {}, advantages=tuple(1.0 for _ in batch.samples))


@pytest.fixture
def objective():
    return Objective()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    value = MemoryHub(tmp_path / "hub-cache", MODEL, dict(FILES))
    monkeypatch.setattr("reef.artifact.sources.HfApi", lambda: value)
    return value


@pytest.fixture
def client():
    return SpindleClient()


@pytest.fixture
def exporter():
    return Exporter()


@pytest.fixture
def component(tmp_path, client, exporter):
    value = SpindleFullTrainingComponent(MODEL, settings(tmp_path), client, exporter)
    value.start_jobs()
    value.start_jobs()
    yield value
    value.close()


def train(component, start=None):
    """Run one job of one trajectory from ``start`` (the base when ``None``) to its end; return its status."""
    data = JobData(
        "batch",
        (
            TrajectorySample(
                {
                    "schema_version": "ATIF-v1.6",
                    "agent": {"name": "test"},
                    "steps": [{"step_id": 1}],
                    "extra": {
                        "reef": {
                            "training": {
                                "tokens": [10, 11, 20, 21],
                                "loss_mask": [1, 0],
                                "rollout_log_probs": [-0.2, -0.4],
                                "artifact_id": "v",
                            }
                        }
                    },
                },
                group_id="g",
            ),
        ),
    )
    parameters = {"objective": f"{__name__}:Objective"}
    start = component.base_start if start is None else start
    job_id = job_id_for(component.facts.name, start, data.to_dict()["samples"], parameters)
    component.submit(TrainingJob(job_id, component.facts.name, start, job_data_ref(data), parameters, scenario="s"))
    deadline = time.monotonic() + 10
    while (status := component.status(job_id)).state == "running":
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    assert status.state == "finished", status
    return status


@pytest.mark.unit
def test_the_base_is_a_reference_to_the_base_revision_and_a_job_from_it_starts_fresh(
    component, client, exporter, objective
):
    assert component.facts.artifact_format == ArtifactFormat("full")
    base = component.facts.default_start()
    assert dict(base.files) == {REFERENCE_FILE: json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()) + "\n"}
    assert base.inputs == {"model": BASE, "service": SPINDLE}
    # The base start holds the same reference, and a job from it starts the base's own weights.
    assert read_reference(Path(component.base_start)) == HuggingFaceRevision(MODEL, COMMIT)
    assert component.start_at(Path(component.base_start)) == FreshStart(MODEL)

    status = train(component)
    assert client.starts == [FreshStart(MODEL)]
    artifact_dir = Path(status.checkpoints[0].artifact_path)
    saved = TinkerCheckpoint.read(artifact_dir)
    assert saved.lora_rank is None and saved.service == SPINDLE
    # The snapshot refers to the checkpoint's weights, which the exporter put in the snapshot repo.
    assert exporter.exported == [(saved.state_path, HuggingFaceRevision(MODEL, COMMIT))]
    assert read_reference(artifact_dir) == HuggingFaceRevision(RELEASES, f"{1:040x}")

    # A job from a saved snapshot restores its checkpoint, whatever its reference names.
    train(component, start=str(artifact_dir))
    assert client.starts[-1] == saved


@pytest.mark.unit
def test_a_new_base_commit_replaces_the_base_reference_in_the_state_dir(tmp_path, client, exporter):
    # The deployment restarts with a later commit of the same repo in its config.
    first = SpindleFullTrainingComponent(MODEL, settings(tmp_path), client, exporter)
    try:
        assert read_reference(Path(first.base_start)) == HuggingFaceRevision(MODEL, COMMIT)
    finally:
        first.close()
    later = "f" * 40
    component = SpindleFullTrainingComponent(MODEL, settings(tmp_path, base=f"hf://{MODEL}@{later}"), client, exporter)
    try:
        assert read_reference(Path(component.base_start)) == HuggingFaceRevision(MODEL, later)
        assert component.start_at(Path(component.base_start)) == FreshStart(MODEL)
    finally:
        component.close()


@pytest.mark.unit
def test_an_import_is_a_full_parameter_manifest_or_the_bases_files(component, client, hub, tmp_path):
    full = TinkerCheckpoint(MODEL, None, "tinker://f/state", "tinker://f/sampler", service=SPINDLE)
    full.write(tmp_path / "full")
    with pytest.raises(ValueError, match=f"holds {REFERENCE_FILE} beside its manifest"):
        TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
    # A snapshot's reference must resolve to full weights.
    (tmp_path / "full" / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()))
    TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
    assert client.checked[-1] == full
    del hub.files["config.json"]
    with pytest.raises(ValueError, match="holds no full weights"):
        TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
    hub.files["config.json"] = b"{}"
    TinkerCheckpoint(MODEL, 32, "tinker://l/state", "tinker://l/sampler", service=SPINDLE).write(tmp_path / "lora")
    with pytest.raises(ValueError, match="rank 32 LoRA, not all the parameters"):
        TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "lora"))

    copy = tmp_path / "copy"
    copy.mkdir()
    for path, data in FILES.items():
        (copy / path).write_bytes(data)
    TrainingArtifactLayout(component).check(DirectoryFiles(copy))
    (copy / "model.safetensors").write_bytes(b"other-weights")
    with pytest.raises(ValueError, match=f"trains only its base {BASE}"):
        TrainingArtifactLayout(component).check(DirectoryFiles(copy))
    # The base of this component is its reference to the base revision, so it takes no base root.
    (tmp_path / "base-root").mkdir()
    (tmp_path / "base-root" / BASE_FILE).write_text(BaseRoot(component.facts.default_start_inputs).to_text())
    with pytest.raises(ValueError, match=f"trains only its base {BASE}"):
        TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "base-root"))


@pytest.mark.unit
def test_train_from_takes_a_manifest_or_the_base(component, tmp_path):
    TinkerCheckpoint(MODEL, None, "tinker://f/state", "tinker://f/sampler", service=SPINDLE).write(tmp_path / "full")
    assert Path(component.import_start(tmp_path / "full")).parent == component.state_dir / "imported"
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()))
    assert component.import_start(reference) == component.base_start
    (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, "f" * 40).to_dict()))
    with pytest.raises(ValueError, match="starts only from its base"):
        component.import_start(reference)


@pytest.mark.unit
def test_the_component_trains_the_repo_of_its_base_on_a_spindle_deployment(tmp_path, client):
    with pytest.raises(ValueError, match="not the repo of the base"):
        SpindleFullTrainingComponent("other/model", settings(tmp_path), client, Exporter())
    with pytest.raises(ValueError, match="requires base_url"):
        SpindleFullSettings(state_dir=str(tmp_path), base=BASE, release_repo=RELEASES)
    with pytest.raises(ValueError, match="40-digit commit SHA"):
        settings(tmp_path, base=f"hf://{MODEL}@main")


@pytest.mark.unit
def test_spindles_sampler_serves_the_base_as_the_base_model_and_a_snapshot_by_its_sampler(client, tmp_path):
    runtime = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL, service=SPINDLE, weight_kind="model")
    lora_runtime = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL, service=SPINDLE)
    try:
        assert runtime.served_weight_kind == "model"
        reference = tmp_path / "reference"
        reference.mkdir()
        (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()))
        assert runtime.artifact_model(Artifact.local(reference)) == PolicyModel(MODEL)
        full = TinkerCheckpoint(MODEL, None, "tinker://f/state", "tinker://f/sampler", service=SPINDLE)
        full.write(tmp_path / "full")
        assert runtime.artifact_model(Artifact.local(tmp_path / "full")) == PolicyModel("tinker://f/sampler")
        # A LoRA's runtime serves manifests only, and a full-parameter runtime only its base model's weights.
        with pytest.raises(ValueError, match=r"missing tinker-checkpoint\.json"):
            lora_runtime.artifact_model(Artifact.local(reference))
        (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision("other/model", COMMIT).to_dict()))
        with pytest.raises(ValueError, match="not to the base model"):
            runtime.artifact_model(Artifact.local(reference))
    finally:
        runtime.shutdown()
        lora_runtime.shutdown()


@pytest.mark.unit
def test_the_sdk_client_creates_a_full_parameter_model_and_restores_only_full_parameter_checkpoints(
    tmp_path, monkeypatch
):
    created = []
    trainer = SimpleNamespace(
        holder=None,
        model_id="model-7",
        forward_backward=lambda data, loss_fn, loss_fn_config=None: SimpleNamespace(
            result=lambda timeout: SimpleNamespace(metrics={})
        ),
        optim_step=lambda params: SimpleNamespace(result=lambda timeout: None),
        save_state=lambda name, ttl_seconds: SimpleNamespace(
            result=lambda timeout: SimpleNamespace(path="tinker://s/state")
        ),
        save_weights_for_sampler=lambda name, ttl_seconds: SimpleNamespace(
            result=lambda timeout: SimpleNamespace(path="tinker://s/sampler")
        ),
    )
    monkeypatch.setattr(
        client_module,
        "create_full_training_client",
        lambda sdk, service, model, *, timeout_seconds: created.append(model) or trainer,
    )
    unloaded = []
    monkeypatch.setattr(
        client_module, "unload_model", lambda sdk, holder, model_id, *, timeout_seconds: unloaded.append(model_id)
    )
    infos = []
    service = SimpleNamespace(
        create_rest_client=lambda: SimpleNamespace(
            get_weights_info_by_tinker_path=lambda path: SimpleNamespace(result=lambda timeout: infos[-1])
        ),
        create_training_client_from_state_with_optimizer=lambda path: trainer,
        close=lambda status: SimpleNamespace(result=lambda timeout: None),
    )
    sdk = SimpleNamespace(
        Datum=lambda **fields: fields,
        ModelInput=SimpleNamespace(from_ints=list),
        AdamParams=lambda **fields: fields,
        ServiceClient=lambda **fields: service,
        NotFoundError=LookupError,
        BadRequestError=ValueError,
    )
    monkeypatch.setattr(client_module, "tinker_sdk", lambda: sdk)
    config = settings(tmp_path)
    full = TinkerSDKClient(MODEL, config, "key", lora_rank=None)
    with pytest.raises(ValueError, match="saves no base checkpoint"):
        full.initialize()

    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    checkpoint, _ = full.train(FreshStart(MODEL), [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    # The model holds its engine alone, so the job unloads it when it ends.
    assert created == [MODEL] and unloaded == ["model-7"]
    assert checkpoint == TinkerCheckpoint(MODEL, None, "tinker://s/state", "tinker://s/sampler", service=SPINDLE)
    infos.append(SimpleNamespace(base_model=MODEL, is_lora=False, lora_rank=None))
    full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    infos.append(SimpleNamespace(base_model=MODEL, is_lora=True, lora_rank=32))
    with pytest.raises(ValueError, match="is no full-parameter checkpoint"):
        full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)


class FailedLoad:
    """What the SDK returns for a model whose load failed: each use of it raises the load's error."""

    def __getattr__(self, name):
        raise RuntimeError("no engine")


@pytest.mark.unit
def test_a_checkpoint_that_does_not_load_still_ends_the_session(tmp_path, monkeypatch) -> None:
    ended = []
    info = SimpleNamespace(base_model=MODEL, is_lora=False, lora_rank=None)
    service = SimpleNamespace(
        create_rest_client=lambda: SimpleNamespace(
            get_weights_info_by_tinker_path=lambda path: SimpleNamespace(result=lambda timeout: info)
        ),
        create_training_client_from_state_with_optimizer=lambda path: FailedLoad(),
        close=lambda status: SimpleNamespace(result=lambda timeout: ended.append(status)),
    )
    sdk = SimpleNamespace(
        Datum=lambda **fields: fields,
        ModelInput=SimpleNamespace(from_ints=list),
        AdamParams=lambda **fields: fields,
        ServiceClient=lambda **fields: service,
        NotFoundError=LookupError,
    )
    monkeypatch.setattr(client_module, "tinker_sdk", lambda: sdk)
    checkpoint = TinkerCheckpoint(MODEL, None, "tinker://s/state", "tinker://s/sampler", service=SPINDLE)
    full = TinkerSDKClient(MODEL, settings(tmp_path), "key", lora_rank=None)
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    with pytest.raises(RuntimeError, match="no engine"):
        full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    assert ended == ["errored"]


class SessionHolder:
    """The parts of the Tinker SDK's session holder that a new training client uses. It answers ``get_info`` with
    ``info``, or raises ``info`` when it is an exception, on a loop that ends with each call."""

    def __init__(self, info) -> None:
        self.info = info

    def get_session_id(self) -> str:
        return "session-1"

    def get_training_client_id(self) -> int:
        return 3

    def run_coroutine_threadsafe(self, coroutine) -> Future:
        # As in the SDK, the future, not the call, gives the error of the coroutine.
        answered = Future()
        try:
            answered.set_result(asyncio.run(coroutine))
        except Exception as exc:
            answered.set_exception(exc)
        return answered

    async def execute_with_retries(self, call):
        return await call()

    @contextlib.contextmanager
    def aclient(self, pool):
        async def get_info(request):
            assert request.model_id == "model-7"
            if isinstance(self.info, Exception):
                raise self.info
            return self.info

        yield SimpleNamespace(models=SimpleNamespace(get_info=get_info))


@pytest.mark.unit
def test_the_pinned_sdk_accepts_the_full_parameter_client_that_reef_builds(monkeypatch) -> None:
    tinker = pytest.importorskip("tinker")
    model_data = tinker.types.ModelData(model_name=MODEL)
    info = tinker.types.GetInfoResponse(model_id="model-7", model_data=model_data)
    sent = []

    def create_model(sdk, holder, path, body, response_type):
        sent.append((path, body["base_model"], body["parameterization"]))
        return sdk.types.CreateModelResponse(model_id="model-7")

    monkeypatch.setattr(client_module, "post_request", create_model)
    service = SimpleNamespace(holder=SessionHolder(info))
    trainer = client_module.create_full_training_client(tinker, service, MODEL, timeout_seconds=5)
    assert sent == [("/api/v1/create_model", MODEL, {"type": "full"})]
    assert isinstance(trainer, tinker.TrainingClient) and trainer.model_id == "model-7"


@pytest.mark.unit
@pytest.mark.parametrize("unload_error", [None, "timeout", "fatal status", "expired result", "failed request"])
def test_a_new_model_without_a_description_is_unloaded(monkeypatch, unload_error) -> None:
    tinker = pytest.importorskip("tinker")
    # Each error that the pinned SDK gives for the result of a request.
    unload_error = {
        None: None,
        "timeout": TimeoutError(),
        "fatal status": ValueError("Error retrieving result: no such model with status 404"),
        "expired result": tinker.lib.retryable_exception.RetryableException("Promise expired/broken"),
        "failed request": tinker.RequestFailedError(
            "no such model", request_id="r-1", category=tinker.types.RequestErrorCategory.User
        ),
    }[unload_error]
    sent = []

    def answer(sdk, holder, path, body, response_type, *, timeout_seconds=None):
        sent.append((path, body.get("model_id")))
        if path == "/api/v1/create_model":
            return sdk.types.CreateModelResponse(model_id="model-7")
        assert timeout_seconds == 5
        if unload_error is not None:
            raise unload_error
        return sdk.types.UnloadModelResponse(model_id="model-7")

    monkeypatch.setattr(client_module, "post_request", answer)
    service = SimpleNamespace(holder=SessionHolder(LookupError("no description")))
    # The job reports why it has no client, also when the unload fails.
    with pytest.raises(LookupError, match="no description"):
        client_module.create_full_training_client(tinker, service, MODEL, timeout_seconds=5)
    assert sent == [("/api/v1/create_model", None), ("/api/v1/unload_model", "model-7")]


@pytest.mark.unit
def test_the_deployment_trains_on_spindle_and_serves_through_its_sampler() -> None:
    assert isinstance(training_deployment_for("spindle_full"), SpindleFullDeployment)
    options = {
        "state-dir": "/tmp/state",
        "base-url": SPINDLE,
        "base": BASE,
        "release-repo": RELEASES,
        "learning-rate": "1e-6",
    }
    settings = service_settings(options, SpindleFullSettings)
    assert (settings.base_revision, settings.learning_rate) == (HuggingFaceRevision(MODEL, COMMIT), 1e-6)
    serving = SpindleFullDeployment().trainer_serving_config({"training_backend_options": options})
    assert (serving["type"], serving["base_url"], serving["parameterization"]) == ("tinker", SPINDLE, "full")
    assert MANIFEST == "tinker-checkpoint.json"


@pytest.mark.unit
def test_the_export_commits_exactly_the_checkpoints_weights_and_the_bases_tokenizer(tmp_path, monkeypatch):
    assert checkpoint_directory("tinker://model-7/weights/step-2") == "step-2/model-7"
    with pytest.raises(ValueError, match="no Spindle checkpoint path"):
        checkpoint_directory("tinker://model-7/sampler_weights/step-2")
    checkpoint = tmp_path / "volume" / "step-2" / "model-7"
    checkpoint.mkdir(parents=True)
    for name, data in {
        "model.safetensors": b"trained",
        "config.json": b"{}",
        "checkpoint_rank0.pt": b"state",
        "metadata.json": b"{}",
    }.items():
        (checkpoint / name).write_bytes(data)
    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer.json").write_text("{}")
    (base / "config.json").write_text('{"base": true}')
    (base / "generation_config.json").write_text('{"eos_token_id": [1, 8]}')
    uploads = []

    class Hub:
        def create_repo(self, repo, *, private, exist_ok):
            assert private and exist_ok

        def upload_folder(self, *, repo_id, folder_path, commit_message, delete_patterns):
            uploads.append((repo_id, sorted(path.name for path in Path(folder_path).iterdir()), delete_patterns))
            assert (
                Path(folder_path) / "config.json"
            ).read_text() == "{}", "the checkpoint's config replaces the base's"
            assert (Path(folder_path) / "generation_config.json").read_text() == '{"eos_token_id": [1, 8]}'
            return SimpleNamespace(oid="c" * 40)

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    patterns = []

    def snapshot_download(repo, revision, allow_patterns):
        patterns.extend(allow_patterns)
        return str(base)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    upload = checkpoint_upload()
    commit = upload(
        str(tmp_path / "volume"), "step-2/model-7", RELEASES, MODEL, COMMIT, "tinker://model-7/weights/step-2"
    )
    assert commit == "c" * 40
    # The training state stays behind, the base's generation config comes along since Spindle saves none, and the
    # commit replaces every file of the previous one.
    assert "generation_config.json" in patterns
    assert uploads == [
        (RELEASES, ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"], ["*"])
    ]
    with pytest.raises(FileNotFoundError, match="holds no Hugging Face weights"):
        upload(str(tmp_path / "volume"), "step-3/model-7", RELEASES, MODEL, COMMIT, "tinker://model-7/weights/step-3")


@pytest.mark.unit
def test_a_spindle_deployment_takes_its_model_from_its_base(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "spindle-key")
    options = {"state-dir": str(tmp_path / "state"), "base-url": SPINDLE, "base": BASE, "release-repo": RELEASES}
    raw = {"training": {"backend": "spindle_full", "options": options}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    assert config["reef"]["model_path"] == MODEL
    # The base is the deployment's one model: the deployment file names none.
    with pytest.raises(DeployConfigError, match=r"inference\.model-path was removed"):
        resolve_deployment_config({**raw, "inference": {"model-path": MODEL}}, None, tmp_path / "other.yaml")


@pytest.mark.unit
def test_a_tinker_deployment_names_no_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "tinker-key")
    raw = {"training": {"backend": "tinker", "options": {"state-dir": str(tmp_path / "state")}}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    assert not config["reef"].get("model_path")


@pytest.mark.unit
def test_checkpoint_upload_caches_base_files_on_volume_and_cleans_staging(tmp_path, monkeypatch) -> None:
    volume = tmp_path / "volume"
    checkpoint = volume / "step-2" / "model-7"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"trained")
    (checkpoint / "config.json").write_bytes(b"{}")
    base = tmp_path / "base"
    base.mkdir()
    (base / "tokenizer.json").write_text("{}")
    (base / "generation_config.json").write_text("{}")
    downloads: list[tuple[str, str]] = []
    uploaded_files: list[list[str]] = []

    def snapshot_download(repo, revision, allow_patterns):
        downloads.append((repo, revision))
        return str(base)

    class Hub:
        def create_repo(self, repo, *, private, exist_ok):
            assert private and exist_ok

        def upload_folder(self, *, repo_id, folder_path, commit_message, delete_patterns):
            uploaded_files.append(sorted(path.name for path in Path(folder_path).iterdir()))
            return SimpleNamespace(oid="a" * 40)

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    upload = checkpoint_upload()
    upload(str(volume), "step-2/model-7", RELEASES, MODEL, COMMIT, "tinker://model-7/weights/step-2")
    upload(str(volume), "step-2/model-7", RELEASES, MODEL, COMMIT, "tinker://model-7/weights/step-2")

    assert downloads == [(MODEL, COMMIT)]
    assert uploaded_files == [
        ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"],
        ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"],
    ]
    assert BASE_CACHE_READY not in uploaded_files[0]
    assert any((volume / BASE_CACHE_DIR).rglob(BASE_CACHE_READY))


@pytest.mark.unit
def test_checkpoint_upload_reloads_its_volume_before_it_reads_a_checkpoint(tmp_path, monkeypatch) -> None:
    import sys

    volume = tmp_path / "volume"
    reloads: list[tuple[str, str | None]] = []

    class Volume:
        def __init__(self, name: str, environment: str | None) -> None:
            self.name, self.environment = name, environment

        def reload(self) -> None:
            # A checkpoint that another container committed appears at the reload.
            reloads.append((self.name, self.environment))
            checkpoint = volume / "step-2" / "model-7"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model.safetensors").write_bytes(b"trained")

    fake_modal = SimpleNamespace(
        Volume=SimpleNamespace(from_name=lambda name, *, environment_name: Volume(name, environment_name))
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo, revision, allow_patterns: str(base))

    class Hub:
        def create_repo(self, repo, *, private, exist_ok):
            pass

        def upload_folder(self, *, repo_id, folder_path, commit_message, delete_patterns):
            return SimpleNamespace(oid="b" * 40)

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    upload = checkpoint_upload("checkpoints", "research")
    assert upload(str(volume), "step-2/model-7", RELEASES, MODEL, COMMIT, "tinker://m/weights/step-2") == "b" * 40
    assert reloads == [("checkpoints", "research")]


@pytest.mark.unit
def test_modal_exporter_reuses_session_and_resets_on_modal_error(tmp_path, monkeypatch) -> None:
    import sys

    class FakeModalError(Exception):
        pass

    state = {"runs": 0, "exits": 0, "calls": 0, "fail": None}

    class FakeRemote:
        def remote(self, *args):
            state["calls"] += 1
            if state["fail"] is not None:
                exc = state["fail"]
                state["fail"] = None
                raise exc
            return f"{state['calls']:040x}"

    class FakeRun:
        def __enter__(self):
            state["runs"] += 1
            return self

        def __exit__(self, *_exc):
            state["exits"] += 1
            return False

    class FakeApp:
        def __init__(self, _name):
            pass

        def function(self, **_kwargs):
            return lambda _fn: FakeRemote()

        def run(self, *, environment_name):
            return FakeRun()

    fake_modal = SimpleNamespace(
        App=FakeApp,
        Image=SimpleNamespace(debian_slim=lambda **_kwargs: SimpleNamespace(pip_install=lambda *_a: object())),
        Volume=SimpleNamespace(from_name=lambda *_a, **_kw: object()),
        Secret=SimpleNamespace(from_name=lambda *_a, **_kw: object()),
        exception=SimpleNamespace(Error=FakeModalError),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    exporter = ModalCheckpointExporter(settings(tmp_path))
    base = HuggingFaceRevision(MODEL, COMMIT)

    first = exporter.export("tinker://m/weights/s1", base)
    second = exporter.export("tinker://m/weights/s2", base)
    assert (first.commit, second.commit) == (f"{1:040x}", f"{2:040x}")
    assert (state["runs"], state["exits"]) == (1, 0)

    state["fail"] = FileNotFoundError("no weights")
    with pytest.raises(ValueError, match="no weights"):
        exporter.export("tinker://m/weights/s3", base)
    assert (state["runs"], state["exits"]) == (1, 0)

    state["fail"] = FakeModalError("rpc dropped")
    with pytest.raises(RuntimeError, match="rpc dropped"):
        exporter.export("tinker://m/weights/s4", base)
    assert (state["runs"], state["exits"]) == (1, 1)

    exporter.export("tinker://m/weights/s5", base)
    assert (state["runs"], state["exits"]) == (2, 1)
    exporter.close()
    assert (state["runs"], state["exits"]) == (2, 2)


@pytest.mark.unit
def test_spindle_component_close_resources_closes_exporter(tmp_path, client) -> None:
    closed = []

    class ClosingExporter(Exporter):
        def close(self) -> None:
            closed.append(True)

    component = SpindleFullTrainingComponent(MODEL, settings(tmp_path), client, ClosingExporter())
    component.close_resources()
    assert closed == [True]
