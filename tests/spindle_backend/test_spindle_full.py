"""CPU contract tests for Spindle's full-parameter training component, its serving, and its deployment (RFC #996)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.artifact.sources import REFERENCE_FILE, HuggingFaceRevision, read_reference
from reef.config.training import training_deployment_for
from reef.core.errors import DeployConfigError
from reef.core.evaluation.policy import PolicyModel
from reef.core.weight_layout import ArtifactFormat
from reef.deploy.orchestrator import resolve_deployment_config
from reef.inference.tinker import TinkerInferenceRuntime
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
from tests.support.hugging_face_hub import COMMIT, MemoryHub
from tests.support.job_data import content_job_id, job_data_ref
from tests.support.spindle import BASE, MODEL, RELEASES, SPINDLE, Exporter, SpindleClient, settings
from tests.support.tinker_client import SameSampler

FILES = {"config.json": b"{}", "model.safetensors": b"base-weights"}


class Objective(ImportanceSamplingLoss):
    name = "spindle-full-test-objective"

    def prepare_job(self, batch, state):
        return TrainingSignal("train", {}, advantages=tuple(1.0 for _ in batch.samples))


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
    job_id = content_job_id(component.facts.name, start, data.to_dict()["samples"], parameters)
    component.submit(TrainingJob(job_id, component.facts.name, start, job_data_ref(data), parameters, scenario="s"))
    deadline = time.monotonic() + 10
    while (status := component.status(job_id)).state == "running":
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    assert status.state == "finished", status
    return status


@pytest.mark.integration
def test_spindle_restart_changes_the_base_but_keeps_the_saved_sampler_and_training_state(tmp_path, client, exporter):
    revision = HuggingFaceRevision(MODEL, COMMIT)
    with contextlib.closing(SpindleFullTrainingComponent(MODEL, settings(tmp_path), client, exporter)) as component:
        component.start_jobs()
        assert component.facts.artifact_format == ArtifactFormat("full")
        base = component.facts.default_start()
        assert dict(base.files) == {REFERENCE_FILE: json.dumps(revision.to_dict()) + "\n"}
        assert base.inputs == {"model": BASE, "service": SPINDLE}
        reference = Path(component.base_start)
        assert read_reference(reference) == revision and component.start_at(reference) == FreshStart(MODEL)
        status = train(component)
        assert client.starts == [FreshStart(MODEL)]
        snapshot = Path(status.checkpoints[0].artifact_path)
        saved = TinkerCheckpoint.read(snapshot)
        assert saved.lora_rank is None and saved.service == SPINDLE
        assert exporter.exported == [(saved.state_path, revision)]
        assert read_reference(snapshot) == HuggingFaceRevision(RELEASES, f"{1:040x}")

    later = HuggingFaceRevision(MODEL, "f" * 40)
    with contextlib.closing(
        SpindleFullTrainingComponent(MODEL, settings(tmp_path, base=later.uri), client, exporter)
    ) as restarted:
        restarted.start_jobs()
        assert read_reference(Path(restarted.base_start)) == later
        assert restarted.start_at(Path(restarted.base_start)) == FreshStart(MODEL)
        resumed = train(restarted, start=str(snapshot))
        assert client.starts == [FreshStart(MODEL), saved]
        successor = Path(resumed.checkpoints[0].artifact_path)
        assert read_reference(successor) == HuggingFaceRevision(RELEASES, f"{2:040x}")
        assert exporter.exported[-1] == (TinkerCheckpoint.read(successor).state_path, later)
    runtime = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL, service=SPINDLE, weight_kind="model")
    lora = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL, service=SPINDLE)
    try:
        assert runtime.served_weight_kind == "model"
        assert runtime.artifact_model(Artifact.local(reference)) == PolicyModel(MODEL)
        for path in (snapshot, successor):
            assert runtime.artifact_model(Artifact.local(path)) == PolicyModel(
                TinkerCheckpoint.read(path).sampler_path
            )
        with pytest.raises(ValueError, match=r"missing tinker-checkpoint\.json"):
            lora.artifact_model(Artifact.local(reference))
        (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision("other/model", COMMIT).to_dict()))
        with pytest.raises(ValueError, match="not to the base model"):
            runtime.artifact_model(Artifact.local(reference))
    finally:
        runtime.shutdown()
        lora.shutdown()


@pytest.mark.integration
def test_spindle_import_validates_remote_weights_then_restores_a_durable_local_manifest(
    component, client, hub, tmp_path
):
    full = TinkerCheckpoint(MODEL, None, "tinker://f/state", "tinker://f/sampler", service=SPINDLE)
    full.write(tmp_path / "full")
    with pytest.raises(ValueError, match=f"holds {REFERENCE_FILE} beside its manifest"):
        TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
    # A snapshot's reference must resolve to full weights.
    (tmp_path / "full" / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()))
    TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
    assert client.checked[-1] == full
    start = Path(component.import_start(tmp_path / "full"))
    assert start.parent == component.state_dir / "imported" and component.start_at(start) == full
    assert component.import_start(tmp_path / "full") == str(start)
    # Losing either half of the remote release invalidates future imports.
    for name in FILES:
        saved = hub.files.pop(name)
        with pytest.raises(ValueError, match="holds no full weights"):
            TrainingArtifactLayout(component).check(DirectoryFiles(tmp_path / "full"))
        hub.files[name] = saved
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
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, COMMIT).to_dict()))
    assert component.import_start(reference) == component.base_start
    (reference / REFERENCE_FILE).write_text(json.dumps(HuggingFaceRevision(MODEL, "f" * 40).to_dict()))
    with pytest.raises(ValueError, match="starts only from its base"):
        component.import_start(reference)
    (tmp_path / "full" / REFERENCE_FILE).unlink()
    assert component.start_at(start) == full
    train(component, start=str(start))
    assert client.starts == [full]


@pytest.mark.integration
def test_sdk_sessions_release_only_loaded_models_and_can_restore_after_load_failure(tmp_path, monkeypatch):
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
    ended = []
    infos = []
    restored = []

    def restore(path):
        restored.append(path)
        return FailedLoad() if len(restored) == 1 else trainer

    service = SimpleNamespace(
        create_rest_client=lambda: SimpleNamespace(
            get_weights_info_by_tinker_path=lambda path: SimpleNamespace(result=lambda timeout: infos[-1])
        ),
        create_training_client_from_state_with_optimizer=restore,
        close=lambda status: SimpleNamespace(result=lambda timeout: ended.append(status)),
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
    with pytest.raises(RuntimeError, match="no engine"):
        full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    assert ended == ["success", "errored"] and unloaded == ["model-7"]
    full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    infos.append(SimpleNamespace(base_model=MODEL, is_lora=True, lora_rank=32))
    with pytest.raises(ValueError, match="is no full-parameter checkpoint"):
        full.train(checkpoint, [[row]], ImportanceSamplingLoss(), [1e-6], kl_coef=0.0)
    assert restored == [checkpoint.state_path] * 2
    assert unloaded == ["model-7"] * 2 and created == [MODEL]
    assert ended == ["success", "errored", "success", "errored"]


class FailedLoad:
    """What the SDK returns for a model whose load failed: each use of it raises the load's error."""

    def __getattr__(self, name):
        raise RuntimeError("no engine")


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
        answered: Future[object] = Future()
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


@pytest.mark.integration
def test_sdk_reclaims_undescribed_models_without_masking_the_error_then_accepts_a_retry(monkeypatch):
    tinker = pytest.importorskip("tinker")
    sent = []

    def answer(sdk, holder, path, body, response_type, *, timeout_seconds=None):
        sent.append((path, body.get("model_id")))
        if path == "/api/v1/create_model":
            assert body["base_model"] == MODEL and body["parameterization"] == {"type": "full"}
            assert body["session_id"] == "session-1" and body["model_seq_id"] == 3
            assert timeout_seconds is None
            return sdk.types.CreateModelResponse(model_id="model-7")
        assert timeout_seconds == 5
        if holder.unload_error is not None:
            raise holder.unload_error
        return sdk.types.UnloadModelResponse(model_id="model-7")

    monkeypatch.setattr(client_module, "post_request", answer)
    holder = SessionHolder(LookupError("no description"))
    service = SimpleNamespace(holder=holder)
    for failure_on_unload in (
        None,
        TimeoutError(),
        ValueError("Error retrieving result: no such model with status 404"),
        tinker.lib.retryable_exception.RetryableException("Promise expired/broken"),
        tinker.RequestFailedError("no such model", request_id="r-1", category=tinker.types.RequestErrorCategory.User),
    ):
        holder.unload_error = failure_on_unload
        failure = LookupError("no description")
        holder.info = failure
        with pytest.raises(LookupError, match="no description") as raised:
            client_module.create_full_training_client(tinker, service, MODEL, timeout_seconds=5)
        assert raised.value is failure
        assert sent == [("/api/v1/create_model", None), ("/api/v1/unload_model", "model-7")]
        sent.clear()
        holder.info = tinker.types.GetInfoResponse(
            model_id="model-7", model_data=tinker.types.ModelData(model_name=MODEL)
        )
        trainer = client_module.create_full_training_client(tinker, service, MODEL, timeout_seconds=5)
        assert sent == [("/api/v1/create_model", None)]
        assert isinstance(trainer, tinker.TrainingClient) and trainer.model_id == "model-7"
        sent.clear()


@pytest.mark.integration
def test_deployment_resolves_one_pinned_model_for_trainer_and_sampler(tmp_path, monkeypatch, client) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "spindle-key")
    deployment = training_deployment_for("spindle_full")
    assert isinstance(deployment, SpindleFullDeployment)
    options = {
        "state-dir": str(tmp_path / "state"),
        "base-url": SPINDLE,
        "base": BASE,
        "release-repo": RELEASES,
        "learning-rate": "1e-6",
    }
    config_settings = service_settings(options, SpindleFullSettings)
    assert (config_settings.base_revision, config_settings.learning_rate) == (HuggingFaceRevision(MODEL, COMMIT), 1e-6)
    serving = deployment.trainer_serving_config({"training_backend_options": options})
    assert (serving["type"], serving["base_url"], serving["parameterization"]) == ("tinker", SPINDLE, "full")
    raw = {"training": {"backend": "spindle_full", "options": options}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    assert config["reef"]["model_path"] == MODEL
    # The base is the deployment's one model: the deployment file names none.
    with pytest.raises(DeployConfigError, match=r"inference\.model-path was removed"):
        resolve_deployment_config({**raw, "inference": {"model-path": MODEL}}, None, tmp_path / "other.yaml")
    with contextlib.closing(
        SpindleFullTrainingComponent(config["reef"]["model_path"], config_settings, client, Exporter())
    ) as app:
        assert app.facts.default_start().inputs == {"model": BASE, "service": serving["base_url"]}
        assert app.start_at(Path(app.base_start)) == FreshStart(MODEL)
    with pytest.raises(ValueError, match="not the repo of the base"):
        SpindleFullTrainingComponent("other/model", settings(tmp_path), client, Exporter())
    with pytest.raises(ValueError, match="requires base_url"):
        SpindleFullSettings(state_dir=str(tmp_path), base=BASE, release_repo=RELEASES)
    with pytest.raises(ValueError, match="40-digit commit SHA"):
        settings(tmp_path, base=f"hf://{MODEL}@main")


@pytest.mark.integration
def test_volume_publication_reloads_each_checkpoint_and_reuses_only_matching_base_files(tmp_path, monkeypatch):
    from unittest.mock import Mock

    volume = tmp_path / "volume"
    path = "tinker://model-7/weights/step-2"
    directory = checkpoint_directory(path)
    assert directory == "step-2/model-7"
    with pytest.raises(ValueError, match="no Spindle checkpoint path"):
        checkpoint_directory("tinker://model-7/sampler_weights/step-2")
    checkpoint = volume / directory
    reloads = []

    def reload_volume():
        reloads.append(len(reloads) + 1)
        checkpoint.mkdir(parents=True, exist_ok=True)
        for name, data in {
            "model.safetensors": bytes(reloads),
            "config.json": b"{}",
            "checkpoint_rank0.pt": b"state",
            "metadata.json": b"{}",
        }.items():
            (checkpoint / name).write_bytes(data)

    modal = Mock()
    modal.Volume.from_name.return_value.reload.side_effect = reload_volume
    monkeypatch.setitem(sys.modules, "modal", modal)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"base": true}')
    (base / "generation_config.json").write_text('{"eos_token_id": [1, 8]}')
    downloads = []

    def download(repo, revision, allow_patterns):
        assert "generation_config.json" in allow_patterns
        downloads.append((repo, revision))
        (base / "tokenizer.json").write_text(revision)
        return str(base)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    staging = []

    class Hub:
        def create_repo(self, repo, *, private, exist_ok):
            assert repo == RELEASES and private and exist_ok

        def upload_folder(self, *, repo_id, folder_path, commit_message, delete_patterns):
            staging.append(folder_path)
            assert repo_id == RELEASES and delete_patterns == ["*"] and path in commit_message
            assert {p.name: p.read_bytes() for p in folder_path.iterdir()} == {
                "model.safetensors": bytes(range(1, len(staging) + 1)),
                "config.json": b"{}",
                "generation_config.json": b'{"eos_token_id": [1, 8]}',
                "tokenizer.json": revision.encode(),
            }
            if len(staging) == 2:
                raise OSError("hub busy")
            return SimpleNamespace(oid=f"{len(staging):040x}")

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    publish = checkpoint_upload("checkpoints", "research")
    later = "c" * 40
    for attempt, revision in enumerate([COMMIT, COMMIT, later, COMMIT], 1):
        args = (str(volume), directory, RELEASES, MODEL, revision, path)
        if attempt == 2:
            with pytest.raises(OSError, match="hub busy"):
                publish(*args)
        else:
            assert publish(*args) == f"{attempt:040x}"
        assert not staging[-1].exists()
        assert len(reloads) == attempt
        modal.Volume.from_name.assert_called_with("checkpoints", environment_name="research")
    assert downloads == [(MODEL, COMMIT), (MODEL, later)]
    assert len(list((volume / BASE_CACHE_DIR).rglob(BASE_CACHE_READY))) == 2
    with pytest.raises(FileNotFoundError, match="holds no Hugging Face weights"):
        checkpoint_upload()(str(volume), "step-3/model-7", RELEASES, MODEL, COMMIT, "tinker://model-7/weights/step-3")


@pytest.mark.integration
def test_component_reuses_the_exporter_then_recovers_and_closes_its_session(tmp_path, monkeypatch, client) -> None:

    class FakeModalError(Exception):
        pass

    state = SimpleNamespace(runs=0, exits=0, calls=0, fail=None)

    class FakeRemote:
        def remote(self, *args):
            state.calls += 1
            if state.fail is not None:
                exc = state.fail
                state.fail = None
                raise exc
            return f"{state.calls:040x}"

    class FakeRun:
        def __enter__(self):
            state.runs += 1
            return self

        def __exit__(self, *_exc):
            state.exits += 1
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
    config = settings(tmp_path)
    exporter = ModalCheckpointExporter(config)
    base = HuggingFaceRevision(MODEL, COMMIT)

    first = exporter.export("tinker://m/weights/s1", base)
    second = exporter.export("tinker://m/weights/s2", base)
    assert (first.commit, second.commit) == (f"{1:040x}", f"{2:040x}")
    assert (state.runs, state.exits) == (1, 0)

    state.fail = FileNotFoundError("no weights")
    with pytest.raises(ValueError, match="no weights"):
        exporter.export("tinker://m/weights/s3", base)
    assert (state.runs, state.exits) == (1, 0)

    state.fail = FakeModalError("rpc dropped")
    with pytest.raises(RuntimeError, match="rpc dropped"):
        exporter.export("tinker://m/weights/s4", base)
    assert (state.runs, state.exits) == (1, 1)

    # The next snapshot goes through the component, which owns the replacement session.
    snapshot = tmp_path / "snapshot"
    checkpoint = TinkerCheckpoint(MODEL, None, "tinker://m/weights/s5", "tinker://m/sampler/s5", service=SPINDLE)
    checkpoint.write(snapshot)
    with contextlib.closing(SpindleFullTrainingComponent(MODEL, config, client, exporter)) as component:
        component.complete_artifact(checkpoint, snapshot)
        assert (state.runs, state.exits) == (2, 1)
        assert read_reference(snapshot) == HuggingFaceRevision(RELEASES, f"{5:040x}")
        assert component.start_at(snapshot) == checkpoint
    assert (state.runs, state.exits) == (2, 2)
