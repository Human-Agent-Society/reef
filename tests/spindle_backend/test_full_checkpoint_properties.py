"""Spindle checkpoints retain the configured base and its generation settings."""

import json
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.sources import HuggingFaceRevision, read_reference
from reef.train.spindle_backend.component import SpindleFullTrainingComponent
from reef.train.spindle_backend.export import checkpoint_upload
from reef.train.tinker_backend import client
from reef.train.tinker_backend.checkpoints import FreshStart
from tests.support.spindle import MODEL, Exporter, SpindleClient
from tests.support.spindle import settings as spindle_settings


# Fixes: 77b46675c
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.binary(min_size=20, max_size=20), min_size=2, max_size=5, unique=True))
def test_restarted_component_uses_the_new_base_revision_in_the_same_state_directory(revisions):
    with TemporaryDirectory() as root:
        stale = Path(root) / "stale"
        stale.mkdir()
        for i, rev in enumerate([*revisions, revisions[0]]):
            base = f"hf://{MODEL}@{rev.hex()}"
            config = spindle_settings(Path(root), base=base)
            with closing(SpindleFullTrainingComponent(MODEL, config, SpindleClient(), Exporter())) as app:
                assert read_reference(Path(app.base_start)) == HuggingFaceRevision(MODEL, rev.hex())
                assert app.start_at(Path(app.base_start)) == FreshStart(MODEL)
                assert app.facts.default_start().inputs["model"] == base
                if i:
                    with pytest.raises(ValueError, match="not the base"):
                        app.start_at(stale)
                for name, value in app.facts.default_start().files.items():
                    (stale / name).write_text(value)


# Fixes: f5005d465
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.lists(st.integers(0, 100000), min_size=2, max_size=6, unique=True), st.booleans())
def test_cached_base_generation_config_follows_weights_unless_the_checkpoint_supplies_one(eos, override):
    """The staging directory is what the serving engine will read, including all end-of-turn IDs."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        base, source = root / "base", root / "job"
        base.mkdir()
        source.mkdir()
        (source / "weights.safetensors").write_bytes(b"weights")
        (source / "optimizer.bin").write_bytes(b"state")
        config = "generation_config.json"
        (base / config).write_text(json.dumps({"eos_token_id": eos}))
        download = Mock(return_value=base)
        outputs = []
        staging = []
        api = Mock()

        def upload(folder_path, **kwargs):
            assert {path.name for path in folder_path.iterdir()} == {"weights.safetensors", config}
            staging.append(folder_path)
            assert (folder_path / "weights.safetensors").read_bytes() == (source / "weights.safetensors").read_bytes()
            outputs.append(json.loads((folder_path / config).read_text())["eos_token_id"])
            return SimpleNamespace(oid="commit")

        api.upload_folder.side_effect = upload
        patch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api, snapshot_download=download))
        export = checkpoint_upload()
        for i, own in enumerate((override, not override, override)):
            (source / "weights.safetensors").write_bytes(bytes([i]))
            if own:
                (source / config).write_text(json.dumps({"eos_token_id": eos[:1]}))
            else:
                (source / config).unlink(missing_ok=True)
            export(directory, "job", "releases", MODEL, "rev", "state")
            assert not staging[-1].exists()
            assert outputs[-1] == (eos[:1] if own else eos)
        download.assert_called_once()
        assert config in download.call_args.kwargs["allow_patterns"]


# Fixes: ebfbc79a6
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 1000), st.integers(1, 7200), st.booleans())
def test_full_parameter_client_gets_model_info_or_unloads_the_new_model(sequence, timeout, failed):
    sdk, holder, training = Mock(), Mock(), Mock()
    holder.get_training_client_id.return_value = sequence
    model_id = f"model-{sequence}"
    post = Mock(return_value=SimpleNamespace(model_id=model_id))
    future = holder.run_coroutine_threadsafe.return_value
    future.result.side_effect = TimeoutError("model info") if failed else None
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "tinker.lib.public_interfaces.training_client", training)
        patch.setitem(sys.modules, "tinker.lib.retryable_exception", SimpleNamespace(RetryableException=RuntimeError))
        patch.setattr(client, "post_request", post)
        sdk.types.CreateModelRequest.return_value.model_dump.return_value = {"base_model": MODEL}
        service = SimpleNamespace(holder=holder)
        if failed:
            with pytest.raises(TimeoutError, match="model info"):
                client.create_full_training_client(sdk, service, MODEL, timeout_seconds=timeout)
            sdk.TrainingClient.assert_not_called()
            sdk.types.UnloadModelRequest.assert_called_once_with(model_id=model_id)
        else:
            client.create_full_training_client(sdk, service, MODEL, timeout_seconds=timeout)
            sdk.TrainingClient.assert_called_once_with(
                holder, model_seq_id=sequence, model_id=model_id, info=future.result.return_value
            )
        training.fetch_training_info.assert_called_once_with(holder, model_id)
        future.result.assert_called_once_with(timeout=timeout)
        assert [call.args[2] for call in post.call_args_list] == ["/api/v1/create_model"] + (
            ["/api/v1/unload_model"] if failed else []
        )
        assert post.call_args_list[0].args[3]["parameterization"] == {"type": "full"}
        sdk.types.CreateModelRequest.assert_called_once_with(
            session_id=holder.get_session_id.return_value, model_seq_id=sequence, base_model=MODEL
        )
        assert post.call_args_list[0].kwargs == {}
        if failed:
            assert post.call_args_list[1].kwargs == {"timeout_seconds": timeout}
        else:
            sdk.types.UnloadModelRequest.assert_not_called()
