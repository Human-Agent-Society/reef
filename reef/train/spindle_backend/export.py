"""Export the weights of a Spindle full-parameter checkpoint to a Hugging Face repo, on Modal (RFC #996).

Spindle's ``save_state`` writes a full-parameter checkpoint's Hugging Face weights next to its training state, in
the deployment's checkpoint Volume, at ``<name>/<model_id>/`` for the path ``tinker://<model_id>/weights/<name>``.
Spindle serves no download of them. So a function on Modal mounts the Volume, adds the base's tokenizer and chat
template, and commits the files to the snapshot repo; the snapshot then refers to that commit, which any serving
runtime loads.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from reef.artifact.sources import HuggingFaceRevision
from reef.train.spindle_backend.settings import SpindleFullSettings

#: Where the export function mounts the checkpoint Volume; Spindle mounts it at the same path.
CHECKPOINT_MOUNT = "/checkpoints"
#: Directory inside the checkpoint Volume holding cached base-model files across exports.
BASE_CACHE_DIR = ".reef-base-cache"
#: Marker file written last when a base-model cache directory is complete.
BASE_CACHE_READY = ".reef-cache-ready"
#: The files of a checkpoint directory that are its Hugging Face weights; the rest is training state.
WEIGHT_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")
#: The base's files that a model needs beside its weights: its tokenizer, chat template, processor and generation
#: config. Spindle saves no generation config, and without one a serving engine stops only at the tokenizer's EOS
#: token, not at the chat template's end-of-turn token. A checkpoint's own file of the same name replaces the base's.
BASE_FILES = (
    "generation_config.json",
    "tokenizer*",
    "*.jinja",
    "chat_template*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab*",
    "merges.txt",
    "processor_config.json",
    "*preprocessor_config.json",
)


def checkpoint_directory(state_path: str) -> str:
    """The directory in the checkpoint Volume of the Spindle checkpoint ``state_path``; ``ValueError`` otherwise."""
    parts = state_path.removeprefix("tinker://").split("/")
    if not state_path.startswith("tinker://") or len(parts) != 3 or parts[1] != "weights" or not all(parts):
        raise ValueError(f"{state_path} is no Spindle checkpoint path tinker://<model_id>/weights/<name>")
    return f"{parts[2]}/{parts[0]}"


class CheckpointExporter(ABC):
    """Puts the Hugging Face weights of a full-parameter checkpoint into a repo on the Hub.

    Values: ``export(state_path, base)`` returns a commit of the exporter's repo whose files are exactly the
    weights of the checkpoint at ``state_path`` (its safetensors, ``config.json`` and ``generation_config.json``) and
    the tokenizer, chat template, processor and generation config files of ``base``; a checkpoint's file replaces the
    base's file of the same name. It raises ``ValueError`` for a path that names no
    checkpoint with weights, and ``RuntimeError`` when the export fails. Purpose: the Spindle full-parameter
    component exports each saved checkpoint, so that its snapshot refers to the weights on the Hub.
    """

    @abstractmethod
    def export(self, state_path: str, base: HuggingFaceRevision) -> HuggingFaceRevision: ...

    def close(self) -> None:
        """Release resources held by the exporter; safe to call repeatedly."""
        return


class ModalCheckpointExporter(CheckpointExporter):
    """Export with a function on Modal, in the Spindle deployment's environment, which mounts its checkpoint Volume.

    Values: ``repo``, ``volume``, ``environment``, ``secret`` and ``timeout_s`` configure the Modal upload function.
    ``session_lock`` serializes lazy startup, remote calls and teardown of the persistent ``app.run()`` context stored
    in ``session_stack``, ``upload_handle`` and ``modal_error_type``.
    Purpose: ``SpindleFullTrainingComponent`` exports saved checkpoints through one reused Modal app session until
    ``close()`` tears it down. It needs Modal credentials and the Modal Secret ``config.hf_secret``, whose
    ``HF_TOKEN`` writes ``config.release_repo``.
    """

    def __init__(self, config: SpindleFullSettings, *, timeout_s: float = 3 * 3600) -> None:
        self.repo = config.release_repo
        self.volume = config.checkpoint_volume
        self.environment = config.modal_environment
        self.secret = config.hf_secret
        self.timeout_s = timeout_s
        self.session_lock = threading.Lock()
        self.session_stack: contextlib.ExitStack | None = None
        self.upload_handle: Any = None
        self.modal_error_type: type[BaseException] | None = None

    def ensure_session(self) -> tuple[Any, type[BaseException]]:
        """Start the persistent Modal app session if not already active; caller holds ``session_lock``."""
        if self.upload_handle is not None and self.modal_error_type is not None:
            return self.upload_handle, self.modal_error_type
        try:
            modal: Any = importlib.import_module("modal")
        except ImportError as exc:
            raise RuntimeError(
                "exporting Spindle checkpoints needs Modal: uv pip install 'reef-infra[modal]'"
            ) from exc
        app = modal.App("reef-spindle-export")
        # A serialized function runs under the Python version that pickled it.
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        upload = app.function(
            image=modal.Image.debian_slim(python_version=python).pip_install("huggingface_hub[hf_xet]>=1.0"),
            volumes={CHECKPOINT_MOUNT: modal.Volume.from_name(self.volume, environment_name=self.environment)},
            secrets=[modal.Secret.from_name(self.secret, environment_name=self.environment)],
            env={"HF_XET_HIGH_PERFORMANCE": "1"},
            cpu=4,
            memory=16384,
            timeout=int(self.timeout_s),
            serialized=True,
        )(checkpoint_upload(self.volume, self.environment))
        modal_error: type[BaseException] = modal.exception.Error
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(app.run(environment_name=self.environment))
        except modal_error as exc:
            stack.close()
            raise RuntimeError(f"starting Modal export app failed: {exc}") from exc
        except BaseException:
            stack.close()
            raise
        self.session_stack = stack
        self.upload_handle = upload
        self.modal_error_type = modal_error
        return upload, modal_error

    def close_session_unlocked(self) -> None:
        """Close the active Modal session and clear its handle; caller holds ``session_lock``."""
        stack = self.session_stack
        self.session_stack = None
        self.upload_handle = None
        self.modal_error_type = None
        if stack is not None:
            stack.close()

    def close(self) -> None:
        """Close the persistent Modal app session if one is active."""
        with self.session_lock:
            self.close_session_unlocked()

    def export(self, state_path: str, base: HuggingFaceRevision) -> HuggingFaceRevision:
        directory = checkpoint_directory(state_path)
        with self.session_lock:
            upload, modal_error = self.ensure_session()
            try:
                commit = upload.remote(CHECKPOINT_MOUNT, directory, self.repo, base.repo, base.commit, state_path)
            except FileNotFoundError as exc:
                raise ValueError(str(exc)) from exc
            except modal_error as exc:
                self.close_session_unlocked()
                raise RuntimeError(f"exporting {state_path} to {self.repo} failed: {exc}") from exc
        return HuggingFaceRevision(self.repo, commit)


def checkpoint_upload(
    volume: str | None = None, environment: str | None = None
) -> Callable[[str, str, str, str, str, str], str]:
    """The function that commits a checkpoint's weights and the base's other files to a repo, on Modal.

    ``upload(mount, directory, repo, base_repo, base_commit, state_path)`` reads ``directory`` of the checkpoint
    Volume at ``mount``, and commits its weights and the base's ``BASE_FILES`` to ``repo``: exactly those files,
    since it deletes what the repo's previous commit held. It caches ``BASE_FILES`` on the Volume by
    ``base_repo@base_commit`` so warm exports skip ``snapshot_download``. It returns the commit SHA, and raises
    ``FileNotFoundError`` when the directory holds no safetensors. It is a nested function so that Modal pickles it
    by value: the container has huggingface_hub, and no Reef.

    With ``volume``, the name of the mounted checkpoint Volume in the Modal ``environment``, each call first reloads
    the Volume: a warm container of the reused app session sees only the checkpoints committed before its last
    reload otherwise. Without it, the call reads ``mount`` as it is, as a test does.
    """

    def upload(mount: str, directory: str, repo: str, base_repo: str, base_commit: str, state_path: str) -> str:
        import hashlib
        import os
        import shutil
        import tempfile
        import uuid
        from pathlib import Path

        from huggingface_hub import HfApi, snapshot_download

        if volume is not None:
            import modal

            modal.Volume.from_name(volume, environment_name=environment).reload()
        source = Path(mount) / directory
        weights = [
            path
            for path in (sorted(source.iterdir()) if source.is_dir() else ())
            if path.suffix == ".safetensors" or path.name in WEIGHT_FILES
        ]
        if not any(path.suffix == ".safetensors" for path in weights):
            raise FileNotFoundError(f"the Spindle checkpoint {state_path} holds no Hugging Face weights in {source}")
        cache_key = hashlib.sha256(f"{base_repo}@{base_commit}".encode()).hexdigest()[:24]
        cache_dir = Path(mount) / ".reef-base-cache" / cache_key
        ready = cache_dir / ".reef-cache-ready"
        if ready.is_file():
            base = cache_dir
        else:
            downloaded = Path(snapshot_download(base_repo, revision=base_commit, allow_patterns=list(BASE_FILES)))
            cache_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_dir.parent / f".{cache_key}.{uuid.uuid4().hex}.tmp"
            tmp_cache.mkdir()
            try:
                for path in downloaded.iterdir():
                    if path.is_file():
                        shutil.copy2(path, tmp_cache / path.name)
                (tmp_cache / ".reef-cache-ready").write_text(f"{base_repo}@{base_commit}\n", encoding="utf-8")
                os.replace(tmp_cache, cache_dir)
            except OSError:
                shutil.rmtree(tmp_cache, ignore_errors=True)
            base = cache_dir if ready.is_file() else downloaded
        staging = Path(tempfile.mkdtemp())
        try:
            for path in base.iterdir():
                if path.is_file() and path.name != ".reef-cache-ready":
                    shutil.copy2(path, staging / path.name)
            for path in weights:
                # The checkpoint's own config and weights replace the base's; a link uploads without a copy.
                (staging / path.name).unlink(missing_ok=True)
                (staging / path.name).symlink_to(path)
            api = HfApi()
            api.create_repo(repo, private=True, exist_ok=True)
            commit = api.upload_folder(
                repo_id=repo,
                folder_path=staging,
                commit_message=f"Spindle checkpoint {state_path}",
                delete_patterns=["*"],
            )
            return str(commit.oid)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    return upload
