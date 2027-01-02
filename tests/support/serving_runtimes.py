"""Shared engines and helpers for the ``test_serving*`` test modules."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.core.snapshot import SnapshotRef
from reef.core.weight_layout import ADAPTER_DIR
from reef.inference.contracts import InferenceHandler
from reef.inference.deployment import InferenceService
from reef.inference.engine_groups import (
    engine_group_name,
)
from tests.support.runtime_stubs import RunningEngines
from tests.support.serving import Engines


def full(number: int) -> str:
    """The name of the full-weight engine group ``number`` of the test model."""
    return engine_group_name("full", number, "test-model")


class ServiceEngines(RunningEngines):
    """Running engines that ``service`` owns and watches."""

    def __init__(self, backend, service) -> None:
        super().__init__(backend)
        self.service = service

    def check_health(self) -> None:
        self.service.check_health()

    def close(self) -> None:
        self.service.close()


def opened(runtime):
    """``runtime`` after control opened it."""
    runtime.open()
    return runtime


class Handler(InferenceHandler):
    async def inference(self, artifact, path, payload):
        raise AssertionError("unused")


class Service(InferenceService):
    """The service that owns the engines; only ``close`` is reached."""

    def __init__(self) -> None:
        self.closed = 0

    @classmethod
    def from_config(cls, config):
        raise AssertionError("unused")

    def start(self, resources):
        raise AssertionError("unused")

    def backend(self, connection):
        raise AssertionError("unused")

    def check_health(self):
        raise AssertionError("unused")

    def poll(self):
        raise AssertionError("unused")

    def close(self):
        self.closed += 1


def saved_adapter(path: Path) -> Path:
    (path / ADAPTER_DIR).mkdir(parents=True)
    (path / ADAPTER_DIR / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (path / "tinker-checkpoint.json").write_text("{}")
    return path


def saved_full_weights(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    return path


def saved_base_root(path: Path, model: str = "Qwen/Qwen3-8B") -> Path:
    """A base root: the base file alone, which names the default start of ``model``."""
    path.mkdir(parents=True)
    (path / BASE_FILE).write_text(BaseRoot({"model": model, "lora_rank": "16"}).to_text())
    return path


def published_snapshot(path: Path, artifact_id: str) -> Artifact:
    return Artifact(SnapshotRef(artifact_id, None), None, artifact_id=artifact_id, local_path=path)


class PartialFullWeightEngines(Engines):
    """Two replicas whose first weight replacement can succeed before the load raises.

    ``weights`` has one checkpoint path or None for each replica. ``paused`` prevents generation;
    ``fail_load`` makes a load replace only the first replica while retaining both previous load IDs.
    ``resumed`` is set after each resume, so a test can wait for background recovery.
    Tests generate the resident paths to distinguish their contents from the reported load IDs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.weights: tuple[Path | None, Path | None] = (None, None)
        self.paused = False
        self.fail_load = False
        self.resumed = threading.Event()

    def initialize_version(self, runtime_load_id):
        super().initialize_version(runtime_load_id)
        self.versions *= 2

    def load_weight_files(self, files, *, adapter_name, runtime_load_id):
        self.weights = (files.path, self.weights[1])
        if self.fail_load:
            raise RuntimeError("one replica changed weights before the load failed")
        self.weights = (files.path, files.path)
        super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)
        self.versions *= 2

    def pause(self):
        super().pause()
        self.paused = True

    def resume(self):
        super().resume()
        self.paused = False
        self.resumed.set()

    def generate(self):
        if self.paused:
            raise RuntimeError("generation is paused")
        return self.weights
