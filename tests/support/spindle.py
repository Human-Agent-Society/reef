"""A fake Spindle service and the settings of a Tinker component that trains through it."""

from __future__ import annotations

from pathlib import Path

from tests.support.chat_templates import CharTemplate
from tests.support.hugging_face_hub import COMMIT

from reef.artifact.sources import HuggingFaceRevision
from reef.integration.tinker.sampling import SampleResult, TinkerSampler
from reef.train.spindle_backend.export import CheckpointExporter
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.client import TinkerClient

MODEL = "org/model"


SPINDLE = "https://spindle.example"


BASE = f"hf://{MODEL}@{COMMIT}"


RELEASES = "org/model-releases"


def settings(tmp_path: Path, **options: str) -> SpindleFullSettings:
    values = {"state_dir": str(tmp_path / "state"), "base_url": SPINDLE, "base": BASE, "release_repo": RELEASES}
    return SpindleFullSettings(**{**values, **options})


class Exporter(CheckpointExporter):
    """Exports each checkpoint to the next commit of the snapshot repo, and keeps what it exported."""

    def __init__(self) -> None:
        self.exported: list[tuple[str, HuggingFaceRevision]] = []

    def export(self, state_path, base):
        self.exported.append((state_path, base))
        return HuggingFaceRevision(RELEASES, f"{len(self.exported):040x}")


class SpindleClient(TinkerClient, TinkerSampler):
    """The SDK boundaries of a Spindle full-parameter engine as an offline double."""

    def __init__(self) -> None:
        self.starts: list[TinkerCheckpoint | FreshStart] = []
        self.sampled: list[str | None] = []
        self.checked: list[TinkerCheckpoint] = []

    def initialize(self) -> TinkerCheckpoint:
        raise AssertionError("a full-parameter component saves no base checkpoint")

    def train(self, start, steps, loss, learning_rates, *, kl_coef):
        self.starts.append(start)
        number = len(self.starts)
        return (
            TinkerCheckpoint(
                MODEL, None, f"tinker://full-{number}/state", f"tinker://full-{number}/sampler", service=SPINDLE
            ),
            {},
        )

    def chat_template(self, template_kwargs):
        return CharTemplate()

    def check_remote(self, checkpoint):
        self.checked.append(checkpoint)

    def render(self, messages, *, template_kwargs):
        return [101]

    def decode(self, tokens, *, skip_special_tokens=True):
        return "hello"

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.sampled.append(sampler_path)
        return SampleResult((201,), (-0.2,), "stop")

    def close(self) -> None:
        return
