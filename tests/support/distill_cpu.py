"""CPU stand-ins for the distillation tests: the inputs of the kernels, a fake actor, and the batch adapters.

The distillation loss and the teacher pass run on Megatron workers. These helpers let a test run them on CPU
torch alone: ``student_and_teacher_rows`` gives the rows of one vocab shard, ``FakeActor`` holds weights that a
teacher switches by tag, and ``install_cpu_batch_adapters`` puts plain implementations in place of the Megatron
and Slime functions that cut a batch into samples. A consumer skips without torch before it imports this module.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace

import pytest
import torch

from reef.train.slime_backend.objectives.distill.teacher import ACTOR_TAG

ROWS, VOCAB = 5, 11


def student_and_teacher_rows(seed: int, vocab: int = VOCAB, scale: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``ROWS`` rows of student logits and of teacher log-probabilities over ``vocab`` ids, in float64."""
    generator = torch.Generator().manual_seed(seed)
    student = torch.randn(ROWS, vocab, generator=generator, dtype=torch.float64) * scale
    teacher = torch.log_softmax(torch.randn(ROWS, vocab, generator=generator, dtype=torch.float64) * scale, dim=-1)
    return student, teacher


class FakeBackuper:
    """The actor's weight backups: copies of the model's tensors by tag."""

    def __init__(self, model: dict[str, torch.Tensor]) -> None:
        self._model = model
        self._backups: dict[str, dict[str, torch.Tensor]] = {}

    @property
    def backup_tags(self) -> set[str]:
        return set(self._backups)

    def backup(self, tag: str) -> None:
        self._backups[tag] = {name: tensor.detach().clone() for name, tensor in self._model.items()}

    def get(self, tag: str) -> dict[str, torch.Tensor]:
        return self._backups[tag]

    def restore(self, tag: str) -> None:
        for name, tensor in self._backups[tag].items():
            self._model[name].copy_(tensor)


class FakeActor:
    """An actor whose model is a dict of tensors: a bfloat16 weight and an integer buffer."""

    def __init__(self) -> None:
        self.model = {"w": torch.full((3,), 1.0, dtype=torch.bfloat16), "steps": torch.tensor([0])}
        self.weights_backuper = FakeBackuper(self.model)
        self.active = ACTOR_TAG
        self.loaded: list[tuple[str, str]] = []
        self.frozen_load_steps: list[int | None] = []
        # Megatron's scheduler counts the trained samples; a checkpoint restores the count.
        self.opt_param_scheduler = SimpleNamespace(num_steps=0)
        # The rollout whose checkpoint the worker loaded (``--ckpt-step``), and the rollout that it trains.
        self.args = Namespace(ckpt_step=None)
        self.training_rollout_id: int | None = None

    def _switch_model(self, tag: str) -> None:
        self.weights_backuper.restore(tag)
        self.active = tag

    def load_other_checkpoint(self, tag: str, path: str) -> None:
        self.loaded.append((tag, path))
        self.model["w"].fill_(7.0)
        self.weights_backuper.backup(tag)
        self.active = tag

    def load_frozen_checkpoint(self, tag: str, path: str) -> None:
        self.frozen_load_steps.append(self.args.ckpt_step)
        self.load_other_checkpoint(tag, path)

    def train_step(self, delta: float) -> None:
        self.model["w"].add_(delta)
        self.model["steps"].add_(1)
        self.opt_param_scheduler.num_steps += 1


def install_cpu_batch_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real loss and vocabulary math; replace GPU runtime batch extraction.

    ``logits`` of a batch are then the response rows of its samples, end to end: ``[sum of R, V]``.
    """

    def _responses(logits, *, args, unconcat_tokens, total_lengths, response_lengths, apply_temperature=True):
        rows = logits.split(response_lengths)
        return [
            (row, tokens[-length:])
            for row, tokens, length in zip(rows, unconcat_tokens, response_lengths, strict=True)
        ]

    def _log_probs(logits, *, with_entropy, **options):
        values = [
            torch.log_softmax(rows, -1).gather(-1, tokens[:, None])[:, 0]
            for rows, tokens in _responses(logits, **options)
        ]
        return None, {"log_probs": values}

    def _reducer(total_lengths, response_lengths, loss_masks, packed, calculate_per_token_loss):
        def _reduce(values):
            return sum(
                (part * mask).sum() / mask.sum().clamp_min(1)
                for part, mask in zip(values.split(response_lengths), loss_masks, strict=True)
            )

        return _reduce

    megatron = ModuleType("megatron")
    core = ModuleType("megatron.core")
    core.mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    loss_module = ModuleType("slime.backends.megatron_utils.loss")
    loss_module.get_responses = _responses
    loss_module.get_log_probs_and_entropy = _log_probs
    monkeypatch.setitem(sys.modules, loss_module.__name__, loss_module)
    cp_module = ModuleType("slime.backends.megatron_utils.cp_utils")
    cp_module.get_sum_of_sample_mean = _reducer
    monkeypatch.setitem(sys.modules, cp_module.__name__, cp_module)
