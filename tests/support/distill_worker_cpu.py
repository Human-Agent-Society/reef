"""CPU inputs for the tests of the worker hooks of an algorithm that keeps the teacher's values at K ids.

SDPO and OPD write their worker hooks as explicit steps (``reef/train/slime_backend/objectives/sdpo/worker.py``,
``reef/train/slime_backend/objectives/opd/worker.py``). Their tests compare those hooks with the library's general hooks
(``reef.train.slime_backend.objectives.distill.objective``). ``top_k_loss_inputs`` gives one micro-batch as the teacher's pass
leaves it, ``loss_and_gradient`` runs a loss on it, and ``two_step_teacher_passes`` runs a pre-train hook for two
optimizer steps of a fresh worker, with a plain forward pass in place of Megatron's. A consumer skips without
torch before it imports this module.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tests.support.distill_cpu import FakeActor, student_and_teacher_rows

from reef.train.slime_backend.objectives.distill import teacher
from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithm, DistillAlgorithmSettings
from reef.train.slime_backend.vocab_parallel import native_topk_ids

RESPONSE_LENGTHS = [3, 2]
SAMPLED_TOKENS = torch.tensor([0, 3, 6, 2, 5])
LOSS_MASKS = ([1.0, 0.0, 1.0], [1.0, 1.0])
SEED = 7
#: The vocabulary of the plain forward pass of ``two_step_teacher_passes``.
PASS_VOCAB_SIZE = 7


def top_k_loss_inputs(
    algorithm: DistillAlgorithm,
    settings: DistillAlgorithmSettings,
    *,
    sample_weights: list[float],
    rollout_log_probs: bool,
) -> tuple[Namespace, dict[str, Any]]:
    """The worker's arguments and one micro-batch of two samples, as a teacher's pass at K ids leaves it.

    The K ids of each token are the highest of the student's logits or of the teacher's distribution, as
    ``settings.top_k_source`` says. With ``rollout_log_probs`` the batch holds the old-policy log-probabilities
    that the actor computes with the weights of the job's start.
    """
    student, teacher_rows = student_and_teacher_rows(seed=SEED)
    args = Namespace(
        score_centering=False, calculate_per_token_loss=False, log_probs_chunk_size=2, rollout_temperature=1.0
    )
    algorithm.apply_driver_options(args, settings)
    ids = native_topk_ids(student if settings.top_k_source == "student" else teacher_rows, settings.top_k, None, 1, 0)
    batch: dict[str, Any] = {
        "total_lengths": [length + 1 for length in RESPONSE_LENGTHS],
        "response_lengths": RESPONSE_LENGTHS,
        "unconcat_tokens": [
            torch.cat([torch.tensor([0]), tokens]) for tokens in SAMPLED_TOKENS.split(RESPONSE_LENGTHS)
        ],
        "loss_masks": [torch.tensor(mask) for mask in LOSS_MASKS],
        "distill_sample_weights": sample_weights,
        "distill_teacher_topk_ids": list(ids.split(RESPONSE_LENGTHS)),
        "distill_teacher_topk_log_probs": list(teacher_rows.gather(-1, ids).float().split(RESPONSE_LENGTHS)),
        "distill_teacher_sampled_log_probs": list(
            teacher_rows.gather(-1, SAMPLED_TOKENS[:, None])[:, 0].float().split(RESPONSE_LENGTHS)
        ),
    }
    if rollout_log_probs:
        sampler = torch.log_softmax(student + 0.5 * torch.sin(student), dim=-1)
        batch["log_probs"] = list(sampler.gather(-1, SAMPLED_TOKENS[:, None])[:, 0].split(RESPONSE_LENGTHS))
    return args, batch


def loss_and_gradient(
    loss_function: Callable[..., tuple[torch.Tensor, dict[str, torch.Tensor]]], args: Namespace, batch: dict[str, Any]
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """The loss, the metrics and the gradient on the student's logits of one loss function.

    The caller installs the CPU batch adapters first (``tests.support.distill_cpu.install_cpu_batch_adapters``).
    """
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    logits = student_and_teacher_rows(seed=SEED)[0].clone().requires_grad_(True)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], None, args.calculate_per_token_loss
    )
    loss, metrics = loss_function(args, batch, logits, reduce)
    loss.backward()
    return loss.detach(), metrics, logits.grad


def assert_same_loss(
    actual: tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor],
    expected: tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor],
) -> None:
    """Two results of ``loss_and_gradient`` are equal bit for bit: the loss, the gradient and each metric."""
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[2], expected[2])
    assert list(actual[1]) == list(expected[1])
    for name, value in actual[1].items():
        assert torch.equal(value, expected[1][name]), name


def step_batch() -> dict[str, Any]:
    """The samples of one optimizer step: three student sequences, and a teacher sequence for each that ends with
    the same reply tokens after another prompt."""
    return {
        "tokens": [torch.tensor([4, 1, 2, 3]), torch.tensor([5, 6, 2]), torch.tensor([1, 3])],
        "teacher_tokens": [torch.tensor([6, 5, 2, 3]), torch.tensor([3, 4, 1, 2]), torch.tensor([2, 6, 3])],
        "response_lengths": [2, 1, 1],
        "loss_masks": [torch.ones(2), torch.ones(1), torch.ones(1)],
        "rewards": [0.0, 1.0, 0.0],
        "distill_sample_weights": [1.0, 1.0, 1.0],
    }


def two_step_teacher_passes(
    monkeypatch: pytest.MonkeyPatch,
    hook: Callable[[Any, dict[str, Any]], None],
    algorithm: DistillAlgorithm,
    settings: DistillAlgorithmSettings,
    batches: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> SimpleNamespace:
    """Two optimizer steps of a fresh worker: the hook, one training step, and the hook again.

    ``batches`` holds the samples of the two steps, which the hook changes; None gives ``step_batch`` for each.

    The plain forward pass scales its logits by the model's weight, so the kept values show which weights a pass
    ran on. The result holds the two batches after their hook (``first``, ``second``), the model's weights after
    the second hook (``weights``), the checkpoints that the actor loaded (``loaded``) and how many of them as frozen weights
    (``frozen_loads``), the names of the timed
    blocks (``timed``), and the number of forward passes (``passes``).
    """
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_virtual_pipeline_model_parallel_world_size=lambda: None,
    )
    timed: list[str] = []
    passes: list[int] = []

    @contextmanager
    def timer(name: str):
        timed.append(name)
        yield

    class Iterator:
        def __init__(self, data, indices):
            self.data = data
            self.indices = indices

    def forward_only(callback, args, model, iterators, num_microbatches):
        """Slime's pass: the callback sees the microbatches in schedule order, their samples packed end to end."""
        data = iterators[0].data
        passes.append(len(iterators[0].indices))
        collected: dict = {}
        for sample_indices in iterators[0].indices:
            unconcat_tokens = [data["tokens"][index] for index in sample_indices]
            packed = torch.cat(unconcat_tokens).float()
            logits = torch.outer(packed, torch.arange(1, PASS_VOCAB_SIZE + 1).float()).sin() * model["w"][0].float()
            _, output = callback(
                logits[None],
                args=args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=[len(tokens) for tokens in unconcat_tokens],
                response_lengths=[data["response_lengths"][index] for index in sample_indices],
            )
            for key, rows in output.items():
                collected.setdefault(key, []).extend(rows)
        return collected

    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=Iterator))
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", SimpleNamespace(forward_only=forward_only))
    monkeypatch.setitem(sys.modules, "slime.observability.timer", SimpleNamespace(timer=timer))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    # A fresh worker process has built no teacher.
    monkeypatch.setattr(teacher, "TEACHER_CACHE", [])

    actor = FakeActor()
    actor.args = Namespace(
        seq_length=32,
        max_tokens_per_gpu=6,
        rollout_temperature=1.0,
        log_probs_chunk_size=1,
        score_centering=False,
        # A worker without a model directory, without a reference model and without a directory of checkpoints.
        hf_checkpoint=None,
        ref_load=None,
        save=None,
        # The worker loaded the startup weights, not the checkpoint of a rollout.
        ckpt_step=None,
        moe_router_enable_expert_bias=False,
    )
    algorithm.apply_driver_options(actor.args, settings)

    first, second = (step_batch(), step_batch()) if batches is None else batches
    hook(actor, first)
    actor.train_step(1.0)
    hook(actor, second)
    return SimpleNamespace(
        first=first,
        second=second,
        weights=actor.model["w"].tolist(),
        loaded=actor.loaded,
        frozen_loads=len(actor.frozen_load_steps),
        timed=timed,
        passes=passes,
    )
