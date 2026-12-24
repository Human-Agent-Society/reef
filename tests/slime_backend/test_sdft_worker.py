"""SDFT's worker functions on CPU torch: the steps that the worker module writes out against the library's general
ones.

``reef/train/slime_backend/objectives/sdft/worker.py`` writes the loss and the self-teacher's pass as explicit steps.
For every setting of SDFT's method they must give what ``distill_loss`` and ``distill_actor_pre_train`` give. The
tests run both on the inputs of the distillation parity tests (``tests/support/distill_cpu.py``), with the Megatron and Slime batch
functions replaced by plain ones.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import FakeActor, install_cpu_batch_adapters, student_and_teacher_rows

from reef.train.slime_backend.objectives.distill import objective, teacher
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_objective_paths
from reef.train.slime_backend.objectives.sdft import worker
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm, SdftSettings

RESPONSE_LENGTHS = [3, 2]
SAMPLED_TOKENS = torch.tensor([0, 3, 6, 2, 5])


def loss_inputs(settings: SdftSettings, *, rollout_log_probs: bool) -> tuple[Namespace, dict]:
    """The worker's arguments and one micro-batch of two samples, as the teacher pass leaves it."""
    student, teacher_rows = student_and_teacher_rows(seed=7)
    args = Namespace(score_centering=False, calculate_per_token_loss=False, log_probs_chunk_size=2)
    SdftAlgorithm().apply_driver_options(args, settings)
    batch = {
        "total_lengths": [length + 1 for length in RESPONSE_LENGTHS],
        "response_lengths": RESPONSE_LENGTHS,
        "unconcat_tokens": [
            torch.cat([torch.tensor([0]), tokens]) for tokens in SAMPLED_TOKENS.split(RESPONSE_LENGTHS)
        ],
        "loss_masks": [torch.tensor([1.0, 0.0, 1.0]), torch.ones(2)],
        "distill_sample_weights": [1.0, 1.0],
        "distill_teacher_log_probs": [rows.to(torch.float16) for rows in teacher_rows.split(RESPONSE_LENGTHS)],
    }
    if rollout_log_probs:
        # The old-policy log-probabilities that the actor computes with the weights of the job's start.
        sampler = torch.log_softmax(student + 0.5 * torch.sin(student), dim=-1)
        batch["log_probs"] = list(sampler.gather(-1, SAMPLED_TOKENS[:, None])[:, 0].split(RESPONSE_LENGTHS))
    return args, batch


def loss_and_gradient(loss_function, args: Namespace, batch: dict) -> tuple:
    """The loss, the metrics and the gradient on the student's logits of one loss function."""
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    logits = student_and_teacher_rows(seed=7)[0].clone().requires_grad_(True)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], None, args.calculate_per_token_loss
    )
    loss, metrics = loss_function(args, batch, logits, reduce)
    loss.backward()
    return loss.detach(), metrics, logits.grad


@pytest.mark.unit
@pytest.mark.parametrize("divergence", ["forward", "reverse", "jsd"])
@pytest.mark.parametrize(
    # The steps after the divergence do not depend on each other, so each row changes several of them.
    ("skip", "cap", "level", "rollout_log_probs"),
    [(0, 2.0, "sequence", True), (0, 1.2, "token", True), (1, 2.0, "sequence", False), (0, 0.0, "sequence", True)],
)
def test_the_written_out_loss_is_the_library_loss(
    monkeypatch: pytest.MonkeyPatch, divergence: str, skip: int, cap: float, level: str, rollout_log_probs: bool
) -> None:
    install_cpu_batch_adapters(monkeypatch)
    settings = SdftSettings(
        divergence=divergence, skip_response_tokens=skip, importance_sampling_cap=cap, importance_sampling_level=level
    )
    args, batch = loss_inputs(settings, rollout_log_probs=rollout_log_probs)
    expected_loss, expected_metrics, expected_gradient = loss_and_gradient(objective.distill_loss, args, batch)

    def no_library_loss(*_arguments):
        raise AssertionError("SDFT's method does not call the library's general loss")

    # The algorithm's hook runs its own steps for these settings and avoids recomputing student log-probs.
    monkeypatch.setattr(worker, "distill_loss", no_library_loss)

    def forbid_log_probs(*_args, **_kwargs):
        raise AssertionError("sdft_loss must reuse sampled_log_probs instead of calling get_log_probs_and_entropy")

    monkeypatch.setattr(
        sys.modules["slime.backends.megatron_utils.loss"], "get_log_probs_and_entropy", forbid_log_probs
    )
    if cap == 0:

        def forbid_sampled(*_args, **_kwargs):
            raise AssertionError("without importance weights, sdft_loss does not read the sampled log-probs")

        monkeypatch.setattr(worker, "full_vocabulary_divergences_with_sampled", forbid_sampled)
    loss, metrics, gradient = loss_and_gradient(worker.sdft_loss, args, batch)

    assert torch.equal(loss, expected_loss)
    assert torch.equal(gradient, expected_gradient)
    assert list(metrics) == list(expected_metrics)
    for name, value in metrics.items():
        assert torch.equal(value, expected_metrics[name]), name
    assert ("distill_is_weight" in metrics) == (cap > 0)
    # The skipped tokens leave a copy of the masks, not the batch's own.
    assert torch.equal(batch["loss_masks"][0], torch.tensor([1.0, 0.0, 1.0]))


@pytest.mark.unit
def test_an_option_outside_the_method_trains_with_the_library_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    install_cpu_batch_adapters(monkeypatch)
    calls = []
    monkeypatch.setattr(worker, "distill_loss", lambda *arguments: calls.append(arguments) or "library loss")

    for outside in (
        SdftSettings(divergence="reverse", top_k=2),
        SdftSettings(teacher="separate", teacher_checkpoint="/models/teacher"),
    ):
        args, batch = loss_inputs(outside, rollout_log_probs=False)
        assert worker.sdft_loss(args, batch, None, None) == "library loss"
    args, batch = loss_inputs(SdftSettings(), rollout_log_probs=False)
    args.score_centering = True
    assert worker.sdft_loss(args, batch, None, None) == "library loss"
    assert len(calls) == 3


VOCAB_SIZE = 7


def teacher_pass_run(monkeypatch: pytest.MonkeyPatch, hook, update_rate: float) -> SimpleNamespace:
    """Two optimizer steps of a fresh worker: the hook, one training step, and the hook again.

    The fake forward pass scales its logits by the model's weight, so the rows show which weights the pass ran on.
    """
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_group=lambda: None,
        get_virtual_pipeline_model_parallel_world_size=lambda: None,
    )
    timed: list[str] = []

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
        collected: dict = {}
        for sample_indices in iterators[0].indices:
            unconcat_tokens = [data["tokens"][index] for index in sample_indices]
            packed = torch.cat(unconcat_tokens).float()
            logits = torch.outer(packed, torch.arange(1, VOCAB_SIZE + 1).float()).sin() * model["w"][0].float()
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
        seq_length=32, max_tokens_per_gpu=6, rollout_temperature=1.0, log_probs_chunk_size=1, score_centering=False
    )
    SdftAlgorithm().apply_driver_options(actor.args, SdftSettings(teacher_update_rate=update_rate))

    def step_batch() -> dict:
        return {
            "teacher_tokens": [torch.tensor([4, 1, 2, 3]), torch.tensor([5, 6, 2]), torch.tensor([1, 3])],
            "response_lengths": [2, 1, 1],
            "loss_masks": [torch.ones(2), torch.ones(1), torch.ones(1)],
        }

    first, second = step_batch(), step_batch()
    hook(actor, first)
    actor.train_step(1.0)
    hook(actor, second)
    return SimpleNamespace(
        first=first["distill_teacher_log_probs"],
        second=second["distill_teacher_log_probs"],
        weights=actor.model["w"].tolist(),
        timed=timed,
    )


@pytest.mark.unit
@pytest.mark.parametrize("update_rate", [0.0, 0.5, 1.0])
def test_the_written_out_teacher_pass_is_the_library_pass(monkeypatch: pytest.MonkeyPatch, update_rate: float) -> None:
    expected = teacher_pass_run(monkeypatch, objective.distill_actor_pre_train, update_rate)

    def no_library_pass(*_arguments):
        raise AssertionError("SDFT's method does not call the library's general hook")

    monkeypatch.setattr(worker, "distill_actor_pre_train", no_library_pass)
    run = teacher_pass_run(monkeypatch, worker.sdft_actor_pre_train, update_rate)

    for rows, expected_rows in zip(run.first + run.second, expected.first + expected.second, strict=True):
        assert torch.equal(rows, expected_rows)
    assert [rows.shape for rows in run.first] == [(2, VOCAB_SIZE), (1, VOCAB_SIZE), (1, VOCAB_SIZE)]
    assert run.timed == expected.timed == ["distill_teacher", "distill_teacher"]
    # After each pass the model holds the trained weights again.
    assert run.weights == expected.weights == [2.0, 2.0, 2.0]
    # The self-teacher: a rate of 0 keeps the weights of the start, and a higher rate follows the trained weights.
    same_teacher = all(torch.equal(before, after) for before, after in zip(run.first, run.second, strict=True))
    assert same_teacher == (update_rate == 0.0)


@pytest.mark.unit
def test_an_option_outside_the_method_scores_with_the_library_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(worker, "distill_actor_pre_train", lambda *arguments: calls.append(arguments))
    monkeypatch.setitem(sys.modules, "slime.observability.timer", SimpleNamespace(timer=None))
    args = Namespace(score_centering=False)
    SdftAlgorithm().apply_driver_options(args, SdftSettings(divergence="reverse", top_k=2))
    actor, batch = SimpleNamespace(args=args), {"teacher_tokens": [torch.tensor([1, 2])]}

    worker.sdft_actor_pre_train(actor, batch)

    assert calls == [(actor, batch)]


@pytest.mark.unit
def test_a_worker_resolves_the_two_functions_that_the_class_names() -> None:
    # A worker gets the algorithm's reference on its arguments, and imports the functions that the class names.
    args = Namespace(loss_family="sdft", loss_family_ref=BUILTIN_LOSS_FAMILIES["sdft"])

    resolve_objective_paths(args)

    assert args.custom_loss_function_path == "reef.train.slime_backend.objectives.sdft.worker.sdft_loss"
    assert (
        args.reef_actor_pre_train_hook_path == "reef.train.slime_backend.objectives.sdft.worker.sdft_actor_pre_train"
    )
