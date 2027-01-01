"""The ``sdpo`` algorithm: its jobs, the backend wire contract and its settings.

Torch/ray free like ``test_sdft_pipeline.py``; the kernels are pinned in ``test_sdpo_parity.py``. The recipe's script
makes the samples of a job, with each teacher request and weight (``tests/recipes/sdpo``).
"""

from __future__ import annotations

from argparse import Namespace

import pytest

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.distill.algorithm import settings_from_args
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm, SdpoSettings
from tests.support.trajectories import recorded_trajectory

#: The built-in name of the SDPO algorithm on Slime: each job's objective, and the workers' loss family.
SDPO = "sdpo"


@pytest.mark.integration
def test_algorithm_trains_every_step_and_refuses_a_job_without_samples() -> None:
    algorithm = resolve_objective(SDPO)
    call = {
        "messages": [{"role": "user", "content": "What is the boiling point of water?"}],
        "response": {"choices": [{"message": {"role": "assistant", "content": "100 degrees"}}]},
    }
    batch = JobData("science:data:1", tuple(recorded_trajectory(name, call, 1.0) for name in ("i0", "i1")))

    signal = algorithm.prepare_job(batch, {"steps": 2})

    assert (signal.action, signal.next_algorithm_state, signal.advantages) == ("train", {"steps": 3}, None)
    assert signal.metrics == {"steps": 3, "samples": 2}
    with pytest.raises(ValueError, match="SDPO requires a complete sampling step"):
        algorithm.prepare_job(JobData("science:data:2"), signal.next_algorithm_state)
    for width in (1, 3, 5):
        followup = JobData(
            f"science:data:{width + 2}", tuple(recorded_trajectory(f"r{i}", call, 1.0) for i in range(width))
        )
        old = signal.next_algorithm_state
        signal = algorithm.prepare_job(followup, old)
        assert signal.next_algorithm_state == {"steps": old["steps"] + 1}
        assert signal.metrics["samples"] == width and signal.advantages is None


@pytest.mark.unit
def test_sdpo_settings_roundtrip_and_training_requirements() -> None:
    family = SdpoAlgorithm()
    settings, remaining = family.parse_driver_options(["--sdpo-top-k=20", "--lr=1e-5"])
    args = Namespace(
        num_steps_per_rollout=1, calculate_per_token_loss=False, attention_dropout=0.0, hidden_dropout=0.0
    )
    family.apply_driver_options(args, settings)
    assert remaining == ["--lr=1e-5"]
    actual = settings_from_args(args)
    assert (actual.top_k, actual.top_k_source, actual.top_k_distribution) == (20, "student", "tail")
    assert actual.importance_sampling_level == "token"
    family.validate_specific_args(args, "test")
    # The base refuses dropout while the student selects the support; the family refuses Slime's per-token mean.
    with pytest.raises(RuntimeError, match="dropout"):
        family.validate_specific_args(Namespace(**{**vars(args), "hidden_dropout": 0.1}), "test")
    args.calculate_per_token_loss = True
    with pytest.raises(RuntimeError, match="calculate-per-token-loss"):
        family.validate_specific_args(args, "test")
    assert SdpoSettings().teacher_update_rate == 0.05
    assert family.rollout_data_keys == (
        "teacher_tokens",
        "distill_sample_weights",
        "distill_sampler_present",
        "distill_sampler_log_probs",
        "distill_teacher_topk_ids",
        "distill_teacher_topk_log_probs",
        "distill_teacher_sampled_log_probs",
    )
