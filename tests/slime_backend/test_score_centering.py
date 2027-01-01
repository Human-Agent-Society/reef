"""Score centering's contract around a family's loss: settings, driver checks, payload columns, bridge check, wrapper."""

from __future__ import annotations

import argparse
import math
from itertools import product

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.base import PolicyGradientWeight
from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings
from reef.train.slime_backend.objectives.score_centering import (
    ROLLOUT_KEYS,
    TOPK_INDICES_KEY,
    TOPK_LOG_PROBS_KEY,
    ScoreCentering,
    sampler_topk_columns,
    settings_from_args,
)
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.step_scheduling import StepScheduling
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.slime_launch import sao_args
from tests.support.trajectories import policy_trajectory


def driver_args(**overrides: object) -> SlimeArguments:
    return SlimeArguments(**vars(sao_args(**overrides)))


def log_probs_fixture(*probabilities: float) -> list[float]:
    return [math.log(value) for value in probabilities]


@pytest.mark.property
def test_policy_gradient_weight_validates_finite_truncation_and_mask_intervals() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        PolicyGradientWeight("ppo")
    bounds = (-1.0, 0.0, 0.5, 1.0, 2.0, math.inf, math.nan)
    for upper in bounds:
        if 0 < upper < math.inf:
            assert PolicyGradientWeight("truncated", upper=upper).upper == upper
        else:
            with pytest.raises(ValueError, match="finite cap"):
                PolicyGradientWeight("truncated", upper=upper)
    for lower, upper in product(bounds, repeat=2):
        if 0 <= lower < upper < math.inf:
            weight = PolicyGradientWeight("masked", lower, upper)
            assert (weight.lower, weight.upper) == (lower, upper)
        else:
            with pytest.raises(ValueError, match="0 <= lower < upper"):
                PolicyGradientWeight("masked", lower, upper)


@pytest.mark.property
@pytest.mark.parametrize(
    ("field", "value"), [("top_k", 0), ("top_k", True), ("min_tail_mass", 0.0), ("min_tail_mass", 1.0)]
)
def test_settings_reject_invalid_values(field: str, value: object) -> None:
    args = argparse.Namespace(score_centering=False, score_centering_top_k=32, score_centering_min_tail_mass=1e-6)
    setattr(args, f"score_centering_{field}", value)
    assert settings_from_args(args) is None
    args.score_centering = True
    with pytest.raises(ValueError, match="score centering"):
        settings_from_args(args)


@pytest.mark.integration
def test_centering_flags_control_the_entire_sao_wire_contract() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.reef_adapters.slime_arguments import (
        add_reef_slime_arguments,
        configure_reef_loss_args,
    )

    parser = argparse.ArgumentParser()
    # Slime's own parser registers the top-K.
    parser.add_argument("--score-centering-top-k", type=int, default=128)
    add_reef_slime_arguments(parser)
    for enabled, width in product((False, True), (None, 1, 32)):
        flags = ["--score-centering"] if enabled else []
        if width:
            flags += ["--score-centering-top-k", str(width)]
        args = driver_args(**vars(parser.parse_args(flags)))
        expected = ScoreCentering(top_k=width or 128, min_tail_mass=1e-6) if enabled else None
        assert settings_from_args(args) == expected
        configure_reef_loss_args(args)
        fields = {"action_masks": "int"}
        if enabled:
            fields.update({TOPK_INDICES_KEY: "long", TOPK_LOG_PROBS_KEY: "float32"})
        assert args.custom_rollout_data_keys == args.reef_external_batch_keys == tuple(fields)
        assert args.reef_rollout_tensor_dtypes == fields
        assert set(ROLLOUT_KEYS).intersection(args.reef_rollout_log_skip_keys) == set(fields) - {"action_masks"}


@pytest.mark.property
def test_driver_reports_exactly_the_switches_that_change_the_policy_gradient() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    flags = ("use_tis", "get_mismatch_metrics", "use_opsm", "custom_pg_loss_reducer_function_path")
    for values in product((False, True), (False, True), (False, True), (None, "my.reducer")):
        options = dict(zip(flags, values, strict=True))
        active = ["--" + key.replace("_", "-") for key, value in options.items() if value]
        args = driver_args(**options)
        if active:
            with pytest.raises(RuntimeError) as caught:
                configure_reef_loss_args(args)
            assert f"cannot be combined with {', '.join(active)}:" in str(caught.value)
            args.score_centering = False
        configure_reef_loss_args(args)
        assert args.custom_rollout_data_keys is not None
        assert (TOPK_INDICES_KEY in args.custom_rollout_data_keys) is (not active)

    for family in ("pg", "tttd"):
        with pytest.raises(RuntimeError, match="does not declare the weight of its policy-gradient loss"):
            configure_reef_loss_args(driver_args(loss_family=family, kl_coef=0.1))
    for size in (2, 4):
        with pytest.raises(RuntimeError, match="context-parallel-size 1"):
            configure_reef_loss_args(driver_args(context_parallel_size=size))


@pytest.mark.property
@pytest.mark.parametrize("family", ["sdft", "sdpo"])
def test_distillation_ships_centered_heads_exactly_for_sampled_reverse_kl(family: str) -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    spec = resolve_loss_family(SLIME_ALGORITHMS.get(family, family))
    assert spec.advantages == "forbidden" and spec.settings_type is not None
    for divergence, k, distribution, cap, level in product(
        ("forward", "reverse", "jsd"), (0, 32), ("renormalized", "tail"), (0.0, 1.2), ("token", "sequence")
    ):
        args = driver_args(loss_family=family)
        settings = spec.settings_type(
            divergence=divergence,
            top_k=k,
            top_k_distribution=distribution,
            importance_sampling_cap=cap,
            importance_sampling_level=level,
        )
        spec.apply_driver_options(args, settings)
        sampled = bool(k) and divergence == "reverse" and distribution == "renormalized"
        supported = sampled and (cap == 0 or level == "token")
        if not supported:
            with pytest.raises(RuntimeError, match="score centering for distillation requires"):
                configure_reef_loss_args(args)
            args.score_centering = False
        configure_reef_loss_args(args)
        for channels in (args.reef_external_batch_keys, args.custom_rollout_data_keys):
            assert channels is not None
            assert set(ROLLOUT_KEYS).intersection(channels) == (set(ROLLOUT_KEYS) if supported else set())
        if supported:
            expected = PolicyGradientWeight("none") if cap == 0 else PolicyGradientWeight("truncated", upper=cap)
            assert spec.policy_gradient_weight(args) == expected
            assert "distill_teacher_sampled_log_probs" in args.reef_external_batch_keys


@pytest.mark.property
def test_disabled_importance_sampling_does_not_require_token_level() -> None:
    for level, cap in product(("sequence", "token"), (0.0, 0.25, 2.0)):
        settings = DistillAlgorithmSettings(
            divergence="reverse", top_k=32, importance_sampling_cap=cap, importance_sampling_level=level
        )
        if cap == 0:
            assert settings.score_centering_weight == PolicyGradientWeight("none")
        elif level == "token":
            assert settings.score_centering_weight == PolicyGradientWeight("truncated", upper=cap)
        else:
            with pytest.raises(RuntimeError, match="importance-sampling-level=token"):
                _ = settings.score_centering_weight


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(2, 8), st.integers(1, 4), st.integers(1, 4))
@example(2, 2, 2)
@example(2, 1, 3)
def test_scheduled_rows_keep_their_own_heads_through_bridge_validation(count, epochs, width):
    samples = []
    heads = []
    for i in range(count):
        indices = [3, 10 + i, 20 + i, 30 + i][:width]
        values = [-0.5, -2.0 - i, -3.0 - i, -4.0 - i][:width]
        samples.append(
            policy_trajectory(
                f"i{i}", [1, 2, 3], [1], [-0.5], 0.0, "v0", topk_indices=[indices], topk_log_probs=[values]
            )
        )
        heads.append((indices, values))
    assert sampler_topk_columns(samples, [1, 0, 1]) == {
        TOPK_INDICES_KEY: [[heads[i][0]] for i in (1, 0, 1)],
        TOPK_LOG_PROBS_KEY: [[heads[i][1]] for i in (1, 0, 1)],
    }
    batch = JobData("batch", tuple(samples))
    step = prepare_slime_job(
        batch, SLIME_ALGORITHMS["sao"], {}, StepScheduling(epochs=epochs), step_size=1, sampler_topk=True
    )
    payload = step.payload
    assert payload is not None
    rows = [int(row[0][1:]) for row in payload["samples"]]
    assert sorted(rows) == sorted(list(range(count)) * epochs)
    data = {"tokens": [[1, 2, 3] for _ in rows], "loss_masks": [[1] for _ in rows]}
    recorded = [[-0.5] for _ in rows]
    recorded[-1] = [-0.25]
    with pytest.raises(ValueError, match=f"sample {len(rows) - 1} position 0 .*not aligned"):
        attached(width, {**data, "rollout_log_probs": recorded}, payload)
    recorded[-1] = [-0.5]
    for inputs in (data, {**data, "rollout_log_probs": recorded}):
        result = attached(width, inputs, payload)
        for i, j in enumerate(rows):
            assert result[TOPK_INDICES_KEY][i].tolist() == [heads[j][0]]
            assert result[TOPK_LOG_PROBS_KEY][i][0].tolist() == pytest.approx(heads[j][1])
    for key in ROLLOUT_KEYS:
        with pytest.raises(ValueError, match=f"needs {key} with one entry per sample"):
            attached(width, data, {k: v for k, v in payload.items() if k != key})
    plain = prepare_slime_job(batch, SLIME_ALGORITHMS["sao"], {}, StepScheduling(), step_size=1)
    assert plain.payload is not None and not set(ROLLOUT_KEYS).intersection(plain.payload)


def wire_data(
    *,
    loss_mask: list[int] | None = None,
    indices: object = None,
    log_probs: object = None,
    rollout_log_probs: bool = True,
) -> tuple[dict, dict]:
    """Rollout data for one sample (prompt [1, 2], response [5, 6]) and a payload with its top-3 columns."""
    data: dict = {"tokens": [[1, 2, 5, 6]], "loss_masks": [loss_mask if loss_mask is not None else [1, 1]]}
    if rollout_log_probs:
        data["rollout_log_probs"] = [log_probs_fixture(0.5, 0.3)]
    payload = {
        TOPK_INDICES_KEY: [indices if indices is not None else [[5, 7, 8], [9, 6, 3]]],
        TOPK_LOG_PROBS_KEY: [
            (
                log_probs
                if log_probs is not None
                else [log_probs_fixture(0.5, 0.2, 0.1), log_probs_fixture(0.4, 0.3, 0.2)]
            )
        ],
    }
    return data, payload


def attached(top_k: int, data: dict, payload: dict) -> dict:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.score_centering.heads import attach_sampler_heads

    attach_sampler_heads(data, payload, ScoreCentering(top_k=top_k))
    return data


@pytest.mark.property
def test_bridge_keeps_the_first_top_k_entries_and_pads_untrained_positions():
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.score_centering.heads import PADDING_LOG_PROB

    for top_k, mask in product(range(1, 4), product((0, 1), repeat=2)):
        data, payload = wire_data(loss_mask=list(mask))
        result = attached(top_k, data, payload)
        for position, active in enumerate(mask):
            ids = payload[TOPK_INDICES_KEY][0][position][:top_k] if active else [0] * top_k
            logs = payload[TOPK_LOG_PROBS_KEY][0][position][:top_k] if active else [PADDING_LOG_PROB] * top_k
            assert result[TOPK_INDICES_KEY][0][position].tolist() == ids
            assert result[TOPK_LOG_PROBS_KEY][0][position].tolist() == pytest.approx(logs)


@pytest.mark.property
def test_sampler_head_validation_is_local_to_trained_tokens_and_kept_columns() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.score_centering.heads import PADDING_LOG_PROB

    for key, count in product(ROLLOUT_KEYS, (0, 1, 3)):
        data, payload = wire_data()
        payload[key][0] = (payload[key][0] * 2)[:count]
        error = f"{count} rows for a 2-token response" if count else "carries no sampler top-k"
        with pytest.raises(ValueError, match=error):
            attached(3, data, payload)

    # A corrupt entry only matters if it lies inside the requested prefix of a trained row.
    defects = (
        (TOPK_INDICES_KEY, -1, "non-negative"),
        (TOPK_INDICES_KEY, 1.5, "non-negative integers"),
        (TOPK_LOG_PROBS_KEY, "x", "must hold numbers"),
        (TOPK_LOG_PROBS_KEY, math.nan, "finite log-probabilities"),
        (TOPK_LOG_PROBS_KEY, 0.0, "more than one"),
    )
    for position, mask, width in product(range(2), product((0, 1), repeat=2), range(1, 5)):
        active = mask[position]
        data, payload = wire_data(loss_mask=list(mask))
        ids = payload[TOPK_INDICES_KEY][0][position]
        # Make both rows valid at every width used for the mutation below.
        for row in range(2):
            payload[TOPK_INDICES_KEY][0][row].append(11)
            payload[TOPK_LOG_PROBS_KEY][0][row].append(math.log(0.01))
        mutations = (*defects, (TOPK_INDICES_KEY, ids[0], "distinct"))
        for key, bad_value, message in mutations:
            head = payload[key][0][position]
            original = head[2]
            head[2] = bad_value
            if active and width >= 3:
                with pytest.raises(ValueError, match=message) as exc:
                    attached(width, data, payload)
                if message == "distinct":
                    assert f"position {position}" in str(exc.value)
            else:
                result = attached(width, data, payload)
                assert result[TOPK_LOG_PROBS_KEY][0][position].tolist() == pytest.approx(
                    payload[TOPK_LOG_PROBS_KEY][0][position][:width] if active else [PADDING_LOG_PROB] * width
                )
            head[2] = original

        # A sampled token must agree only when it occurs in the retained head.
        payload[TOPK_LOG_PROBS_KEY][0][position][position] = math.log(0.2)
        if active and width > position:
            with pytest.raises(ValueError, match="not aligned"):
                attached(width, data, payload)
        else:
            attached(width, data, payload)

    with pytest.raises(ValueError, match="fewer than top_k=4"):
        attached(4, *wire_data())


@pytest.mark.integration
def test_the_term_is_added_to_the_family_loss_and_reported(monkeypatch):
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.score_centering import term
    from tests.support.distill_cpu import install_cpu_batch_adapters

    install_cpu_batch_adapters(monkeypatch)
    args = driver_args(score_centering_top_k=3)
    logits = torch.zeros((1, 3), requires_grad=True)
    batch = {
        "unconcat_tokens": [torch.tensor([0, 1])],
        "total_lengths": [2],
        "response_lengths": [1],
        "advantages": [torch.tensor([3.0])],
        TOPK_INDICES_KEY: [torch.tensor([[0, 1, 2]])],
        TOPK_LOG_PROBS_KEY: [torch.tensor([[0.1, 0.3, 0.6]]).log()],
    }
    loss, log = term.add_score_centering(
        args, batch, logits, torch.sum, torch.tensor(1.0), {"loss": torch.tensor(1.0), "pg_loss": torch.tensor(1.0)}
    )
    assert log["loss"].item() == pytest.approx(loss.item())
    assert log["pg_loss"].item() == 1.0 and not log["loss"].requires_grad
    assert loss.item() == pytest.approx(1.0 + log["score_centering_term"].item())
    # Against a uniform trainer only token 1 lies inside the SAO ratio interval (0.8, 1.28).
    # Its coefficient is advantage * p = 1, so the gradient is its unweighted score vector.
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-1 / 3, 2 / 3, -1 / 3]]))
    with pytest.raises(RuntimeError, match="declares no policy-gradient weight"):
        term.add_score_centering(driver_args(loss_family="tttd"), {}, None, None, torch.tensor(1.0), {})
