"""CPU checks for Slime workers and distributed reductions."""

import importlib.util
import statistics
import sys
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.execution.executor.base import Executor
from reef.execution.executor.ray import RayExecutor
from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm, OpdSettings
from reef.train.slime_backend.objectives.opsd.worker import anchor_checkpoint
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.megatron.hf_export import rekey_backup_to_vp_stages
from reef.train.slime_backend.reef_adapters.train_groups import SlimeTrainGroup, merge_rank_metrics
from reef.train.slime_backend.reef_adapters.worker_hooks import finalize_critic_metrics


# Fixes: 9c76fea4e
@pytest.mark.property
@given(st.integers(1, 200), st.booleans(), st.booleans())
def test_opsd_anchor_is_independent_of_the_workers_latest_student(job, named, reference):
    args = Namespace(
        distill_anchor_checkpoint=" /teacher " if named else "",
        ref_load="/first" if reference else None,
        hf_checkpoint=f"/jobs/{job}/model",
    )
    assert anchor_checkpoint(args) == ("/teacher" if named else "/first" if reference else args.hf_checkpoint)
    args.hf_checkpoint = None
    assert anchor_checkpoint(args) == ("/teacher" if named else "/first" if reference else "")
    args.distill_anchor_checkpoint = " \t "
    assert anchor_checkpoint(args) == ("/first" if reference else "")


# Fixes: 7cab7dc0e
@pytest.mark.property
@settings(deadline=None, max_examples=15)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.integers(1, 1000))
@example([True, False, True], 10)
def test_only_jobs_with_a_student_model_compare_tokenizers(matches, token):
    algorithm = OpdAlgorithm()
    args = Namespace(
        num_steps_per_rollout=1,
        calculate_per_token_loss=False,
        rollout_temperature=1.0,
        hf_checkpoint=None,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    algorithm.apply_driver_options(args, OpdSettings(teacher_url="http://teacher", teacher_model_path="/teacher"))
    paths = []

    def tokenizer(path, *, trust_remote_code):
        assert not trust_remote_code
        paths.append(path)
        good = path == "/teacher" or matches[int(path.split("/")[-1])]
        return SimpleNamespace(
            is_fast=True,
            get_vocab=lambda: {"a": token + int(not good)},
            backend_tokenizer=SimpleNamespace(to_str=lambda: '{"decoder":{"type":"ByteLevel"}}'),
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer))
        )
        algorithm.validate_specific_args(args, "deployment")
        assert paths == []
        for index, match in enumerate(matches):
            args.hf_checkpoint = f"/student/{index}"
            if match:
                algorithm.validate_specific_args(args, "job")
            else:
                with pytest.raises(ValueError, match="token-to-ID vocabulary"):
                    algorithm.validate_specific_args(args, "job")
            assert paths[-2:] == [args.hf_checkpoint, "/teacher"]
            args.hf_checkpoint = None
            algorithm.validate_specific_args(args, "deployment")
            assert len(paths) == 2 * (index + 1)


def load_actor(patch, events):
    """Load the adapter in isolation. Observe when Megatron would bind the distributed functions."""

    class Megatron:
        def __getattr__(self, name):
            if name == "mpu":
                events.append("bind")
                return object()
            raise AttributeError(name)

    for module, attributes in {
        "slime.utils.reloadable_process_group": SimpleNamespace(
            monkey_patch_torch_dist=lambda: events.append("patch")
        ),
        "megatron.core": Megatron(),
        "megatron.core.tensor_parallel": SimpleNamespace(param_is_not_tensor_parallel_duplicate=object()),
        "slime.backends.megatron_utils.actor": SimpleNamespace(MegatronTrainRayActor=object),
        "slime.observability.timer": SimpleNamespace(Timer=object),
        "torch_memory_saver": SimpleNamespace(torch_memory_saver=object()),
    }.items():
        patch.setitem(sys.modules, module, attributes)
    spec = importlib.util.find_spec("reef.train.slime_backend.reef_adapters.megatron.train_actor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Fixes: f1be98f59, 7f26fd40a
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.integers(0, 10**6), st.booleans(), st.booleans())
def test_actor_initialization_patches_collectives_before_binding_and_teacher_ignores_student_step(step, lora, fails):
    events = []
    with pytest.MonkeyPatch.context() as patch:
        module = load_actor(patch, events)
        assert events == ["patch", "bind"]
        actor = module.ReefMegatronTrainRayActor()
        actor.args = Namespace(ckpt_step=step)
        actor.model = object()
        module.megatron_lora_enabled = lambda args: lora
        module.zero_megatron_lora_adapters = lambda model: events.append("clear")

        def load(tag, path):
            events.append((tag, path, actor.args.ckpt_step))
            if fails:
                raise OSError("read failed")

        actor.load_other_checkpoint = load
        if fails:
            with pytest.raises(OSError, match="read failed"):
                actor.load_frozen_checkpoint("teacher", "/teacher")
        else:
            actor.load_frozen_checkpoint("teacher", "/teacher")
        assert events[2:] == (["clear"] if lora else []) + [("teacher", "/teacher", None)]
        assert actor.args.ckpt_step == step
        # Reuse the same actor on a new student step, even after a failed teacher read.
        fails = False
        actor.args.ckpt_step = step + 1
        actor.load_frozen_checkpoint("ref", "/base")
        assert events[-1] == ("ref", "/base", None) and actor.args.ckpt_step == step + 1
        assert events.count("clear") == 2 * int(lora)


# Fixes: 5ab1ae2f2, c8ecfdc3d
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.lists(st.sampled_from(["global", "local", "both", "missing"]), min_size=1, max_size=4),
        min_size=1,
        max_size=4,
    )
)
@example([["global", "both"], ["missing", "local"]])
def test_virtual_stage_rekeying_uses_backup_tensor_identity_and_respects_local_names(plan):
    model, global_weights, backup, expected = [], [], {}, {}
    for stage, chunk in enumerate(plan):
        module = torch.nn.Module()
        model.append(module)
        for i, mode in enumerate(chunk):
            name = f"weight{i}"
            live = torch.nn.Parameter(torch.zeros(1))
            module.register_parameter(name, live)
            key = f"layers.{len(global_weights)}.weight"
            local = f"vp_stages.{stage}.{name}"
            global_weights.append((f"module.{key}", live))
            if mode in ("both", "global"):
                backup[key] = expected[local] = live.detach().clone()
            if mode in ("local", "both"):
                backup[local] = expected[local] = live.detach().clone()

    def enumerate_global(args, chunks):
        assert chunks is model
        return global_weights

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            sys.modules,
            "slime.backends.megatron_utils.misc_utils",
            SimpleNamespace(strip_param_name_prefix=lambda name: name.removeprefix("module.")),
        )
        patch.setitem(
            sys.modules,
            "slime.backends.megatron_utils.update_weight.common",
            SimpleNamespace(named_params_and_buffers=enumerate_global),
        )
        # A caller can include unrelated local keys in either insertion order.
        backup["vp_stages.0.extra"] = expected["vp_stages.0.extra"] = torch.ones(1)
        for source in (backup, dict(reversed(backup.items()))):
            snapshot = dict(source)
            result = rekey_backup_to_vp_stages(Namespace(), model, source)
            assert source == snapshot
            # Feeding already-local output back through conversion is a fixed point.
            repeated = rekey_backup_to_vp_stages(Namespace(), model, result)
            assert repeated.keys() == expected.keys()
            assert all(repeated[key] is tensor for key, tensor in expected.items())
            assert result.keys() == expected.keys()
            assert all(result[key] is tensor for key, tensor in expected.items())
        key, live = global_weights[0]
        global_weights[0] = (key, live.detach().clone())
        with pytest.raises(RuntimeError, match="different tensors"):
            rekey_backup_to_vp_stages(Namespace(), model, backup)


# Fixes: 31e09bedb
@pytest.mark.property
@given(st.lists(st.tuples(st.integers(-12, 12), st.integers(-12, 12)), min_size=1, max_size=24), st.integers(1, 32))
@example([(1, 4), (1, 2)], 2)
def test_global_explained_variance_uses_the_combined_token_distribution(pairs, scale):
    returns, errors = zip(*pairs, strict=True)
    metrics = {
        "count": len(pairs),
        "return_sum": sum(returns),
        "return_square_sum": sum(x * x for x in returns),
        "error_sum": sum(errors),
        "error_square_sum": sum(x * x for x in errors),
    }
    moments = {f"critic/ev_{key}": scale * val for key, val in metrics.items()}
    # A second namespace with constant returns must neither borrow nor overwrite the first one's moments.
    result = finalize_critic_metrics(
        {**moments, "step": scale, **{f"holdout/ev_{key}": int(key == "count") for key in metrics}}
    )
    assert result["step"] == scale and not any("/ev_" in key for key in result)
    assert result["holdout/return_variance"] == result["holdout/explained_variance_valid"] == 0
    assert "holdout/explained_variance" not in result
    assert finalize_critic_metrics(result) == result
    variance = statistics.pvariance(returns)
    assert result["critic/return_variance"] == pytest.approx(variance)
    assert result["critic/explained_variance_valid"] == int(bool(variance))
    if variance:
        assert result["critic/explained_variance"] == pytest.approx(
            1 - statistics.pvariance(errors) / variance, abs=1e-10
        )
    else:
        assert "critic/explained_variance" not in result


# Fixes: c97dd9c7f
@pytest.mark.property
@given(
    st.lists(
        st.dictionaries(st.sampled_from(["loss", "step", "gradient"]), st.integers(), max_size=3),
        min_size=1,
        max_size=8,
    ),
    st.integers(),
)
def test_rank_merge_includes_last_pipeline_stage_and_prefers_the_first_reporter(ranks, step):
    ranks[-1]["train/step"] = step
    merged = {}
    for rank in ranks:
        for name, value in rank.items():
            merged.setdefault(name, value)
    snapshot = [rank.copy() for rank in ranks]
    result = merge_rank_metrics(ranks)
    assert result == merged
    result.clear()
    assert ranks == snapshot
    assert merge_rank_metrics([{}, *ranks, {}, *ranks]) == merged
    # Intermediate pipeline stages can pre-reduce independent subgroups without changing precedence.
    for boundary in range(1, len(ranks)):
        groups = [merge_rank_metrics(ranks[:boundary]), merge_rank_metrics(ranks[boundary:])]
        assert merge_rank_metrics(groups) == merged


# Fixes: c6595dae6
@pytest.mark.property
@given(st.integers(1, 100000), st.sampled_from(["actor", "critic"]), st.integers(1, 8))
def test_each_role_uses_the_job_timeout_after_startup(timeout, role, width):
    args = SlimeArguments(reef_train_executor_options={})
    group = SlimeTrainGroup(args, 1, width, None, role=role, executor_backend=RayExecutor, train_timeout_s=timeout)
    executor = Mock()
    executor.collective_rpc.side_effect = [[0] * width, [{}] * width, None, None, None, list(range(width))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Executor, "create", lambda launch: executor)
        group.create()
        group.save_model(width, force_sync=True)
        group.set_rollout_manager(None)
        group.update_weights()
        assert group.export_hf(width) == list(range(width))
        group.check_health()
    executor.collective_rpc.assert_any_call("save_model", args=(width,), kwargs={"force_sync": True}, timeout=timeout)
    executor.collective_rpc.assert_any_call("export_hf", args=(width,), timeout=timeout)
    assert [(call.args[0], call.kwargs["timeout"]) for call in executor.collective_rpc.call_args_list] == [
        ("init", 14400),
        ("parallel_layout", 14400),
        ("save_model", timeout),
        ("set_rollout_manager", timeout),
        ("update_weights", timeout),
        ("export_hf", timeout),
    ]
    executor.check_health.assert_called_once_with(timeout=timeout)
