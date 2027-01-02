"""The driver resolves options once and passes worker-safe arguments to each training rank."""

import os
import subprocess
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.arguments import OPTIONAL_HOST_CACHE_FLAG, slime_arguments
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    loss_family_reference,
    resolve_args_loss_family,
    resolve_loss_family,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import hf_architecture_arguments
from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment
from reef.train.slime_backend.reef_adapters.startup import job_runtime_env, stamp_loss_family_reference
from tests.support.grouped_pg import GROUPED_PG_OBJECTIVE, PG_FAMILY


# Fixes: 540e47c8a
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.from_regex("[a-z]{1,10}", fullmatch=True), st.sampled_from(["./", "~/", "/"]), st.integers(1, 100))
def test_slime_paths_survive_launch_from_a_different_job_directory(name, prefix, rollout):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        patch.chdir(root)
        patch.setenv("HOME", str(root / "home"))
        base = {"./": root, "~/": root / "home", "/": Path("/")}[prefix] / name
        flags = slime_arguments(
            {
                "checkpoints": f"{prefix}{name}",
                "training_backend_options": {
                    "save-hf": "${reef.checkpoints}/hf/{rollout_id}",
                    "save": f"{prefix}{name}/megatron",
                    "eval-prompt-data": [name, f"{prefix}{name}/input.jsonl"],
                    "custom-rm-path": f"recipes.{name}:score",
                },
            }
        )
        parser = ArgumentParser()
        for flag in ("save-hf", "save", "custom-rm-path"):
            parser.add_argument("--" + flag)
        parser.add_argument("--eval-prompt-data", nargs=2)
        job = root / "driver"
        job.mkdir()
        patch.chdir(job)
        assert [flag.format(rollout_id=rollout) for flag in flags] == [
            f"--save-hf={base}/hf/{rollout}",
            f"--save={base}/megatron",
            "--eval-prompt-data",
            name,
            str(base / "input.jsonl"),
            f"--custom-rm-path=recipes.{name}:score",
            OPTIONAL_HOST_CACHE_FLAG,
        ]
        parser.add_argument(OPTIONAL_HOST_CACHE_FLAG, action="store_true")
        parsed = parser.parse_args(flags)
        assert Path(parsed.save_hf.format(rollout_id=rollout)).parent.parent == Path(parsed.save).parent == base
        assert Path(parsed.eval_prompt_data[1]).parent == base and parsed.eval_prompt_data[0] == name
        assert parsed.custom_rm_path == f"recipes.{name}:score"


# Fixes: 00d40ef2e
@pytest.mark.property
@given(st.lists(st.from_regex("/[a-zA-Z0-9_-]{1,12}", fullmatch=True), max_size=6))
def test_worker_environment_preserves_driver_import_search_order(paths):
    value = ":".join(paths)
    env = job_runtime_env({"PYTHONPATH": f" {value} ", "UNRELATED": "x"})["env_vars"]
    assert env.get("PYTHONPATH") == (value or None)
    assert "UNRELATED" not in env
    assert env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1" and env["NCCL_NVLS_ENABLE"] == "0"
    # The job environment is safe to forward across another Ray hop.
    assert job_runtime_env(env)["env_vars"] == env
    custom = {**env, "CUDA_DEVICE_MAX_CONNECTIONS": "4", "NCCL_NVLS_ENABLE": "1"}
    assert job_runtime_env(custom)["env_vars"] == custom


# Fixes: 17f2258ed
@pytest.mark.property
@settings(deadline=None)
@given(st.sampled_from([PG_FAMILY, GROUPED_PG_OBJECTIVE, *BUILTIN_LOSS_FAMILIES]))
def test_a_fresh_worker_imports_the_drivers_exact_algorithm(name):
    algorithm = resolve_loss_family(name)
    args = SlimeArguments(loss_family=algorithm.loss_family)
    stamp_loss_family_reference(args, loss_family_reference(algorithm))
    worker = Namespace(loss_family=args.loss_family, loss_family_ref=args.loss_family_ref)
    assert worker.loss_family_ref == BUILTIN_LOSS_FAMILIES.get(name, name)
    assert type(resolve_args_loss_family(worker)) is type(algorithm)
    script = """
import sys
from argparse import Namespace
from reef.train.slime_backend.objectives.loss_families import resolve_args_loss_family
worker = Namespace(loss_family=sys.argv[1], loss_family_ref=sys.argv[2])
algorithm = resolve_args_loss_family(worker)
print(type(algorithm).__module__, type(algorithm).__qualname__, algorithm.loss_type)
"""
    search = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH")]))
    env = job_runtime_env({"PYTHONPATH": search})["env_vars"]
    with TemporaryDirectory() as cwd:
        process = subprocess.run(
            [sys.executable, "-c", script, worker.loss_family, worker.loss_family_ref],
            cwd=cwd,
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    assert process.stdout.split() == [type(algorithm).__module__, type(algorithm).__qualname__, algorithm.loss_type]


# Fixes: 3864baa58
@pytest.mark.property
@given(
    st.booleans(),
    st.booleans(),
    st.booleans(),
    st.booleans(),
    st.one_of(st.none(), st.booleans()),
    st.sampled_from(["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "SLIME_ENABLE_EXPANDABLE_SEGMENTS"]),
)
@example(True, True, False, True, None, "PYTORCH_CUDA_ALLOC_CONF")
@example(True, False, True, False, True, "PYTORCH_ALLOC_CONF")
def test_only_an_offloaded_buffer_without_a_backup_forbids_expandable_segments(
    offload, grad, param, env, override, name
):
    def setting(enabled):
        if name.startswith("SLIME"):
            return str(int(enabled))
        return f"roundup_power2_divisions:[64:8,256:4], expandable_segments : {enabled}"

    args = SlimeArguments(
        offload_train=offload,
        disable_grad_buffers_cpu_backup=grad,
        disable_param_buffers_cpu_backup=param,
        train_env_vars={} if override is None else {name: setting(override)},
    )
    environment = {name: setting(env)}
    if offload and (grad or param) and (env if override is None else override):
        with pytest.raises(ValueError, match=f"cannot use expandable segments .*{name}="):
            validate_training_worker_environment(args, environment)
    else:
        validate_training_worker_environment(args, environment)
    # A corrected trainer must be admitted without requiring a change in the inherited environment.
    args.train_env_vars = {name: setting(False)}
    validate_training_worker_environment(args, environment)
    assert environment == {name: setting(env)}
    # Re-enable the setting after a successful validation to catch stale environment caches.
    args.train_env_vars = {name: setting(True)}
    if offload and (grad or param):
        with pytest.raises(ValueError, match="in --train-env-vars"):
            validate_training_worker_environment(args, environment)
    else:
        validate_training_worker_environment(args, environment)


rate = st.one_of(st.none(), st.integers(0, 99))


# Fixes: dd7827972
@pytest.mark.property
@given(rate, rate, rate, rate, st.booleans())
@example(None, None, None, None, False)
@example(None, None, None, None, True)
@example(5, 25, 20, 30, True)
def test_megatron_dropout_defaults_to_zero_and_cli_overrides_model(
    attention, hidden, cli_attention, cli_hidden, separate
):
    config = Namespace(
        num_hidden_layers=28,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=8,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        tie_word_embeddings=False,
    )
    options = []
    expected = []
    for name, model, cli in (("attention", attention, cli_attention), ("hidden", hidden, cli_hidden)):
        if model is not None or separate:
            setattr(config, f"{name}_dropout", None if model is None else model / 100)
        flag = f"--{name}-dropout"
        if cli is not None:
            options.extend([flag, str(cli / 100)] if separate else [f"{flag}={cli / 100}"])
        expected.append((cli if cli is not None else model or 0) / 100)
    flags = hf_architecture_arguments(options, config)
    assert flags[: len(options)] == options
    assert hf_architecture_arguments(flags, config) == flags
    for name, value in zip(("attention", "hidden"), expected, strict=True):
        key = f"--{name}-dropout"
        assert [
            float(item.split("=")[1] if "=" in item else flags[i + 1])
            for i, item in enumerate(flags)
            if item.split("=")[0] == key
        ] == [value]
    # Adding a conflicting Hugging Face default cannot supersede the finalized launch flags.
    config.attention_dropout, config.hidden_dropout = 0.99, 0.98
    assert hf_architecture_arguments(flags, config) == flags
    parser = ArgumentParser()
    parser.add_argument("--attention-dropout", type=float)
    parser.add_argument("--hidden-dropout", type=float)
    worker, _ = parser.parse_known_args(flags)
    assert [worker.attention_dropout, worker.hidden_dropout] == expected
