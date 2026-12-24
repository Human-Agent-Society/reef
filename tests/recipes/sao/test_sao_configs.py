"""Validate every shipped Slime deployment YAML against the real parsers.

The SAO migration (commit 55e551d) removed ``--advantage-estimator=sao`` from
Slime's argparse choices while the SAO config still passed it — the deployment
could not boot, and nothing in CI noticed because no test ever
re-parsed a cookbook YAML's flags. These tests close that hole: for each Slime
deployment they build the Slime arguments exactly as ``reef serve`` and the
Reef server do (``SlimeDeployment.runtime_config`` and ``slime_arguments``),
strip the retention and loss-family options exactly as
``start_slime_runner`` does, and then feed the remaining flags to the
actual Slime argparse surface plus the recipe's ``validate_backend_args`` and
``validate_slime_args``.

Level of validation achieved on CPU (no Megatron, no sglang installed):

* Every Slime-owned flag is parsed by the real parser — a typo, a removed
  flag, an invalid choice, or a bad value fails here.
* Reef-level flags (``--reef-checkpoint-*``, ``--sao-*``) are parsed by the
  real retention and loss-family parsers.
* The recipe's backend contract (``validate_backend_args``) and the component
  preflight (``validate_slime_args``) run on the parsed namespace, with the
  handful of ``slime_validate_args`` derivations they depend on simulated
  inline (each one cites the arguments.py logic it mirrors).
* Megatron-native flags cannot be parsed without a GPU image; they are checked
  **by name** against an explicit allowlist, so an unknown or misspelled flag
  still fails while values of allowlisted Megatron flags go unvalidated.
* ``--sglang-*`` flags are generated from sglang's ServerArgs at runtime and
  are stripped by prefix, unvalidated — the same convention slime itself uses
  to route them.

Slime's parser transitively imports torch (megatron_utils.lora), so the parse
checks skip where torch or Slime is not installed; CI installs both. The
discovery and deployment checks need neither, and run everywhere: a new example
fails here until its deployment is in the expected set and its variables are in
``_CONFIG_ENV``.

Discovery covers every user-facing deployment under ``recipes`` and
``tutorials``.  A new example that selects ``training.backend: slime`` is
therefore part of this contract automatically. A deployment file holds no
recipe: each example's recipe is in the recipe file beside it
(``recipe_file_of``), which the checks mount as a scenario mounts it. The example
of a recipe directory has no recipe file: the checks mount the job parameters of
its rounds instead (``recipe_file_for``).
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import re
import sys
import tempfile
import types
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from tests.support.config_helpers import load_deployment, mounted_deployment, recipe_file_of

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOTS = (REPO_ROOT / "recipes", REPO_ROOT / "tutorials")


def _iter_config_files() -> list[Path]:
    # Running an example materializes runtime YAML under its ignored work/.
    # Those are local deployment state, not shipped configuration contracts.
    return [
        path
        for root in CONFIG_ROOTS
        if root.is_dir()
        for path in root.rglob("*.yaml")
        if "work" not in path.relative_to(root).parts
    ]


def _discover_training_configs() -> list[Path]:
    configs = []
    for path in _iter_config_files():
        config = yaml.safe_load(path.read_text())
        training = config.get("training", {}) if isinstance(config, dict) else {}
        if isinstance(training, dict) and training.get("backend") == "slime":
            configs.append(path)
    return sorted(configs)


TRAINING_CONFIGS = _discover_training_configs()


def _discover_example_deployments() -> list[Path]:
    deployments: list[Path] = []
    for path in _iter_config_files():
        text = path.read_text()
        if re.search(r"(?m)^reef:", text):
            deployments.append(path)
    return sorted(deployments)


EXAMPLE_DEPLOYMENTS = _discover_example_deployments()


#: The recipe directory of each tutorial deployment that runs one.
TUTORIAL_RECIPES = {"tutorials/tinker/serve.yaml": REPO_ROOT / "recipes" / "tttd" / "recipe"}
#: The recipe files that ``recipe_file_for`` writes; they last as long as the test process.
RECIPE_FILES = tempfile.TemporaryDirectory(prefix="reef-config-test-recipes-")


def recipe_file_for(config_path: Path) -> Path:
    """The recipe file that the checks mount on the example deployment ``config_path``.

    It is the recipe file beside the deployment (``recipe_file_of``), also when that file does not exist. A
    deployment below a recipe directory (``recipe.yml``) runs that directory with ``reef recipe run``, and has no
    recipe file: each round trains with the objective of ``permissions.objectives`` and the job parameters of the
    run's ``config.job_parameters``, the manifest's config with ``config.json`` beside the deployment over it
    (``config-<name>.json`` for a ``serve-<name>.yaml`` that has its own). So the recipe file is Reef's generic weight
    recipe with these job parameters. A recipe directory with another target trains no weights, so its deployment has
    no recipe file. A tutorial runs the recipe directory that ``TUTORIAL_RECIPES`` names.
    """
    from reef.core.recipe_rounds.manifest import read_recipe_manifest

    beside = recipe_file_of(config_path)
    # A cookbook recipe keeps its recipe directory in recipe/, beside the examples/ of its deployments.
    directory = TUTORIAL_RECIPES.get(_config_id(config_path)) or next(
        (parent / "recipe" for parent in config_path.parents if (parent / "recipe" / "recipe.yml").is_file()), None
    )
    if beside.is_file() or directory is None:
        return beside
    manifest = read_recipe_manifest(directory)
    if manifest.target != "weights":
        return beside
    own_config = config_path.with_name(f"config{config_path.stem.removeprefix('serve')}.json")
    run_config = own_config if own_config.is_file() else config_path.with_name("config.json")
    config = {**manifest.config, **(json.loads(run_config.read_text()) if run_config.is_file() else {})}
    (objective,) = manifest.permissions.objectives
    recipe = {
        "recipe": {
            "implementation": "reef.plugins.samples:WeightTrainingRecipe",
            "config": {
                "job-parameters": {**config["job_parameters"], "objective": config.get("objective", objective)}
            },
        }
    }
    path = Path(RECIPE_FILES.name) / f"{_config_id(config_path).replace('/', '-')}.recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    return path


def _config_id(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _set_test_endpoints(config: dict) -> None:
    """Simulate endpoint publication after Ray chooses each service's host."""
    endpoints = config.setdefault("endpoints", {})
    for service in config.get("processes", []):
        if service.get("endpoint"):
            endpoints[service["name"]] = service["endpoint"].format(host="127.0.0.1")


def _resolved_strings(config: dict, value):
    """Yield every string after applying the orchestrator's config pass."""
    from reef.core.config import interpolate_config

    if isinstance(value, dict):
        for item in value.values():
            yield from _resolved_strings(config, item)
    elif isinstance(value, list):
        for item in value:
            yield from _resolved_strings(config, item)
    elif isinstance(value, str):
        yield interpolate_config(config, value)


# Megatron-native flags used by the cookbook configs. Slime's parser only knows
# them when Megatron is importable (its extra-args provider extends Megatron's
# parser), so on CPU they surface as parse leftovers and are checked by name.
_MEGATRON_ONLY_FLAGS = frozenset(
    {
        "--accumulate-allreduce-grads-in-fp32",
        "--add-qkv-bias",
        "--adam-beta1",
        "--adam-beta2",
        "--adam-eps",
        "--attention-backend",
        "--attention-dropout",
        "--attention-softmax-in-fp32",
        "--ckpt-fully-parallel-save",
        "--context-parallel-size",
        "--disable-bias-linear",
        "--expert-model-parallel-size",
        "--expert-tensor-parallel-size",
        "--group-query-attention",
        "--hidden-dropout",
        "--lr-decay-iters",
        "--lr-decay-style",
        "--lr-warmup-iters",
        "--min-lr",
        "--moe-aux-loss-coeff",
        "--moe-grouped-gemm",
        "--moe-permute-fusion",
        "--moe-router-dtype",
        "--moe-router-topk",
        "--moe-token-dispatcher-type",
        "--normalization",
        "--no-save-optim",
        "--optimizer",
        "--optimizer-cpu-offload",
        "--optimizer-offload-fraction",
        "--overlap-cpu-optimizer-d2h-h2d",
        "--use-distributed-optimizer",
        "--use-precision-aware-optimizer",
        "--override-opt-param-scheduler",
        "--padded-vocab-size",
        "--vocab-size",
        "--norm-epsilon",
        "--untie-embeddings-and-output-weights",
        "--pipeline-model-parallel-size",
        "--position-embedding-type",
        "--qk-layernorm",
        "--recompute-granularity",
        "--recompute-method",
        "--recompute-num-layers",
        "--rotary-base",
        "--seq-length",
        "--sequence-parallel",
        "--spec",
        "--use-gated-attention",
        "--rotary-percent",
        "--attention-output-gate",
        "--apply-layernorm-1p",
        "--swiglu",
        "--tensor-model-parallel-size",
        "--weight-decay",
    }
)

# Representative values for the parameterized training deployments.  Each
# example's ``run.sh`` normally supplies these before invoking ``reef serve``;
# setting them here makes the generated command testable without a GPU stack.
_CONFIG_ENV = {
    "GUIDANCE_STATE_DIR": "/tmp/reef-config-test/guidance",
    "OPENCLAWRL_HOST_IP": "172.17.0.1",
    "OPENCLAWRL_RUN_DIR": "/tmp/reef-config-test/openclawrl",
    "REEF_AUTOENVSCALING_STATE_DIR": "/tmp/reef-config-test/autoenvscaling",
    "REEF_CONTINUAL_ENVS_STATE_DIR": "/tmp/reef-config-test/continual-envs",
    "REEF_MULTIMODAL_API_KEY": "config-test-key",
    "REEF_SPADE_STATE_DIR": "/tmp/reef-config-test/spade",
    "REEF_TINKER_STATE_DIR": "/tmp/reef-config-test/tinker",
    "REEF_UPSTREAM_API_KEY": "config-test-key",
    "SAO_RECIPE_API_URL": "http://172.17.0.1:28900",
    "REEF_CORAL_STATE_DIR": "/tmp/reef-config-test/coral",
    "GUIDANCE_MODEL_PATH": "/root/models/Qwen3-8B",
    "OPD_MODEL_PATH": "/root/models/Qwen3-8B-Base-SFT",
    "REEF_AUTOENVSCALING_MODEL_PATH": "/root/models/Qwen3.5-9B",
    "REEF_CONTINUAL_ENVS_MODEL_PATH": "/root/models/Qwen3.5-9B",
    "OPD_RECIPE_API_URL": "http://host.docker.internal:8900",
    "OPD_RUN_DIR": "/tmp/reef-opd-config-test",
    "OPD_TEACHER_PATH": "/root/models/Qwen3-32B",
    "PROPOSER_MODEL": "config-test-proposer",
    "PROPOSER_URL": "http://127.0.0.1:8001",
    "REEF_INFERENCE_HOST": "127.0.0.1",
    "REEF_TOKEN": "config-test-token",
    "REEF_MINIMAL_STATE_DIR": "/tmp/reef-config-test/minimal",
    "SDPO_MODEL_PATH": "/root/models/Qwen3-8B",
    "SDPO_RECIPE_API_URL": "http://host.docker.internal:28902",
    "SDPO_RUN_DIR": "/tmp/reef-config-test/sdpo",
    "SDFT_RECIPE_API_URL": "http://172.17.0.1:28902",
    "SDFT_STAGE_DIR": "/tmp/reef-config-test/sdft",
    # Tinker deployments check their API key's variable when they resolve.
    "TINKER_API_KEY": "config-test-key",
    "REEF_UPSTREAM_URL": "http://127.0.0.1:8000/v1",
    "REEFINE_MODEL": "config-test-model",
    "REEF_MODEL": "config-test-model",
    "REEF_SERVICE_URL": "http://10.0.0.7:28900",
    "RUN_DIR": "/tmp/reef-config-test/ceobench",
    "SAO_CKPT_DIR": "/tmp/reef-config-test/sao-checkpoints",
    "SAO_ROLLOUT_GPUS": "8",
    "SAO_TRAIN_NODES": "4",
    "TTTD_CHECKPOINT_INTERVAL": "2",
    "TTTD_CUDA_GRAPH_MAX_BS": "8",
    "TTTD_GLOBAL_BATCH_SIZE": "8",
    "TTTD_GROUPS_PER_STEP": "2",
    "TTTD_INFERENCE_HOST": "127.0.0.1",
    "TTTD_LOAD_PATH": "/tmp/reef-config-test/checkpoints/megatron",
    "TTTD_LORA_ALPHA": "32",
    "TTTD_LORA_RANK": "32",
    "TTTD_LOG_PROBS_CHUNK_SIZE": "512",
    "TTTD_MAX_RESPONSE_LENGTH": "4096",
    "TTTD_MAX_TOKENS_PER_GPU": "8192",
    "TTTD_MODEL_PATH": "/tmp/reef-config-test/model",
    "TTTD_NUM_GPUS": "2",
    "TTTD_NUM_STEPS": "1",
    "TTTD_PHASE1_MAX_TOKENS": "4096",
    "TTTD_RAY_NUM_CPUS": str(min(60, os.cpu_count() or 1)),
    "TTTD_ROLLOUTS_PER_GROUP": "4",
    "TTTD_SEQ_LENGTH": "8192",
    "TTTD_STATE_DIR": "/tmp/reef-config-test/state",
    "TTTD_STEPS": "1",
    "TTTD_TENSOR_PARALLEL_SIZE": "2",
}


# The examples whose docs give the training service PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: the
# AutoEnvScaling and continual-environments READMEs and serve.yaml files, and the docker-compose.yaml of SAO ceobench
# and SDFT skill_stream. The others turn on no expandable segments.
EXPANDABLE_SEGMENTS_EXAMPLES = frozenset(
    {
        "recipes/beta/autoenvscaling/examples/tmax_seeds/serve.yaml",
        "recipes/beta/continual_envs/examples/terminalworld/serve.yaml",
        "recipes/sao/examples/ceobench/serve.yaml",
        "recipes/sdft/examples/skill_stream/serve.yaml",
    }
)


def _install_slime_parser_stubs() -> None:
    """Make ``slime.utils.arguments`` importable without a GPU image.

    Only modules that are genuinely absent are stubbed, and only with the
    symbols the import chain touches at module scope; anything present stays
    real. The slime flag definitions themselves are untouched — that is the
    surface under test.
    """
    stubs: dict[str, dict[str, object]] = {
        "sglang": {},
        "sglang.srt": {},
        "sglang.srt.server_args": {"ServerArgs": type("ServerArgs", (), {})},
        "sglang_router": {},
        "sglang_router.launch_router": {"RouterArgs": type("RouterArgs", (), {})},
        "wandb": {},
    }
    for name, attrs in stubs.items():
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            module = types.ModuleType(name)
            # A bare ModuleType has __spec__ set to None, and these stubs
            # stay in sys.modules after the test that installed them. Later
            # code that asks the import system about the name then fails:
            # importing peft reaches accelerate, which looks up wandb this way.
            module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
            for attr, value in attrs.items():
                setattr(module, attr, value)
            sys.modules[name] = module


def _build_slime_parser() -> argparse.ArgumentParser:
    pytest.importorskip("torch")
    _install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments")
    from slime.utils.arguments import get_slime_extra_args_provider

    from reef.train.slime_backend.reef_adapters.slime_arguments import add_reef_slime_arguments

    parser = argparse.ArgumentParser(allow_abbrev=False, exit_on_error=False)
    get_slime_extra_args_provider()(parser)
    add_reef_slime_arguments(parser)
    return parser


def _slime_tokens(config: dict) -> tuple[list[str], str, str]:
    """The Slime arguments the Reef server builds, the recipe reference, and the name or reference of its loss
    family (``loss_family_reference``)."""
    from reef.config.parsing import recipe_settings_from_mapping, service_config_from_mapping
    from reef.control.recipe.base import job_algorithm_options
    from reef.control.recipe.loading import weight_training_selection
    from reef.control.recipe.registry import recipe_class_for
    from reef.execution.executor.arguments import native_arguments
    from reef.train.slime_backend.arguments import slime_arguments
    from reef.train.slime_backend.launch import TEACHER_URL_ENV, SlimeDeployment, teacher_options
    from reef.train.slime_backend.objectives import resolve_objective
    from reef.train.slime_backend.objectives.loss_families import loss_family_reference

    recipe = config["reef"]["recipe"]
    recipe_type = recipe_class_for(recipe)
    selected = None if recipe_type is None else weight_training_selection(recipe_type, config["reef"])
    assert selected is not None, f"reef.recipe {recipe!r} must train weights"
    weight_type = selected[0]
    settings = service_config_from_mapping(config)
    runtime = SlimeDeployment().component_config(asdict(settings))
    # The example's jobs name the recipe's default objective, with the deployment's job_parameters over it.
    default_parameters = weight_type.configured_parameters(config["reef"].get("job_parameters"), "slime")
    parameters = next(
        default_parameters[kind]
        for kind in ("trajectory", "task")
        if default_parameters.get(kind, {}).get("objective")
    )
    objective = parameters["objective"]
    algorithm = resolve_objective(objective)
    loss_family = algorithm.loss_family
    # As a job's driver does (job_slime_arguments): the deployment's arguments, then the job's training
    # hyperparameters (its options), the family's loss type, and as its flags the algorithm's options, which the
    # recipe puts in each job's parameters, and the teacher's. The teacher's address reaches the
    # Reef server as an environment variable once its service is up.
    environ = {TEACHER_URL_ENV: "http://127.0.0.1:30010"}
    arguments = [*slime_arguments(runtime["settings"]), *native_arguments(parameters.get("options", {}))]
    # A recipe file that names a built-in algorithm gives its options in its job parameters.
    algorithm_options = parameters.get(
        "algorithm_options", job_algorithm_options(recipe_settings_from_mapping(config).algorithm_options)
    )
    options = {**algorithm_options, **teacher_options(runtime["settings"], environ)}
    flags = native_arguments({f"{loss_family}-{name}": value for name, value in options.items()})
    written = any(argument.startswith("--loss-type") for argument in arguments)
    tokens = [*([] if written else [f"--loss-type={algorithm.loss_type}"]), *arguments, *flags]
    return tokens, recipe, loss_family_reference(algorithm)


def _strip_sglang_flags(tokens: list[str]) -> list[str]:
    kept: list[str] = []
    skip_next = False
    for index, token in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if token.startswith("--sglang-"):
            if "=" not in token and index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
                skip_next = True
            continue
        kept.append(token)
    return kept


def _parse_config(config_path: Path):
    """Run one cookbook config through the Slime component's own argument pipeline.

    Returns ``(args, spec, options, recipe)`` with ``args`` parsed by the real
    Slime parser and Megatron-only leftovers verified against the allowlist.
    """
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
    from reef.train.slime_backend.reef_adapters.training_job.storage import retention_options

    with patch.dict(os.environ, _CONFIG_ENV, clear=False):
        config = mounted_deployment(config_path, recipe_file_for(config_path))
    _set_test_endpoints(config)
    tokens, recipe, family = _slime_tokens(config)
    spec = resolve_loss_family(family)

    _, tokens = retention_options(tokens)
    options, tokens = spec.parse_driver_options(tokens)
    tokens = _strip_sglang_flags(tokens)

    parser = _build_slime_parser()
    from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

    # The full parser adds these bootstrap flags before its Slime option provider.
    parser.add_argument("--debug-train-only", action="store_true")
    parser.add_argument("--debug-rollout-only", action="store_true")
    # The distillation base refuses dropout while the student selects the
    # top-K support before the step. Parse the real values on CPU too.
    parser.add_argument("--attention-dropout", type=float, default=0.1)
    parser.add_argument("--hidden-dropout", type=float, default=0.1)
    args, leftover = parser.parse_known_args(tokens, namespace=SlimeArguments())

    index = 0
    while index < len(leftover):
        token = leftover[index]
        flag = token.split("=", 1)[0]
        if flag == "--spec":
            # ``--spec <module> <function>`` names a layer spec (Slime's Qwen3.5
            # plugin); Megatron consumes exactly two values.
            index += 3
            continue
        assert flag.startswith("--") and flag in _MEGATRON_ONLY_FLAGS, (
            f"{config_path.name} passes {token!r}, which neither the Slime parser nor the "
            "Megatron-only allowlist recognizes — a typo or a removed flag"
        )
        if "=" not in token and index + 1 < len(leftover) and not leftover[index + 1].startswith("-"):
            index += 1  # the allowlisted flag's value
        index += 1

    return args, spec, options, recipe


def _apply_validation_derivations(args) -> None:
    """Simulate the ``slime_validate_args`` derivations validation depends on.

    Each line mirrors a specific step in
    public ``slime.utils.arguments.slime_validate_args``; running the
    full function requires Megatron.
    """
    # Fallback recording + symmetric fallback for the upper clip bound.
    args.eps_clip_high_explicit = args.eps_clip_high is not None
    if args.eps_clip_high is None:
        args.eps_clip_high = args.eps_clip
    # ppo implies a critic.
    explicit_critic = args.use_critic
    args.use_critic = args.use_critic or args.advantage_estimator == "ppo"
    # Slime offloads the trainer with --offload, with --colocate unless --no-offload-train, and with a ppo critic,
    # and then turns off the CPU copy of its buffers; finalize_reef_slime_args offloads it with --use-critic unless
    # --no-offload-train, and leaves the copy as it is.
    resident = args.offload_train is False
    if args.offload:
        args.offload_train = args.offload_rollout = True
    if args.offload_train is None:
        args.offload_train = args.colocate
    if args.offload_rollout is None:
        args.offload_rollout = args.colocate
    if args.advantage_estimator == "ppo":
        args.offload_train = True
    args.disable_grad_buffers_cpu_backup = args.disable_param_buffers_cpu_backup = args.offload_train
    if explicit_critic:
        args.offload_train = not resident


@pytest.mark.unit
def test_cookbook_training_configs_are_discovered() -> None:
    paths = {_config_id(path) for path in TRAINING_CONFIGS}
    assert paths >= {
        "recipes/openclawrl/examples/openclawrl/serve.yaml",
        "recipes/sao/examples/imo_answerbench/serve.yaml",
        "recipes/sao/examples/ceobench/serve.yaml",
        "recipes/sdft/examples/skill_stream/serve.yaml",
        "recipes/sdpo/examples/sciknoweval/serve.yaml",
        "recipes/opd/examples/math/serve.yaml",
        "recipes/tttd/examples/tttd/serve.yaml",
        "recipes/tttd/examples/guidance_ttt/serve.yaml",
    }
    assert paths >= EXPANDABLE_SEGMENTS_EXAMPLES


@pytest.mark.unit
def test_user_facing_example_deployments_are_discovered() -> None:
    paths = {_config_id(path) for path in EXAMPLE_DEPLOYMENTS}
    assert paths == {
        "recipes/basic/examples/arithmetic/serve.yaml",
        "recipes/beta/autoenvscaling/examples/tmax_seeds/serve-tinker.yaml",
        "recipes/beta/autoenvscaling/examples/tmax_seeds/serve.yaml",
        "recipes/beta/continual_envs/examples/terminalworld/serve.yaml",
        "recipes/beta/coral/examples/serve.yaml",
        "recipes/beta/spade/examples/tinker/serve.yaml",
        "recipes/basic/examples/arithmetic/serve-sglang.yaml",
        "recipes/minimal/examples/slime/serve.yaml",
        "recipes/minimal/examples/tinker/serve.yaml",
        "recipes/openclawrl/examples/openclawrl/serve.yaml",
        "recipes/tttd/examples/guidance_ttt/serve.yaml",
        "recipes/ace/examples/serve.yaml",
        "recipes/gepa/examples/aime/serve.yaml",
        "recipes/meta_harness/examples/pi/serve.yaml",
        "recipes/beta/reefine/examples/configs/serve-demo.yaml",
        "recipes/beta/reefine/examples/configs/serve.yaml",
        "recipes/reasoning_bank/examples/serve.yaml",
        "tutorials/tinker/serve.yaml",
        "recipes/sao/examples/imo_answerbench/serve.yaml",
        "recipes/sao/examples/imo_answerbench/serve-30b.yaml",
        "recipes/sao/examples/imo_answerbench/serve-30b-multi.yaml",
        "recipes/sao/examples/ceobench/serve.yaml",
        "recipes/sdft/examples/quickstart/serve.yaml",
        "recipes/sdft/examples/skill_stream/serve.yaml",
        "recipes/sdpo/examples/sciknoweval/serve.yaml",
        "recipes/opd/examples/math/serve.yaml",
        "recipes/tttd/examples/tttd/serve.yaml",
        "recipes/tttd/examples/tttd/serve-tinker.yaml",
    }


@pytest.mark.unit
@pytest.mark.parametrize("config_path", EXAMPLE_DEPLOYMENTS, ids=_config_id)
def test_the_variables_of_an_example_deployment_are_in_the_test_environment(config_path: Path) -> None:
    # A variable without a default reads as an empty string, or stops the load, when nobody sets it.
    # The dump has the values of the file and none of its comments. A reference with a dot names a key of the file.
    values = yaml.safe_dump(yaml.safe_load(config_path.read_text()), width=float("inf"), allow_unicode=True)
    required = set(re.findall(r"\$\{(\w+)(?::\?)?\}", values))
    assert required <= set(_CONFIG_ENV), f"add to _CONFIG_ENV: {sorted(required - set(_CONFIG_ENV))}"


@pytest.mark.unit
@pytest.mark.parametrize("config_path", EXAMPLE_DEPLOYMENTS, ids=_config_id)
def test_user_facing_example_deployment_resolves(config_path: Path) -> None:
    from reef.config.parsing import service_config_from_mapping
    from reef.control.recipe.base import WeightTrainingRecipe
    from reef.deploy.execution import validate_processes
    from reef.deploy.scenario_cli import recipe_object
    from reef.deploy.server.serving import inference_handler_factory_for
    from reef.deploy.server.startup_recipes import DeploymentRecipes

    with patch.dict(os.environ, _CONFIG_ENV, clear=False):
        config = load_deployment(config_path)

    _set_test_endpoints(config)
    settings = service_config_from_mapping(config)
    if settings.inference_handler_factory is not None:
        assert callable(inference_handler_factory_for(settings.inference_handler_factory))
    services = validate_processes(config, config_path)
    names = [service.get("name") for service in services]
    assert all(isinstance(name, str) and name for name in names)
    assert len(names) == len(set(names))

    started: set[str] = set()
    for service in services:
        command = service.get("command")
        assert (isinstance(command, str) and command.strip()) or (
            isinstance(command, list)
            and command
            and all(isinstance(argument, str) for argument in command)
            and command[0].strip()
        )
        dependencies = service.get("depends_on") or []
        assert set(dependencies) <= started, f"{service['name']} must follow its dependencies in service order"
        started.add(service["name"])
        for resolved in _resolved_strings(config, service):
            assert "${" not in resolved, f"{config_path} leaves an unresolved service value: {resolved!r}"

    # The deployment file holds no recipe; a deployment that trains weights has a recipe file, or a recipe
    # directory's job parameters (recipe_file_for), which loads with the deployment's settings as a scenario that
    # mounts it loads it.
    assert "recipe" not in config["reef"]
    recipe_file = recipe_file_for(config_path)
    assert recipe_file.is_file() or settings.training_backend is None, f"{config_path} trains with no recipe file"
    if recipe_file.is_file():
        with patch.dict(os.environ, _CONFIG_ENV, clear=False):
            recipe = DeploymentRecipes(settings, os.environ).load(recipe_object(recipe_file))
        assert isinstance(recipe, WeightTrainingRecipe) == (settings.training_backend is not None)


@pytest.mark.unit
def test_tttd_deployment_anchors_git_and_checkpoint_state_to_absolute_root() -> None:
    from reef.config.parsing import service_config_from_mapping

    with patch.dict(os.environ, _CONFIG_ENV, clear=False):
        config = load_deployment(REPO_ROOT / "recipes" / "tttd" / "examples" / "tttd" / "serve.yaml")

    settings = service_config_from_mapping(config)
    state_dir = Path(_CONFIG_ENV["TTTD_STATE_DIR"])
    assert Path(settings.artifact_repository) == state_dir / "artifacts.git"
    assert Path(settings.artifact_work_dir) == state_dir / "artifact-work"
    assert Path(settings.artifact_cache_dir) == state_dir / "artifact-cache"
    assert Path(settings.agent_record_dir) == state_dir / "agent-record"
    assert Path(config["training"]["checkpoint_dir"]) == state_dir / "checkpoints"


@pytest.mark.unit
@pytest.mark.parametrize("config_path", TRAINING_CONFIGS, ids=_config_id)
def test_cookbook_training_config_parses_and_validates(config_path: Path) -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.loss_families import loss_family_reference
    from reef.train.slime_backend.reef_adapters.preflight import (
        validate_slime_args,
        validate_training_worker_environment,
    )
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    args, spec, options, _ = _parse_config(config_path)
    _apply_validation_derivations(args)
    spec.apply_driver_options(args, options)
    # As loss_family_arguments does: the driver stamps the family's reference.
    args.loss_family_ref = loss_family_reference(spec)
    # Match start_slime_runner: family projection can intentionally re-enable
    # the Slime pre-train pass after the YAML's initial --disable flag.
    configure_reef_loss_args(args)

    # Paths are representative placeholders; tokenizer compatibility has its
    # own contract tests and is checked against real models during GPU startup.
    with patch(
        "reef.train.slime_backend.objectives.distill.algorithm.validate_teacher_tokenizer"
    ) as validate_tokenizers:
        spec.validate_backend_args(args)
    # A deployment without a model names no student here: each job's driver checks the tokenizer against the job's
    # model (test_a_deployment_without_a_model_checks_the_teacher_tokenizer_against_each_job_s_model).
    if getattr(args, "distill_teacher_url", "") and args.hf_checkpoint:
        validate_tokenizers.assert_called_once_with(args.hf_checkpoint, args.distill_teacher_model_path)
    else:
        validate_tokenizers.assert_not_called()
    validate_slime_args(args, spec)
    # The workers get the environment that the docs give the service.
    documented = _config_id(config_path) in EXPANDABLE_SEGMENTS_EXAMPLES
    validate_training_worker_environment(
        args, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if documented else {}
    )
    recipe_file = recipe_file_for(config_path)
    with patch.dict(os.environ, _CONFIG_ENV, clear=False):
        job_parameters = mounted_deployment(config_path, recipe_file)["reef"].get("job_parameters", {})
    if "harbor" in job_parameters:
        from reef.train.slime_backend.rollouts import check_task_job_options

        # A task job's options pass the check that refuses them at its first submit.
        check_task_job_options(args)


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [
        "recipes/sao/examples/imo_answerbench/serve.yaml",
        "recipes/sao/examples/imo_answerbench/serve-30b.yaml",
        "recipes/sao/examples/imo_answerbench/serve-30b-multi.yaml",
    ],
)
def test_an_example_whose_offloaded_critic_keeps_the_cpu_copy_keeps_expandable_segments(config: str) -> None:
    from reef.train.slime_backend.reef_adapters.preflight import validate_training_worker_environment

    args, _, _, _ = _parse_config(REPO_ROOT / config)
    _apply_validation_derivations(args)

    # --use-critic offloads the trainer, but without --colocate, --offload or ppo its buffers keep the CPU copy.
    assert args.offload_train is True
    # The critic of the sao family makes the advantages, not a function of the deployment.
    assert args.custom_advantage_function_path is None
    assert args.disable_grad_buffers_cpu_backup is False
    validate_training_worker_environment(args, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


# The parser marks a handful of flags required; standalone parses (outside a
# full cookbook command) must supply them.
_REQUIRED_BASELINE = ["--rollout-batch-size=1"]


@pytest.mark.unit
def test_removed_advantage_estimator_choice_fails_the_parse() -> None:
    # Proof the suite catches the class of regression that shipped: the value
    # 'sao' was removed from --advantage-estimator's choices, so parsing it
    # must fail loudly rather than fall through as an unknown leftover.
    parser = _build_slime_parser()

    with pytest.raises((argparse.ArgumentError, SystemExit)):
        parser.parse_known_args([*_REQUIRED_BASELINE, "--advantage-estimator=sao"])


@pytest.mark.unit
def test_critic_steps_per_actor_defaults_to_the_paper_k() -> None:
    # The flag has no default of its own: unset means "the family's default",
    # and for SAO that is the paper's K=2 (SaoSchedule), so an unset flag
    # never silently halves the critic cadence.
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    parser = _build_slime_parser()
    args, _ = parser.parse_known_args(_REQUIRED_BASELINE)

    assert args.critic_steps_per_actor is None
    bound = resolve_loss_family("sao").bind(critic_steps_per_actor=args.critic_steps_per_actor)
    assert bound.schedule.critic_steps_per_actor == 2
