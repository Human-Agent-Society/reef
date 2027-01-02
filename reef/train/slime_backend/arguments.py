"""Slime's arguments: from the deployment's ``training.options`` to the parsed arguments of each job's workers.

The arguments pass three steps, and this module builds each of them:

1. ``slime_arguments`` turns the deployment's Slime options into native arguments, with configuration references
   and relative paths resolved (``slime_options``). They name no loss family. ``SlimeSettings.arguments`` holds
   them.
2. The Reef server parses them once at startup, with stand-in values for the flags that each job sets
   (``STARTUP_JOB_ARGUMENTS``) and for the model's architecture (``startup_architecture_arguments``).
3. ``job_slime_arguments`` adds a job's ``options`` (``job_arguments``), its reference model
   (``with_reference_model``) and the options of its loss family, and parses the result for the job's workers.

Slime's own parser, with Reef's options and checks, is ``reef.train.slime_backend.reef_adapters.startup``
(``prepare_slime_arguments`` and ``loss_family_arguments``). The namespace that it gives is
``reef.train.slime_backend.reef_adapters.arguments.SlimeArguments``. Importing this module needs neither Ray nor
Slime.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.core.config import interpolate_config
from reef.execution.executor.arguments import native_arguments, normalize_native_options
from reef.train.slime_backend.facts import option_values
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import explicit_flag_names
from reef.train.slime_backend.reef_adapters.preflight import keep_trials_on_engines
from reef.train.slime_backend.reef_adapters.startup import loss_family_arguments, prepare_slime_arguments
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
from reef.train.slime_backend.rollouts import overlaps_training
from reef.train.slime_backend.settings import TEACHER_OPTIONS, SlimeSettings

OptionValue = bool | int | float | str | list["OptionValue"] | dict[str, "OptionValue"] | None


def expand_option_references(
    config: Mapping[str, object], options: Mapping[str, OptionValue]
) -> dict[str, OptionValue]:
    """Resolve configuration references in nested native training and inference options."""

    def _expand(value: OptionValue) -> OptionValue:
        if isinstance(value, str):
            return interpolate_config(config, value)
        if isinstance(value, dict):
            return {key: _expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_expand(item) for item in value]
        return value

    return {name: _expand(value) for name, value in options.items()}


#: The Slime options (Slime's, Megatron's and Reef's) whose value is a file or directory path, or a path template
#: such as ``save-hf``'s ``<root>/hf/{rollout_id}``.
SLIME_PATH_OPTIONS = frozenset(
    {
        "ci-load-grad-norm",
        "ci-save-grad-norm",
        "critic-init",
        "critic-save",
        "custom-config-path",
        "dump-details",
        "eval-config",
        "hf-checkpoint",
        "load",
        "load-debug-rollout-data",
        "load-forge-rollout-data",
        "megatron-config-path",
        "memory-snapshot-dir",
        "opd-teacher-load",
        "pretrained-checkpoint",
        "prompt-data",
        "ref-load",
        "rollout-data-dir",
        "save",
        "save-debug-rollout-data",
        "save-debug-train-data",
        "save-hf",
        "sglang-config",
        "tensorboard-dir",
        "update-weight-disk-dir",
        "wandb-dir",
    }
)
#: The Slime option whose values are pairs of a dataset name and its path: ``[name, path, name, path, ...]``.
SLIME_NAMED_PATHS_OPTION = "eval-prompt-data"


def absolute_path(path: str) -> str:
    """``path`` with ``~`` expanded and, when relative, joined to this process's working directory."""
    expanded = os.path.expanduser(path)
    # The kernel must follow symlinks before interpreting any subsequent parent component.
    return str(Path(expanded).absolute())


def slime_options(settings: Mapping[str, Any]) -> dict[str, OptionValue]:
    """The deployment's Slime options, with configuration references and relative paths resolved.

    References such as ``${reef.model_path}`` resolve against ``settings``. Each non-empty path of a path option
    (``SLIME_PATH_OPTIONS``, and the paths of ``SLIME_NAMED_PATHS_OPTION``) becomes ``absolute_path`` of it. This
    process is the Reef server, whose working directory is also the base of the relative ``storage`` paths. Each
    job's driver and Slime's workers run in other working directories, so they get only absolute paths.
    """
    options = expand_option_references({"reef": dict(settings)}, settings.get("training_backend_options") or {})
    for name, value in options.items():
        if name in SLIME_PATH_OPTIONS and isinstance(value, str) and value.strip():
            options[name] = absolute_path(value)
        elif name == SLIME_NAMED_PATHS_OPTION and isinstance(value, list):
            options[name] = [
                absolute_path(item) if index % 2 and isinstance(item, str) and item.strip() else item
                for index, item in enumerate(value)
            ]
    return options


def slime_arguments(settings: Mapping[str, Any]) -> list[str]:
    """Adapt the resolved service settings to the pinned Slime parser.

    The arguments configure Slime only, without a loss family: a job's driver adds the options of the job's loss
    family. The serving engines are the inference section's, and a job's driver adds ``--rollout-num-gpus=0`` to a
    job that rolls nothing out. The options are ``slime_options(settings)``.
    """
    options = slime_options(settings)
    arguments = native_arguments(options)
    # A false option leaves no argument, so the arguments alone cannot show that the deployment turned the cache off.
    return arguments if HOST_CACHE_OPTION in options else [*arguments, OPTIONAL_HOST_CACHE_FLAG]


#: The Slime option that keeps the KV cache of the rollout engines in host memory too.
HOST_CACHE_OPTION = "sglang-enable-hierarchical-cache"
#: Reef's argument for a deployment that leaves ``HOST_CACHE_OPTION`` to Reef (``preflight.share_host_cache_memory``).
OPTIONAL_HOST_CACHE_FLAG = "--reef-optional-host-cache"
#: The Slime option that starts no rollout engine, for a job that rolls nothing out.
NO_ROLLOUT_ENGINES = "--rollout-num-gpus=0"
#: The values that the Reef server's one parse of the deployment's Slime arguments gives the flags that Slime
#: requires and each job's options set (``SLIME_JOB_OPTIONS``). No job trains with them: each job's own arguments,
#: which its check and its driver parse, hold the job's values.
STARTUP_JOB_ARGUMENTS = ("--rollout-batch-size=1", "--num-rollout=1")


def startup_architecture_arguments(arguments: Sequence[str]) -> tuple[str, ...]:
    """The stand-in architecture flags of the startup parse of the Slime options ``arguments``: none when they name
    a model (``--hf-checkpoint``), whose config gives them; else a dense or MoE layout that every parallel size of
    the options divides, so that the parse checks every option that does not depend on the model. Each job's driver
    parses the options again with its scenario's model. Flags that ``arguments`` write come later and win.
    """
    if option_values(arguments, "--hf-checkpoint") is not None:
        return ()

    def size(flag: str) -> int:
        values = option_values(arguments, flag)
        return int(values[0]) if values else 0

    tensor = max(size("--tensor-model-parallel-size"), 1)
    pipeline = max(size("--pipeline-model-parallel-size"), 1)
    first, last = size("--decoder-first-pipeline-num-layers"), size("--decoder-last-pipeline-num-layers")
    stages = max(pipeline - (first > 0) - (last > 0), 1)
    layers_per_stage = 4 * max(size("--num-layers-per-virtual-pipeline-stage"), 1)
    heads = 8 * tensor
    stand_ins = [
        f"--num-layers={first + last + stages * layers_per_stage}",
        f"--hidden-size={128 * heads}",
        f"--num-attention-heads={heads}",
        f"--ffn-hidden-size={512 * heads}",
    ]
    experts = size("--expert-model-parallel-size")
    if experts > 1:
        stand_ins.append(f"--num-experts={8 * experts}")
    return tuple(stand_ins)


def job_arguments(settings: SlimeSettings, options: Mapping[str, object]) -> tuple[str, ...]:
    """The deployment's Slime arguments, ``settings.arguments``, then the flags of a job's ``options``.

    ``ValueError``: the deployment's arguments also set one of the options.
    """
    job_options = normalize_native_options(options)
    both = sorted(job_options.keys() & written_flags(settings.arguments))
    if both:
        raise ValueError(
            f"the job's options and training.options both set {', '.join(both)}; keep it in the job's options"
        )
    return (*settings.arguments, *native_arguments(job_options))


def written_flags(arguments: Sequence[str]) -> set[str]:
    """The flag names, without ``--``, that ``arguments`` set."""
    return {argument[2:].partition("=")[0] for argument in arguments if argument.startswith("--")}


def job_slime_arguments(
    settings: SlimeSettings, family: SlimeAlgorithm, parameters: SlimeJobParameters
) -> tuple[SlimeArguments, object | None, RetentionSettings]:
    """The parsed arguments of the workers that train a job of the loss family ``family`` whose parameters are
    ``parameters``, the family's driver config, and the checkpoint retention of the deployment's arguments.

    The arguments are ``job_arguments`` of the job's ``options``, parsed by ``prepare_slime_arguments`` without the
    family's own flags, which Slime does not read. Each option of the job's ``algorithm_options`` and of
    ``settings.teacher_options`` becomes the flag ``--<loss_family>-<name>``, an underscore in its name a dash, and
    ``loss_family_arguments`` applies the family to a copy of the parsed arguments with those flags. ``ValueError``:
    an option name is no flag name, the deployment's arguments also set one of these flags or one of the job's
    options, or, with a teacher engine, the options or the deployment's arguments set a teacher option or the
    family's ``teacher-checkpoint``. ``ValueError`` or ``RuntimeError``: the family cannot run with the arguments.
    """
    name = family.loss_family
    job_options = normalize_native_options(parameters.options)
    arguments = with_reference_model(job_arguments(settings, job_options))
    options = normalize_native_options(parameters.algorithm_options)
    flags = {f"{name}-{option}": value for option, value in options.items()}
    teacher_flags = {f"{name}-{option}": value for option, value in settings.teacher_options.items()}
    written = written_flags(arguments)
    if teacher_flags and written & {*teacher_flags, f"{name}-teacher-checkpoint"}:
        raise ValueError(
            "the teacher section sets the teacher URL, model path and timeout and replaces the teacher "
            "checkpoint: remove them from training.options"
        )
    if teacher_flags and options.keys() & {*TEACHER_OPTIONS, "teacher-checkpoint"}:
        raise ValueError(
            "the teacher section sets the teacher URL, model path and timeout and replaces the teacher "
            "checkpoint: remove them from the job's algorithm_options"
        )
    both = sorted(flags.keys() & written)
    if both:
        raise ValueError(
            f"the job's algorithm_options and training.options both set {', '.join(both)}; keep it in algorithm_options"
        )
    family_arguments = [*arguments, *native_arguments({**flags, **teacher_flags})]
    # The family's own flags never reach Slime's parser, which does not know them. The family reads its options
    # from all of them, the teacher engine's included.
    _, parser_arguments = family.parse_driver_options(family_arguments)
    args, retention = prepare_slime_arguments(parser_arguments, execution=settings.execution)
    # native_arguments omits false booleans, so preserve an explicit per-job opt-out before startup resolves defaults.
    if job_options.get("override-opt-param-scheduler") is False:
        args.reef_override_opt_param_scheduler_disabled = True
    family_args, family_config = loss_family_arguments(args, family, family_arguments)
    # Harbor and prompt datasets share the same Slime data source. Only Harbor discounts across active actions.
    family_args.reef_harbor_task = parameters.harbor is not None
    if family_args.reef_harbor_task:
        keep_trials_on_engines(family_args, family_arguments)
    if job_options.get("use-tis") is not False and needs_importance_sampling(family_args):
        family_args.use_tis = True
        if family_args.use_score_centering:
            check_centered_correction(family_args)
    return family_args, family_config, retention


def check_centered_correction(args: SlimeArguments) -> None:
    """Refuse ``args`` when score centering cannot use their ``--use-tis`` settings.

    Slime checks this while it parses, before a task job gets its default, and next in the loss of the first step.
    """
    from slime.utils.score_centering import get_score_centering_is_config

    try:
        get_score_centering_is_config(args)
    except ValueError as exc:
        raise ValueError(
            f"overlapping rollouts turn on use-tis: {exc} Set use-tis: false to train without a correction for older "
            "weights."
        ) from exc


def needs_importance_sampling(args: SlimeArguments) -> bool:
    """Whether the loss of ``args`` would train tokens of older weights as if the current weights had sampled them.

    The rollouts of a task job give such tokens when they overlap training (``overlaps_training``). Slime's clipped
    losses compare the weights with those that sampled the tokens under ``--use-rollout-logprobs``, which excludes
    ``--use-tis``; its ``reinforce`` loss, the one of score centering, compares nothing.
    """
    if not args.reef_harbor_task or not overlaps_training(args):
        return False
    return not args.use_rollout_logprobs or args.pg_loss_type == "reinforce" or args.use_score_centering


def with_reference_model(arguments: Sequence[str]) -> list[str]:
    """``arguments``, followed by ``--ref-load`` of the job's model (``--hf-checkpoint``) when they train with a KL
    term (``--kl-coef`` other than 0, or ``--use-kl-loss``) and name no ``--ref-load``: the reference policy of the KL
    term is the model that the job starts from. Arguments without a KL term, with a ``--ref-load``, or without a
    model stay as they are."""
    result = list(arguments)
    if option_values(result, "--ref-load") is not None:
        return result
    models = option_values(result, "--hf-checkpoint")
    coefficients = option_values(result, "--kl-coef")
    uses_kl = "--use-kl-loss" in explicit_flag_names(result) or (
        coefficients is not None and float(coefficients[-1]) != 0
    )
    if models and uses_kl:
        result.append(f"--ref-load={models[-1]}")
    return result
