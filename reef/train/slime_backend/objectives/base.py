"""Common contract for algorithms exposed by the Slime training backend.

Subclass :class:`SlimeAlgorithm`, set the class attributes, implement the
abstract method, and name the class in a training request's
``parameters.objective``::

    class MyMethodAlgorithm(SlimeAlgorithm):
        name = "my_method"
        loss_type = "custom_loss"
        loss = "my_method.slime.worker:my_method_loss"

        def validate_specific_args(self, args, source):
            ...

An algorithm is the whole training of a job on Slime. Once for each job,
``prepare_job`` gets the job's complete data and returns what the job trains;
the default trains every job. Then each optimizer step goes through the
pipeline stages below.

Pipeline stages (each a method on the class; defaults are no-ops or shared
implementations — override only what your algorithm needs):

    0. **prepare job** — ``prepare_job``: whether a job trains, its advantages
       and the algorithm's state, from the job's complete data.
    1. **configure**  — ``parse_specific_options`` / ``apply_driver_options`` /
       ``validate_specific_args``: CLI parsing and backend-arg validation.
    2. **shape row**   — ``shape_sample_row``: per-sample wire-row serialization.
    3. **build batch** — ``build_rollout_data``: wire rows → Slime batch dict.
    4. **prepare**     — ``prepare_rollout``: pre-training work (teacher scoring,
       advantage hooks, etc.) in the training component.
    5. **compute loss** — the worker functions, which the class names (worker-side,
       resolved by ``loss_families.resolve_objective_paths``). Two lanes:
       a family either replaces Slime's whole loss (``loss_type =
       "custom_loss"`` + ``loss``) or keeps Slime's stock ``policy_loss``
       and swaps only the per-token pg primitive (``uses_pg_loss_primitive
       = True`` + ``token_loss``; the adapter layer routes Slime's CISPO
       callsite onto the function). ``token_advantages`` computes the
       advantages that need the model. Two further functions run on the
       actor: ``at_worker_start`` once when a worker starts and
       ``before_train`` before the worker trains the samples of a call, for
       families that keep state on the actor (a frozen teacher, for one).
    6. **train step**  — ``train``: critic→actor orchestration in the training
       component; ``rollout_metrics`` for telemetry.

Stages 1-4 and 6 run in the training component's process (the Reef server).
Stage 5 runs in Megatron workers that only receive a serialized ``args``
Namespace. The component stamps ``args.loss_family``; the worker calls
``loss_families.resolve_objective_paths`` during init, which imports each
function that the class names and sets its dotted path on ``args``, where
Slime and Reef's actor find it.
``bind()`` returns a runtime-bound instance (``self`` for stateless algorithms;
override to carry per-run state such as a teacher client or a train schedule).

Adding an algorithm
-------------------

An algorithm lives in its method package, in two modules by the process that
runs each, as SDFT's does:

    my_method/slime/
      algorithm.py    the SlimeAlgorithm subclass and its settings, no torch;
                      when the wire row is not the default five columns, its
                      row shaper and payload builder live here or in a module
                      beside it
      worker.py       the worker functions, torch (worker side)
      <concern>.py    further worker-side torch modules, imported only from
                      worker.py's functions (e.g. a Megatron teacher)

The class names each of its worker functions in the attribute of its kind, as
a ``package.module:function`` reference::

    class MyMethodAlgorithm(SlimeAlgorithm):
        name = "my_method"
        loss_type = "custom_loss"
        before_train = "my_method.slime.worker:my_method_actor_pre_train"
        loss = "my_method.slime.worker:my_method_loss"

:class:`SlimeAlgorithm` documents the five attributes: ``loss``,
``token_loss``, ``token_advantages``, ``before_train`` and ``at_worker_start``.
A reference is a string because the training service never imports the worker
module, which imports torch. The class checks the form of each reference when
Python defines it. The training service checks, without importing it, that the
module's source file defines each function, when it resolves the algorithm
(:meth:`SlimeAlgorithm.worker_function_problems`), so a misspelt reference
refuses the job when it is submitted, and does not fail on a GPU. Each worker
imports the functions when it starts.

The algorithm's module imports no torch, Ray or
Slime; only the workers import the worker module.
Naming conventions, enforced by
``tests/slime_backend/test_slime_algorithm_contract.py``: the spec class is
``<Pkg>Algorithm`` and its driver options ``<Pkg>Settings``, both in the
spec's module; the worker functions are ``<pkg>_loss``,
``<pkg>_advantages``, ``<pkg>_actor_init`` / ``<pkg>_actor_pre_train``; family
CLI flags are ``--<pkg>-*``.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib.util
import math
import re
from abc import ABC, abstractmethod
from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal

from reef.core.trajectory.atif import source_record_id, trajectory_reward
from reef.protocol.base import is_finite_number as is_finite_number
from reef.protocol.samples import TrajectorySample
from reef.train.objectives import WeightAlgorithm
from reef.train.slime_backend.policy_rows import build_policy_rollout_data

#: ``none`` is ``f(r) = 1``; ``truncated`` is ``min(r, upper)``; ``masked`` is
#: ``r`` strictly inside ``(lower, upper)`` and 0 outside.
POLICY_GRADIENT_WEIGHT_KINDS = ("none", "truncated", "masked")


@dataclass(frozen=True)
class PolicyGradientWeight:
    """The weight ``f(r)``, ``r = p / q``, a family's loss puts on the sampled token's score.

    A loss of the form ``-A_t * sg[f(p_t / q_t)] * log p_t``, with ``q`` the
    rollout engine's probability, declares its ``f`` with this value through
    :meth:`SlimeAlgorithm.policy_gradient_weight`: plain off-policy
    REINFORCE is ``none``, truncated importance sampling ``truncated`` with
    its cap as ``upper``, and masked importance sampling ``masked`` with its
    trust region as ``(lower, upper)``. Score centering reads it to add the
    matching correction term.
    """

    kind: str
    lower: float = 0.0
    upper: float = math.inf

    def __post_init__(self) -> None:
        if self.kind not in POLICY_GRADIENT_WEIGHT_KINDS:
            raise ValueError(f"policy-gradient weight kind must be one of: {', '.join(POLICY_GRADIENT_WEIGHT_KINDS)}")
        if self.kind == "truncated" and (not is_finite_number(self.upper) or self.upper <= 0):
            raise ValueError("a truncated policy-gradient weight needs a finite cap upper > 0")
        if self.kind == "masked" and (
            not is_finite_number(self.lower) or not is_finite_number(self.upper) or not 0 <= self.lower < self.upper
        ):
            raise ValueError("a masked policy-gradient weight needs finite bounds 0 <= lower < upper")


@dataclass(frozen=True)
class TrainResult:
    """One job's training: the actor workers' results and the method's durable metrics.

    ``actor_trained`` is false when the job trained only the critic (a warmup
    step): the actor took no optimizer step, so its learning-rate schedule
    does not advance.
    """

    worker_results: list[Any]
    durable_metrics: dict[str, Any] = field(default_factory=dict)
    actor_trained: bool = True


# --- the worker functions ---

#: For each kind of worker function: the attribute of ``SlimeAlgorithm`` that names the function, and the argument
#: on which a worker sets the function's dotted path. Slime reads the three ``custom_*`` arguments, and Reef's
#: actor the two ``reef_actor_*`` ones.
WORKER_FUNCTION_ARGUMENTS: Mapping[str, str] = MappingProxyType(
    {
        "loss": "custom_loss_function_path",
        "token_loss": "custom_pg_loss_function_path",
        "token_advantages": "custom_advantage_function_path",
        "before_train": "reef_actor_pre_train_hook_path",
        "at_worker_start": "reef_actor_init_hook_path",
    }
)
#: The type of the value of an option's flag, by the field's annotation.
OPTION_TYPES: Mapping[str, type] = MappingProxyType({"bool": bool, "int": int, "float": float, "str": str})
#: The form of a reference to a worker function: ``package.module:function``, a function at module level.
WORKER_FUNCTION_REFERENCE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")

#: The Slime options of a job that add a term to its loss or its advantages, or a weight to them. Each one is off at 0
#: or false, and an algorithm with a loss of its own ignores the ones that it does not read.
LOSS_TERM_OPTIONS = frozenset({"entropy-coef", "kl-coef", "use-kl-loss", "use-tis"})

#: The attributes that the older form of a class set, with what a class sets in their place. A class that sets one
#: of them is refused when Python defines it, so that the attribute is not ignored without a word.
REMOVED_ATTRIBUTES: Mapping[str, str] = MappingProxyType(
    {
        "worker_module": (
            "name each worker function in its attribute (loss, token_loss, token_advantages, before_train, "
            "at_worker_start) as a 'package.module:function' reference, and remove the @worker_hook decorators"
        ),
        "required_objective_hooks": (
            "a class names its worker functions in their attributes; a base class that its subclasses must "
            "complete lists the attributes in required_worker_functions"
        ),
        "before_step": (
            "the attribute is before_train: the worker calls it once at the start of each call that trains it"
        ),
    }
)


@cache
def module_level_names(module: str) -> frozenset[str] | None:
    """The names that the source file of ``module`` defines at module level, read without importing the module, or
    None when no source file of that name exists. Importing the module's parent packages is allowed: they hold no
    torch."""
    try:
        found = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    if found is None or found.origin is None or not found.origin.endswith(".py"):
        return None
    tree = ast.parse(Path(found.origin).read_text(encoding="utf-8"), filename=found.origin)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


class SlimeAlgorithm(WeightAlgorithm, ABC):
    """Base class for Slime training algorithms.

    Required (subclass must set):
        ``name``             — the algorithm's name: the value of a job's ``objective`` that selects it, and
                               the prefix of its Slime flags (``--<name>-*``). It is also ``loss_family``, the
                               name on the wire, unless the class sets that too.
        ``loss_type``        — Slime ``--loss-type`` value.
        ``validate_specific_args`` — validate algorithm-specific backend args.

    Optional (sensible defaults provided):
        ``prepare_job``               — what one job trains, from the job's complete data.
        ``supports_multiple_epochs``  — whether a job may train its data more than once.
        ``rollout_unit``              — the rows that one optimizer step keeps together.
        ``validate_scheduling``       — refuse a job schedule that the loss cannot train.
        ``build_rollout_data``        — custom payload builder.
        ``shape_sample_row``          — custom wire-row shaper.
        ``settings_type``             — the algorithm's options, a frozen dataclass: the base class parses its
                                        flags, checks ``bind``'s config, and writes each value on ``args``.
        ``configure_backend_args``    — project family settings onto backend args.
        ``bind``                      — return a runtime-bound instance.
        ``prepare_rollout``           — pre-training work in the training component.
        ``train``                     — critic→actor orchestration.
        ``rollout_metrics``           — telemetry after training.
        ``policy_gradient_weight``    — the loss's per-token weight, for score centering.

    The worker functions (each optional; a ``package.module:function`` reference to a function of the GPU workers):
        ``loss``                      — the loss of a micro-batch, for ``loss_type = "custom_loss"``.
        ``token_loss``                — the loss of each token inside Slime's ``policy_loss``.
        ``token_advantages``          — the advantage of each token, when it needs the model.
        ``before_train``              — work on the actor before it trains the samples of a call, such as a
                                        teacher's pass.
        ``at_worker_start``           — work on the actor once, when a worker starts.
        ``required_worker_functions`` — the attributes above that a subclass must set, for a base class.
    """

    # --- required class attributes (set in subclass) ---
    backend: ClassVar[str] = "slime"
    loss_family: str
    loss_type: str

    # --- optional class attributes (defaults shown; ``supports_multiple_epochs`` and ``rollout_unit`` are
    # ``WeightAlgorithm``'s) ---
    #: Whether the family trains on rows whose rollout log-probabilities come from Slime's own engines, as dataset
    #: jobs do; every other family trains rows without them, so it refuses ``--use-rollout-logprobs``.
    accepts_rollout_logprobs: bool = False
    #: Whether one actor or teacher pass is valid for only the first optimizer step of a rollout.
    single_step_rollout: bool = False
    #: Whether the worker functions train with ``--context-parallel-size`` above 1, where a worker holds only a
    #: slice of each response.
    supports_context_parallel: ClassVar[bool] = True
    advantages: Literal["required", "forbidden", "optional"] = "optional"
    forbidden_advantages_message: str | None = None
    allows_slime_advantage_computation: bool = False
    #: The options of ``LOSS_TERM_OPTIONS`` that the loss and the advantages read; None does not say.
    loss_terms: ClassVar[frozenset[str] | None] = None

    # --- the algorithm's options ---
    settings_type: ClassVar[type | None] = None
    """The algorithm's options: a frozen dataclass, or None for an algorithm without options. A job sets them
    in its parameter ``algorithm_options``. Each field ``name`` is the Slime flag ``--<loss_family>-<name>`` (hyphens for
    underscores): a ``bool`` field is a switch, a field of another type takes one value of its type (``int``,
    ``float`` or ``str``). The dataclass checks
    the values in ``__post_init__``. ``parse_specific_options``, ``apply_driver_options`` and ``bind`` read it, so an
    algorithm with options writes none of them."""
    settings_attribute_prefix: ClassVar[str | None] = None
    """The prefix of the attribute of each option on Slime's arguments, where the GPU workers read it:
    ``args.<prefix>_<name>``. None is ``loss_family``; the distillation base shares ``distill`` across its
    algorithms."""

    # --- optional wire-surface declarations (consumed generically by the
    # reef_adapters layer via ``configure_reef_loss_args``) ---
    rollout_data_keys: tuple[str, ...] = ()
    """Extra per-sample payload keys the training component partitions across DP ranks."""
    rollout_tensor_dtypes: Mapping[str, str] = {}
    """Payload keys to tensorize before training, as {key: "int"|"long"|"float32"}."""
    external_batch_keys: tuple[str, ...] = ()
    """Rollout-data keys the Megatron worker forwards through ``get_batch``."""
    rollout_log_skip_keys: tuple[str, ...] = ()
    """Non-scalar rollout-data keys hidden from Slime's numeric rollout logger."""
    response_aligned_keys: tuple[str, ...] = ()
    """Rollout-data tensors laid out per response token.

    The worker slices these for context parallelism the same way it slices
    ``advantages`` and ``returns``; each key must also appear in
    ``rollout_tensor_dtypes``.
    """
    critic_value_mask_key: str | None = None
    """Microbatch key selecting the tokens the critic's explained-variance metric covers."""
    required_worker_functions: ClassVar[tuple[str, ...]] = ()
    """The worker functions, by attribute, that the algorithm needs besides the one of its ``loss_type``: a base
    class lists the ones that its subclasses must name, as ``DistillAlgorithm`` does. ``loss`` is needed for
    ``loss_type = "custom_loss"`` and ``token_loss`` for ``uses_pg_loss_primitive`` without a word here
    (:meth:`needed_worker_functions`)."""
    critic_value_head_zero_init: bool = False
    """Leave the critic value head's bias at its worker-local zero initialization.

    Declared by families whose critic grows a scalar value head that has no
    counterpart tensor in the HF checkpoint; the worker's HF bootstrap then
    answers the head's bias lookup with zeros instead of a failing HF read.
    """
    uses_pg_loss_primitive: bool = False
    """Lane B loss injection: keep Slime's ``policy_loss``, swap the pg primitive.

    True for a class that names ``token_loss`` (``__init_subclass__``). The adapter layer owns the routing (it
    points Slime's CISPO callsite at the function).
    """

    # --- the worker functions (stage 5) ---
    #
    # Each attribute names one function of the GPU workers as a ``package.module:function`` reference; None is
    # no function of that kind. The training service imports this class and never the module of a worker
    # function, which imports torch. So the class checks only the form of each reference
    # (``__init_subclass__``), and each worker imports the functions when it starts
    # (``loss_families.resolve_objective_paths``).
    #
    # The training service sends a job to the workers in one call for each checkpoint that the job saves: one
    # call, unless the job saves checkpoints between its optimizer steps. A worker trains the optimizer steps of
    # a call one by one, each over its micro-batches.

    loss: ClassVar[str | None] = None
    """The loss of an algorithm whose ``loss_type`` is ``custom_loss``.

    A worker calls it for each micro-batch of an optimizer step, in place of a loss of Slime:
    ``loss(args, batch, logits, sum_of_sample_mean) -> (loss, metrics)``. ``batch`` is the micro-batch and
    ``logits`` the training forward pass over it. ``sum_of_sample_mean`` takes the mean over the tokens of each
    sample and adds the means. ``metrics`` maps each metric's name to a scalar tensor.
    """
    token_loss: ClassVar[str | None] = None
    """The loss of each token inside Slime's ``policy_loss``, of an algorithm that sets ``uses_pg_loss_primitive``.

    A worker calls it for each micro-batch of an optimizer step, in place of Slime's policy-gradient term:
    ``token_loss(args, ppo_kl, log_probs, advantages) -> (pg_losses, clipfrac)``. Each argument after ``args``
    and each result is a tensor with one value for each response token. Slime reduces ``pg_losses`` to the
    policy loss of the micro-batch and reports ``clipfrac`` as ``pg_clipfrac``.
    """
    token_advantages: ClassVar[str | None] = None
    """The advantage and the return of each response token, when they need the model: a critic's values, or a
    penalty from the log-probabilities.

    A worker calls it once in each call that trains it, in Slime's advantage pass, which the algorithm keeps on
    with ``allows_slime_advantage_computation``. The pass runs before the first optimizer step, after Slime
    computed the log-probabilities or the critic's values: ``token_advantages(args, rollout_data) -> None``.
    ``rollout_data`` holds the worker's samples of the call. The function sets ``rollout_data["advantages"]`` and
    ``rollout_data["returns"]``: one tensor for each sample.
    """
    before_train: ClassVar[str | None] = None
    """Work on an actor worker before it trains the samples of a call, such as a teacher's pass over them.

    The worker calls it once at the start of each call that trains it, before ``token_advantages``:
    ``before_train(actor, rollout_data) -> None``. ``actor`` is the worker's actor, with its ``args`` and its
    model. ``rollout_data`` holds the worker's samples of the call, and the function adds to it what the loss
    reads. A call trains all the optimizer steps of a job, or the steps up to the job's next checkpoint, so the
    function does not run before each optimizer step of a call.
    """
    at_worker_start: ClassVar[str | None] = None
    """Work on an actor worker once, such as a frozen copy of the weights that the worker starts with.

    The worker calls it when it starts, after it loaded the model: ``at_worker_start(actor) -> None``. A worker
    that started with another algorithm calls it before the algorithm's first job on that worker.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for removed, instead in REMOVED_ATTRIBUTES.items():
            if removed in vars(cls):
                raise TypeError(f"{cls.__name__} sets {removed}, which was removed: {instead}")
        for attribute, reference in cls.worker_functions().items():
            if not isinstance(reference, str) or WORKER_FUNCTION_REFERENCE.fullmatch(reference) is None:
                raise TypeError(
                    f"{cls.__name__}.{attribute} must be a 'package.module:function' reference, not {reference!r}"
                )
        if cls.token_loss is not None:
            cls.uses_pg_loss_primitive = True
        settings_type = cls.settings_type
        if settings_type is not None and not (
            isinstance(settings_type, type) and dataclasses.is_dataclass(settings_type)
        ):
            raise TypeError(f"{cls.__name__}.settings_type is a dataclass, not {settings_type!r}")
        unknown = sorted(set(cls.required_worker_functions) - set(WORKER_FUNCTION_ARGUMENTS))
        if unknown:
            raise TypeError(
                f"{cls.__name__}.required_worker_functions names {', '.join(unknown)}; "
                f"the worker functions are {', '.join(WORKER_FUNCTION_ARGUMENTS)}"
            )

    @classmethod
    def worker_functions(cls) -> dict[str, str]:
        """The reference of each worker function that the class names, by the attribute that names it."""
        references = {attribute: getattr(cls, attribute) for attribute in WORKER_FUNCTION_ARGUMENTS}
        return {attribute: reference for attribute, reference in references.items() if reference is not None}

    def needed_worker_functions(self) -> frozenset[str]:
        """The worker functions, by attribute, that the algorithm needs: ``required_worker_functions``, ``loss`` for
        ``loss_type = "custom_loss"`` and ``token_loss`` for ``uses_pg_loss_primitive``."""
        needed = set(self.required_worker_functions)
        if self.loss_type == "custom_loss":
            needed.add("loss")
        if self.uses_pg_loss_primitive:
            needed.add("token_loss")
        return frozenset(needed)

    def worker_function_problems(self) -> list[str]:
        """What is wrong with the worker functions of the class, found without importing a worker module: a
        function that the algorithm needs and that the class does not name, a module that has no source file, or a
        function that the source file does not define at module level. Empty when nothing is wrong.

        The training service calls it when it resolves the algorithm, so that a wrong reference fails at the
        service's start; a worker imports each function when it starts (``loss_families.resolve_objective_paths``).
        """
        name = type(self).__name__
        problems = [
            f"{name} needs a worker function in {attribute}, and names none"
            for attribute in sorted(self.needed_worker_functions() - set(self.worker_functions()))
        ]
        for attribute, reference in self.worker_functions().items():
            module, _, function = reference.partition(":")
            names = module_level_names(module)
            if names is None:
                problems.append(f"{name}.{attribute} names {reference!r}: no source file of {module}")
            elif function not in names:
                problems.append(f"{name}.{attribute} names {reference!r}: {module} defines no {function}")
        return problems

    # --- stage 0: prepare job (once for each job, in the training component): ``WeightAlgorithm.prepare_job`` and
    # ``WeightAlgorithm.validate_scheduling`` ---

    # --- stage 1: configure (must implement) ---

    @abstractmethod
    def validate_specific_args(self, args: Namespace, source: str) -> None:
        """Validate algorithm-specific backend args.

        ``source`` names the loss family; use it in error messages.
        At minimum, ``pass`` if your algorithm has no specific requirements.
        """

    def parse_specific_options(self, arguments: Sequence[str]) -> tuple[Any | None, list[str]]:
        """The algorithm's options, from its flags in ``arguments``, and the arguments that are not its flags.

        The flags are the fields of ``settings_type`` (see there); an option without a flag keeps the dataclass's
        default. None and every argument for an algorithm without options.
        """
        if self.settings_type is None:
            return None, list(arguments)
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
        for option in dataclasses.fields(self.settings_type):
            flags = [f"--{self.loss_family}-{option.name.replace('_', '-')}"]
            kind = OPTION_TYPES[option.type if isinstance(option.type, str) else option.type.__name__]
            if kind is bool:
                parser.add_argument(*flags, dest=option.name, action="store_true")
            else:
                parser.add_argument(*flags, dest=option.name, type=kind)
        options, remaining = parser.parse_known_args(list(arguments))
        return self.settings_type(**vars(options)), remaining

    def settings_attributes(self) -> dict[str, str]:
        """The attribute on Slime's arguments of each option, by the option's name."""
        prefix = self.settings_attribute_prefix or self.loss_family
        names = (
            [] if self.settings_type is None else [option.name for option in dataclasses.fields(self.settings_type)]
        )
        return {name: f"{prefix}_{name}" for name in names}

    def policy_gradient_weight(self, args: Namespace) -> PolicyGradientWeight | None:
        """The weight ``f(p / q)`` this family's loss puts on the sampled token's score.

        A family whose policy-gradient loss has the form
        ``-A_t * sg[f(p_t / q_t)] * log p_t``, with ``q`` the rollout engine's
        probability, returns its ``f`` so ``--score-centering`` can add the
        matching correction term to that loss. Default ``None``: the loss has
        another form (a clipped surrogate against a recomputed old policy, a
        full-distribution divergence), and score centering is refused.
        """
        return None

    def configure_backend_args(self, args: Namespace) -> None:
        """Project family-specific settings onto the parsed backend args.

        Runs after the driver stamps ``loss_family`` — the family's chance to
        derive backend settings or refuse unsupported configurations.
        Default: no-op.
        """
        return

    def apply_driver_options(self, args: Namespace, options: Any) -> None:
        """Apply parsed options to Slime's Namespace.

        Stamp ``loss_family``, so that a worker resolves the algorithm, and write each option of ``settings_type``
        on ``args`` (``settings_attributes``), where the workers read it: the values of ``options``, or the
        defaults of the dataclass when ``options`` is None. A subclass that writes more calls ``super()``.
        """
        args.loss_family = self.loss_family
        if self.settings_type is None:
            return
        settings = options if isinstance(options, self.settings_type) else self.settings_type()
        for name, attribute in self.settings_attributes().items():
            setattr(args, attribute, getattr(settings, name))

    # --- stage 2: shape row ---

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        """Shape one Reef sample into this family's wire row.

        Default: ``[source_id, tokens, loss_mask, rollout_log_probs, reward]``.
        """
        return [
            source_record_id(sample),
            list(sample.training.get("tokens", [])),
            list(sample.training.get("loss_mask", [])),
            list(sample.training.get("rollout_log_probs", [])),
            trajectory_reward(sample),
        ]

    # --- stage 3: build batch ---

    def build_rollout_data(self, payload: Mapping[str, Any], samples: Sequence) -> dict:
        """Build Slime rollout data from Reef wire payload.

        Default: shared policy 5-tuple builder. Override for custom wire formats.
        """
        return build_policy_rollout_data(payload, samples, self.loss_family)

    # --- stage 4: prepare rollout ---

    def validate_rollout_steps(self, count: int) -> None:
        """Check the actual optimizer steps in one worker call, after scheduling and checkpoint slicing."""
        if self.single_step_rollout and count != 1:
            raise ValueError(
                f"{self.loss_family} requires one optimizer step per rollout, got {count}. "
                "Set save_interval=1 so each step recomputes its policy or teacher scores."
            )

    def validate_payload(self, rollout_data: Mapping[str, Any]) -> None:
        """Check the payload's loss field matches this family. Default: check."""
        payload_loss = rollout_data.get("loss")
        if self.loss_family and payload_loss != self.loss_family:
            raise ValueError(
                f"Slime training for loss family {self.loss_family!r} received payload loss {payload_loss!r}"
            )

    def prepare_rollout(self, rollout_data: dict[str, Any]) -> dict[str, Any]:
        """Pre-training work in the training component (teacher scoring, etc.). Default: no-op."""
        return {}

    def close(self) -> None:
        """Release resources held by a bound algorithm instance. Default: no-op."""
        return

    def configure_critic_args(self, critic_args: Namespace) -> None:
        """Adjust the critic role's args (lambda, freeze patterns, etc.). Default: no-op."""
        return

    # --- stage 5: compute loss (worker-side): the worker functions above, and the older form ---

    # --- stage 6: train step ---

    def train(
        self,
        rollout_id: int,
        rollout_data_refs: Any,
        *,
        actor_group: Any,
        critic_group: Any,
        resolve: Callable[[Any], Any],
    ) -> TrainResult:
        """Execute one training step. Default: single actor train call."""
        results = resolve(actor_group.async_train(rollout_id, rollout_data_refs))
        return TrainResult(worker_results=list(results or ()))

    def trained_loss_terms(self, args: Namespace) -> frozenset[str] | None:
        """The options of ``LOSS_TERM_OPTIONS`` that change the training of the algorithm with ``args``.

        A job that turns on another one is refused (:meth:`check_job_options`). None: the algorithm does not say, and
        Reef refuses nothing. Default: ``loss_terms``.
        """
        return self.loss_terms

    def rollout_metrics(self, rollout_data: dict[str, Any]) -> dict[str, Any]:
        """Return telemetry metrics after training. Default: none."""
        return {}

    # --- runtime binding ---

    def bind(
        self,
        config: object | None = None,
        *,
        critic_steps_per_actor: int | None = None,
        critic_only_steps: int = 0,
    ) -> SlimeAlgorithm:
        """Return a runtime-bound instance.

        Default: ``self`` (stateless). Override to carry per-run state such as
        a teacher client or a train schedule; call ``self.__class__()`` to
        create a fresh instance so the registry singleton stays untouched.

        The component always forwards whatever ``parse_specific_options``
        returned as ``config``, so a family whose options travel on ``args``
        via ``apply_driver_options`` must still accept its own Settings type
        here — and may ignore the value. A family whose options are consumed
        in the component stores it. ``critic_steps_per_actor`` is ``None`` when the
        operator left the flag unset; a critic family substitutes its own
        default.
        """
        self.check_settings(config)
        return self

    def check_settings(self, config: object | None) -> None:
        """Raise ``TypeError`` unless ``config`` is None or an instance of ``settings_type``."""
        if config is None:
            return
        if self.settings_type is None:
            raise TypeError(f"loss family {self.loss_family!r} does not accept an algorithm config")
        if not isinstance(config, self.settings_type):
            raise TypeError(f"{self.loss_family} algorithm config must be {self.settings_type.__name__}")

    # --- template methods (do not override) ---

    def check_job_options(self, options: Iterable[str], args: Namespace) -> None:
        """Raise ``ValueError`` when a job sets a term in ``options`` that the algorithm does not train.

        ``options`` are the names of the Slime flags that the job sets, without ``--``, and ``args`` the parsed
        arguments of its workers. An option that turns its term off, such as ``entropy-coef: 0``, passes.
        """
        trained = self.trained_loss_terms(args)
        if trained is None:
            return
        ignored = sorted(
            name for name in LOSS_TERM_OPTIONS.intersection(options) - trained if getattr(args, name.replace("-", "_"))
        )
        if ignored:
            raise ValueError(
                f"loss family {self.loss_family!r} does not train with {', '.join(ignored)}, so the job would ignore "
                "it: remove it from the job's options"
            )

    def validate_backend_args(self, args: Namespace) -> None:
        source = f"loss family {self.loss_family}"
        actual_loss = getattr(args, "loss_type", None)
        if actual_loss != self.loss_type:
            raise RuntimeError(f"{source} requires --loss-type {self.loss_type}, got {actual_loss!r}")
        if getattr(args, "use_rollout_logprobs", False) and not self.accepts_rollout_logprobs:
            # Serving returns no log-probabilities: the actor computes the old-policy log-probabilities of each row
            # with the weights of the job's start.
            raise RuntimeError(
                f"{source} trains rows without rollout log-probabilities: remove --use-rollout-logprobs, so that "
                "the actor computes the old-policy log-probabilities"
            )
        if int(getattr(args, "context_parallel_size", None) or 1) > 1 and not self.supports_context_parallel:
            raise RuntimeError(f"{source} trains with --context-parallel-size 1 only")
        self.validate_specific_args(args, source)

    def parse_driver_options(self, arguments: Sequence[str]) -> tuple[Any | None, list[str]]:
        return self.parse_specific_options(arguments)
