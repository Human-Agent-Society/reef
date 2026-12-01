"""Lightweight tests for the resolution of Slime loss families and the bridge policies."""

from __future__ import annotations

import ast
import importlib
import os
import re
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.objectives import SLIME_OBJECTIVES

from recipes.sao.slime.algorithm import CRITIC_ATTENTION_PARAM_PATTERN, SaoSchedule
from recipes.tttd.recipe import TTTDRecipe
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives
from reef.train.slime_backend.algorithm import WORKER_FUNCTION_ARGUMENTS, WORKER_HOOKS, SlimeAlgorithm
from reef.train.slime_backend.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    UnknownLossFamilyError,
    loss_family_reference,
    reset_objective_paths,
    resolve_loss_family,
    resolve_objective_paths,
)


class _Group:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def async_train(self, rollout_id, rollout_data, external_data=None):
        self.calls.append((rollout_id, rollout_data, external_data))
        return self.result


class _Teacher:
    def score(self, tokens, response_lengths):
        del tokens, response_lengths
        return [[-0.5, -0.6]]


def _resolve(value):
    return value


class _TestAlgorithm(SlimeAlgorithm):
    def __init__(self, loss_family="toy", loss_type="sft_loss"):
        self.loss_family = loss_family
        self.loss_type = loss_type

    def validate_specific_args(self, args, source):
        pass


class ToyAlgorithm(_TestAlgorithm):
    """A family that a test names by its reference."""

    def __init__(self):
        super().__init__(loss_family="toy")


class CustomLossToyAlgorithm(_TestAlgorithm):
    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


class PgPrimitiveToyAlgorithm(_TestAlgorithm):
    uses_pg_loss_primitive = True

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="policy_loss")


class UnnamedAlgorithm(_TestAlgorithm):
    def __init__(self):
        super().__init__(loss_family="")


class NamedFunctionsToyAlgorithm(_TestAlgorithm):
    """A family whose class names its worker functions. A test writes the module ``toy_named_functions``."""

    before_step = "toy_named_functions:toy_objective_actor_pre_train"
    loss = "toy_named_functions:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


class BothFormsToyAlgorithm(_TestAlgorithm):
    """A family that names its loss, and whose worker module registers a loss and a function before the step."""

    worker_module = "toy_both_forms"
    loss = "toy_both_forms:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


class MissingModuleToyAlgorithm(_TestAlgorithm):
    """A family that names a function of a module that no process can import."""

    loss = "toy_module_that_does_not_exist:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


NOT_A_SPEC = object()
AN_INSTANCE = ToyAlgorithm()

TOY = f"{__name__}:ToyAlgorithm"
TTTD = TTTDRecipe.objectives["slime"]
TTTD_REFERENCE = "recipes.tttd.slime.algorithm:TttdAlgorithm"


@pytest.mark.unit
def test_a_family_that_the_recipe_provides_resolves_to_its_class() -> None:
    for family in ("tttd", "openclawrl", "sdft", "sdpo"):
        assert resolve_loss_family(family, SLIME_OBJECTIVES).loss_type == "custom_loss"
    assert resolve_loss_family("sao", SLIME_OBJECTIVES).loss_type == "policy_loss"
    # A reference resolves to one instance in a process; the recipe's name resolves to that instance too.
    assert resolve_loss_family("tttd", TTTD) is resolve_loss_family(TTTD_REFERENCE)
    # The class must declare the name that the recipe gives it.
    misnamed = RecipeObjectives(loss_families={"other": TOY})
    with pytest.raises(UnknownLossFamilyError, match="whose loss_family is 'toy'"):
        resolve_loss_family("other", misnamed)


@pytest.mark.unit
def test_a_built_in_family_resolves_without_a_recipe_declaration() -> None:
    assert set(BUILTIN_LOSS_FAMILIES) == {"importance_sampling", "sft", "slime"}
    assert resolve_loss_family("sft").loss_type == "sft_loss"
    assert resolve_loss_family("importance_sampling").loss_type == "custom_loss"
    assert resolve_loss_family("slime").loss_type == "policy_loss"
    assert loss_family_reference("sft") == "reef.train.slime_backend.sft:SftAlgorithm"
    # The recipe's name comes first, then the built-in one.
    assert loss_family_reference("tttd", TTTD) == TTTD_REFERENCE
    assert loss_family_reference("sft", TTTD) == "reef.train.slime_backend.sft:SftAlgorithm"


@pytest.mark.unit
def test_a_class_reference_resolves_without_a_recipe_declaration() -> None:
    spec = resolve_loss_family(TOY)
    assert isinstance(spec, ToyAlgorithm)
    assert resolve_loss_family(TOY) is spec
    assert loss_family_reference(TOY) == TOY
    # A reference makes no name: the family's own name stays unknown.
    with pytest.raises(UnknownLossFamilyError, match="unsupported Slime loss family 'toy'"):
        resolve_loss_family("toy")

    with pytest.raises(UnknownLossFamilyError, match="cannot import loss family"):
        resolve_loss_family("no.such.module:ALGORITHM")
    # A reference names a class; an instance and the abstract base are refused.
    for attribute in ("NOT_A_SPEC", "AN_INSTANCE"):
        with pytest.raises(UnknownLossFamilyError, match="must name a class that inherits SlimeAlgorithm"):
            resolve_loss_family(f"{__name__}:{attribute}")
    with pytest.raises(UnknownLossFamilyError, match="names an abstract class"):
        resolve_loss_family("reef.train.slime_backend.algorithm:SlimeAlgorithm")
    with pytest.raises(UnknownLossFamilyError, match=r"must be 'package\.module:ClassName'"):
        resolve_loss_family(":ALGORITHM")
    with pytest.raises(UnknownLossFamilyError, match="non-empty loss_family"):
        resolve_loss_family(f"{__name__}:UnnamedAlgorithm")


@pytest.mark.unit
def test_an_unknown_family_lists_the_names_of_the_recipe_and_the_built_ins() -> None:
    with pytest.raises(
        UnknownLossFamilyError,
        match=(
            r"unsupported Slime loss family 'missing': the recipe provides tttd; "
            r"the built-in ones are importance_sampling, sft, slime; or name a 'package\.module:SPEC' class"
        ),
    ):
        resolve_loss_family("missing", TTTD)
    with pytest.raises(UnknownLossFamilyError, match="the recipe provides none"):
        resolve_loss_family("tttd")
    assert loss_family_reference("missing", TTTD) is None


@pytest.mark.unit
def test_sft_spec_refuses_advantages_instead_of_silently_dropping_them() -> None:
    from reef.train.slime_backend.data_builder import to_slime_rollout_data

    sample = ["a", [10, 11, 12], [1, 1], [], 0.5]
    payload = {
        "samples": [sample],
        "rollout_ids": [0],
        "external_step_sizes": [1],
        "loss": "sft",
        "advantages": [0.5],
    }

    # A reward-weighted-SFT author must hear that sft trains unweighted and
    # where the weighted objective lives, not train silently unweighted.
    with pytest.raises(ValueError, match="sft ignores advantages"):
        to_slime_rollout_data(payload, NO_RECIPE_OBJECTIVES)
    with pytest.raises(ValueError, match="use a loss family that reads advantages"):
        to_slime_rollout_data(payload, NO_RECIPE_OBJECTIVES)

    del payload["advantages"]
    assert to_slime_rollout_data(payload, NO_RECIPE_OBJECTIVES)["loss"] == "sft"


@pytest.mark.unit
def test_common_spec_validation_owns_loss_and_logprob_requirements() -> None:
    pg = resolve_loss_family("pg", SLIME_OBJECTIVES)
    pg.validate_backend_args(SimpleNamespace(loss_type="policy_loss", use_rollout_logprobs=False))

    with pytest.raises(RuntimeError, match="loss-type policy_loss"):
        pg.validate_backend_args(SimpleNamespace(loss_type="sft_loss", use_rollout_logprobs=False))
    # Serving returns no log-probabilities, so the actor computes the old-policy ones.
    with pytest.raises(RuntimeError, match="remove --use-rollout-logprobs"):
        pg.validate_backend_args(SimpleNamespace(loss_type="policy_loss", use_rollout_logprobs=True))


@pytest.mark.unit
def test_openclawrl_validation_refuses_a_diverged_old_actor() -> None:
    # The OPD branch's old-policy log-probs come from the current actor
    # forward, so any configuration where old and current diverge is refused
    # at validation time, before a worker boots.
    topk = resolve_loss_family("openclawrl", SLIME_OBJECTIVES)
    accepted = {"loss_type": "custom_loss", "num_steps_per_rollout": 1, "keep_old_actor": False}
    topk.validate_backend_args(SimpleNamespace(**accepted))

    with pytest.raises(RuntimeError, match="num-steps-per-rollout"):
        topk.validate_backend_args(SimpleNamespace(**{**accepted, "num_steps_per_rollout": 2}))
    with pytest.raises(RuntimeError, match="keep-old-actor"):
        topk.validate_backend_args(SimpleNamespace(**{**accepted, "keep_old_actor": True}))


@pytest.mark.unit
def test_openclawrl_knobs_travel_from_argv_onto_args() -> None:
    # The objective reads its knobs off args by name, so the parse -> stamp
    # path is what keeps a Megatron actor from silently running a default.
    from recipes.openclawrl.slime.algorithm import OpenclawrlSettings

    topk = resolve_loss_family("openclawrl", SLIME_OBJECTIVES)
    settings, remaining = topk.parse_driver_options(
        [
            "--openclawrl-w-rl=0.5",
            "--openclawrl-w-opd=2.0",
            "--openclawrl-adv-diff-clip=0.25",
            "--openclawrl-hint-selection=shortest",
            "--openclawrl-subset-mode=teacher",
            "--openclawrl-topk=8",
            "--loss-type",
            "custom_loss",
        ]
    )

    assert settings == OpenclawrlSettings(
        w_rl=0.5,
        w_opd=2.0,
        adv_diff_clip=0.25,
        hint_selection="shortest",
        subset_mode="teacher",
        topk=8,
    )
    assert remaining == ["--loss-type", "custom_loss"]

    args = SimpleNamespace()
    topk.apply_driver_options(args, settings)
    assert args.loss_family == "openclawrl"
    assert (args.openclawrl_w_rl, args.openclawrl_w_opd, args.openclawrl_adv_diff_clip) == (0.5, 2.0, 0.25)
    assert (args.openclawrl_hint_selection, args.openclawrl_subset_mode) == ("shortest", "teacher")
    assert args.openclawrl_topk == 8

    # The deprecated --openclaw-topk-* spellings still parse; an argv naming
    # none of them stamps the paper defaults rather than leaving args bare.
    legacy, _ = topk.parse_driver_options(["--openclaw-topk-subset-mode=overlap"])
    assert legacy.subset_mode == "overlap"
    defaults = SimpleNamespace()
    topk.apply_driver_options(defaults, None)
    assert defaults.openclawrl_w_rl == 1.0
    assert defaults.openclawrl_hint_selection == "sequence_optimal"
    assert defaults.openclawrl_topk == 4

    # The driver forwards the parsed Settings into bind on every real boot.
    assert topk.bind(settings) is topk
    with pytest.raises(TypeError, match="OpenclawrlSettings"):
        topk.bind(SimpleNamespace(teacher_url="http://teacher"))


@pytest.mark.unit
@pytest.mark.parametrize("name", ["w_rl", "w_opd", "adv_diff_clip"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "1.0", None])
def test_openclawrl_rejects_non_finite_numeric_settings(name, value) -> None:
    from recipes.openclawrl.slime.algorithm import OpenclawrlSettings

    with pytest.raises(ValueError, match=name):
        OpenclawrlSettings(**{name: value})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hint_selection", "greedy"),
        ("hint_selection", ""),
        ("subset_mode", "hybrid"),
        ("subset_mode", ""),
        ("topk", 0),
        ("topk", True),
        ("topk", 2.0),
    ],
)
def test_openclawrl_rejects_unknown_choices_and_a_bad_topk(name, value) -> None:
    from recipes.openclawrl.slime.algorithm import OpenclawrlSettings

    with pytest.raises(ValueError, match=name):
        OpenclawrlSettings(**{name: value})


@pytest.mark.unit
def test_openclawrl_settings_validate_on_the_cli_path_too() -> None:
    # argparse converts "nan" to a float without complaint, so the dataclass
    # is the layer that has to refuse it on both construction paths.
    topk = resolve_loss_family("openclawrl", SLIME_OBJECTIVES)
    with pytest.raises(ValueError, match="w_rl"):
        topk.parse_driver_options(["--openclawrl-w-rl=nan"])
    with pytest.raises(ValueError, match="adv_diff_clip"):
        topk.parse_driver_options(["--openclawrl-adv-diff-clip=inf"])


@pytest.mark.unit
def test_openclawrl_keeps_valid_configurations() -> None:
    from recipes.openclawrl.slime.algorithm import OpenclawrlSettings

    assert OpenclawrlSettings() == OpenclawrlSettings(
        w_rl=1.0,
        w_opd=1.0,
        adv_diff_clip=1.0,
        hint_selection="sequence_optimal",
        subset_mode="student",
        topk=4,
    )
    disabled = OpenclawrlSettings(w_rl=0.0, w_opd=-0.5, adv_diff_clip=-1.0)
    assert disabled.adv_diff_clip == -1.0


@pytest.mark.unit
def test_bound_algo_rejects_payload_for_a_different_loss_family() -> None:
    algo = resolve_loss_family("pg", SLIME_OBJECTIVES).bind()

    with pytest.raises(ValueError, match="received payload loss"):
        algo.validate_payload({"loss": "sft"})


@pytest.mark.unit
def test_sao_algo_owns_critic_actor_schedule() -> None:
    algo = resolve_loss_family("sao", SLIME_OBJECTIVES).bind(critic_steps_per_actor=2, critic_only_steps=0)
    actor = _Group([{"actor": True}])
    critic = _Group([{"values": [0.25]}])

    result = algo.train(
        3,
        "packed",
        actor_group=actor,
        critic_group=critic,
        resolve=_resolve,
    )

    assert len(critic.calls) == 2
    assert actor.calls == [(3, "packed", [{"values": [0.25]}])]
    assert result.worker_results == [{"actor": True}]
    assert result.durable_metrics == {"sao/critic_updates": 2, "sao/actor_trained": 1}


@pytest.mark.unit
def test_sao_schedule_supports_warmup_and_validates_configuration() -> None:
    schedule = SaoSchedule(critic_steps_per_actor=2, critic_only_steps=2)

    assert schedule.plan(0).train_actor is False
    assert schedule.plan(1).train_actor is False
    assert schedule.plan(2).train_actor is True
    with pytest.raises(ValueError, match="critic_steps_per_actor"):
        SaoSchedule(critic_steps_per_actor=0)
    with pytest.raises(ValueError, match="critic_only_steps"):
        SaoSchedule(critic_only_steps=-1)
    with pytest.raises(ValueError, match="rollout_index"):
        schedule.plan(-1)


@pytest.mark.unit
def test_sao_rollout_metrics_count_the_producing_artifacts_and_clamp_clock_skew() -> None:
    sao = resolve_loss_family("sao", SLIME_OBJECTIVES)
    # A sample without a producing artifact does not count.
    rollout_data = {
        "producing_artifact_ids": ["artifact-3", "artifact-7", "artifact-3", None],
        "rollout_created_ats": [time.time() - 2.5, time.time() + 60.0],
        "response_lengths": [4, 4],
        "loss_masks": [[1, 1, 1, 0], [1, 1, 1, 1]],
    }
    metrics = sao.rollout_metrics(rollout_data)
    assert metrics["sao/producing_artifacts"] == 2
    assert metrics["sao/effective_token_rate"] == 7 / 8
    assert metrics["sao/queue_age_s_max"] >= 2.0
    # A creation time ahead of this clock counts as age zero, not a negative age.
    assert 1.0 <= metrics["sao/queue_age_s_mean"] < metrics["sao/queue_age_s_max"]


@pytest.mark.unit
def test_sao_config_freezes_critic_attention_only_for_moe() -> None:
    sao = resolve_loss_family("sao", SLIME_OBJECTIVES)

    moe_critic = SimpleNamespace(num_experts=8)
    sao.configure_critic_args(moe_critic)
    patterns = moe_critic.freeze_params_name_list
    assert patterns == [CRITIC_ATTENTION_PARAM_PATTERN]
    assert any(re.search(pattern, "decoder.layers.0.self_attention.linear_qkv.weight") for pattern in patterns)
    assert not any(re.search(pattern, "decoder.layers.0.mlp.router.weight") for pattern in patterns)

    dense_critic = SimpleNamespace(num_experts=0)
    sao.configure_critic_args(dense_critic)
    assert not getattr(dense_critic, "freeze_params_name_list", None)


# ---------------------------------------------------------------------------
# Family conformance: the layout and naming conventions documented in
# reef/train/slime_backend/algorithm.py.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ADAPTERS_ROOT = _REPO_ROOT / "reef" / "train" / "slime_backend" / "reef_adapters"
_BUNDLED_FAMILIES = ("opd", "openclawrl", "sao", "sdft", "sdpo", "tttd")
#: Deprecated flag spellings allowed alongside the canonical --<pkg>-* form.
_DEPRECATED_FLAG_PREFIXES = ("--openclaw-topk-",)
#: Argument of a worker function -> required function name for package <pkg>.
_OBJECTIVE_ENTRY_NAMES = {
    "custom_loss_function_path": "{pkg}_loss",
    "custom_pg_loss_function_path": "{pkg}_loss",
    "custom_advantage_function_path": "{pkg}_advantages",
    "reef_actor_init_hook_path": "{pkg}_actor_init",
    "reef_actor_pre_train_hook_path": "{pkg}_actor_pre_train",
}
_EXPECTED_OBJECTIVE_CHANNELS = {
    "opd": frozenset({"custom_loss_function_path", "reef_actor_pre_train_hook_path"}),
    "openclawrl": frozenset(
        {
            "custom_advantage_function_path",
            "custom_loss_function_path",
            "reef_actor_init_hook_path",
            "reef_actor_pre_train_hook_path",
        }
    ),
    "sao": frozenset({"custom_advantage_function_path", "custom_pg_loss_function_path"}),
    "sdft": frozenset({"custom_loss_function_path", "reef_actor_pre_train_hook_path"}),
    "sdpo": frozenset({"custom_loss_function_path", "reef_actor_pre_train_hook_path"}),
    "tttd": frozenset({"custom_advantage_function_path", "custom_loss_function_path"}),
}


def _family_package_name(loss_family: str) -> str:
    """The name a family's classes, flags and settings are spelled after.

    Every cookbook family is spelled after its canonical loss-family name and
    lives in its own method package.
    """
    return resolve_loss_family(loss_family, SLIME_OBJECTIVES).loss_family


def _module_source_file(module_name: str) -> Path:
    """The source file of a module of the repository: a package's ``__init__.py``, else ``<module>.py``.

    Derived from the module name, not ``__file__``, so the contracts read the
    repository sources even when the suite runs against an installed wheel.
    """
    path = _REPO_ROOT.joinpath(*module_name.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def _family_spec_file(loss_family: str) -> Path:
    """The source file of the module that defines a family's spec class."""
    return _module_source_file(type(resolve_loss_family(loss_family, SLIME_OBJECTIVES)).__module__)


def _family_package_dir(loss_family: str) -> Path:
    """The source directory holding a family's spec module and its worker module."""
    return _family_spec_file(loss_family).parent


def _family_worker_file(loss_family: str) -> Path:
    """The source file of a family's worker module: the one that ``worker_module`` names, else ``objective.py``
    beside the spec module."""
    return _module_source_file(resolve_loss_family(loss_family, SLIME_OBJECTIVES).worker_module_path())


def _family_source_files() -> list[Path]:
    """Every cookbook family's source files."""
    files: set[Path] = set()
    for family in _BUNDLED_FAMILIES:
        files.update(_family_package_dir(family).rglob("*.py"))
    return sorted(files)


@pytest.mark.unit
def test_family_packages_never_import_the_adapter_layer() -> None:
    # The dependency points one way: reef_adapters consumes the registry and
    # the SlimeAlgorithm interface; no family package may reach back into the
    # adapter layer.
    # Every import spelling counts: ``from pkg import reef_adapters`` names the
    # module in the alias, and a relative import is resolved against the
    # package so ``from ....reef_adapters import x`` cannot slip through.
    offenders: list[str] = []
    for path in _family_source_files():
        package = ".".join(path.parent.relative_to(_REPO_ROOT).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    base = ".".join(parts[: len(parts) - node.level + 1])
                    module = f"{base}.{node.module}" if node.module else base
                else:
                    module = node.module or ""
                targets = [f"{module}.{alias.name}" for alias in node.names]
            offenders.extend(
                f"{path.relative_to(_REPO_ROOT)}: {target}" for target in targets if "reef_adapters" in target
            )
    assert offenders == []


@pytest.mark.unit
def test_adapter_layer_never_compares_against_a_family_name() -> None:
    # The adapter layer stays family-blind: per-family behavior rides the
    # spec's declared attributes, never a family name in code. Scanning every
    # string constant rather than just ``==``/``!=`` operands is what makes
    # this hold for the natural multi-family spellings too — ``in {...}``,
    # dispatch dicts, ``match``/``case``, ``startswith`` — and it costs
    # nothing: the tree has no such literal today. Docstrings and comments are
    # free to name families (a docstring is an Expr, not a bare Constant).
    named = {*_BUNDLED_FAMILIES, *(_family_package_name(family) for family in _BUNDLED_FAMILIES)}
    offenders: list[str] = []
    for path in sorted(_ADAPTERS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in docstrings:
                continue
            if isinstance(node.value, str) and node.value in named:
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno} names family {node.value!r}")
    assert offenders == []


@pytest.mark.unit
def test_family_flags_carry_the_package_prefix() -> None:
    # Every option string a family registers starts with --<pkg>-; the
    # whitelisted deprecated aliases are tolerated next to a canonical flag.
    offenders: list[str] = []
    for family in _BUNDLED_FAMILIES:
        pkg = _family_package_name(family)
        canonical = f"--{pkg}-"
        for path in sorted(_family_package_dir(family).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                    continue
                if node.func.attr != "add_argument":
                    continue
                for argument in node.args:
                    if not (isinstance(argument, ast.Constant) and isinstance(argument.value, str)):
                        continue
                    flag = argument.value
                    if not flag.startswith("--"):
                        continue
                    if flag.startswith(canonical) or flag.startswith(_DEPRECATED_FLAG_PREFIXES):
                        continue
                    offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno} {flag}")
    assert offenders == []


@pytest.mark.unit
def test_spec_and_settings_class_names_follow_the_package() -> None:
    for family in _BUNDLED_FAMILIES:
        spec = resolve_loss_family(family, SLIME_OBJECTIVES)
        pkg = _family_package_name(family)
        assert type(spec).__name__ == f"{pkg.capitalize()}Algorithm", family
        package = importlib.import_module(type(spec).__module__)
        # The family's own settings class; a thin family on the distillation base imports the base's too.
        settings_names = [
            name
            for name, value in vars(package).items()
            if name.endswith("Settings") and isinstance(value, type) and value.__module__ == package.__name__
        ]
        assert settings_names in ([], [f"{pkg.capitalize()}Settings"]), family


@pytest.mark.unit
@pytest.mark.parametrize("family", _BUNDLED_FAMILIES)
def test_objective_entry_points_are_named_by_channel(family: str) -> None:
    pkg = _family_package_name(family)
    spec = resolve_loss_family(family, SLIME_OBJECTIVES)

    # The functions that the class names: each one is a function of the module that its reference names. The
    # test reads the source, as the training service imports no worker module.
    named: dict[str, str] = {}
    for attribute, reference in spec.worker_functions().items():
        module_name, _, function_name = reference.partition(":")
        module_tree = ast.parse(_module_source_file(module_name).read_text(encoding="utf-8"))
        defined = {node.name for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        assert function_name in defined, (family, attribute, reference)
        named[WORKER_FUNCTION_ARGUMENTS[attribute]] = function_name

    # The older form: the functions that the worker module registers with ``@worker_hook``.
    registered: dict[str, str] = {}
    objective_path = _family_worker_file(family)
    if objective_path.exists():
        tree = ast.parse(objective_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "worker_hook"
                    and len(decorator.args) == 1
                    and isinstance(decorator.args[0], ast.Constant)
                    and isinstance(decorator.args[0].value, str)
                ):
                    continue
                channel = decorator.args[0].value
                assert channel not in registered, (family, channel)
                registered[channel] = node.name

    # A family gives each function in one form.
    assert not named.keys() & registered.keys(), family
    functions = {**registered, **named}
    assert functions.keys() == _EXPECTED_OBJECTIVE_CHANNELS[family], family

    assert frozenset(spec.required_objective_hooks) == _EXPECTED_OBJECTIVE_CHANNELS[family], family
    if spec.loss_type == "custom_loss":
        assert "custom_loss_function_path" in functions, family
    if spec.uses_pg_loss_primitive:
        assert "custom_pg_loss_function_path" in functions, family

    for channel, fn_name in functions.items():
        assert fn_name == _OBJECTIVE_ENTRY_NAMES[channel].format(pkg=pkg), (channel, fn_name)


@pytest.fixture
def write_module(monkeypatch, tmp_path):
    """Write the source of a module that a worker of the test imports by name. The module leaves the process,
    and the registry of the older form, when the test ends."""
    names: list[str] = []

    def write(name: str, source: str) -> None:
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        names.append(name)

    monkeypatch.syspath_prepend(tmp_path)
    yield write
    for name in names:
        sys.modules.pop(name, None)
        WORKER_HOOKS.pop(name, None)


TOY_WORKER_FUNCTIONS = (
    "def toy_objective_loss(args, batch, logits, sum_of_sample_mean):\n"
    "    return None\n"
    "\n"
    "def toy_objective_actor_pre_train(actor, rollout_data):\n"
    "    return None\n"
)


@pytest.mark.unit
def test_a_worker_sets_the_path_of_each_function_that_the_class_names(write_module) -> None:
    assert NamedFunctionsToyAlgorithm.worker_functions() == {
        "before_step": "toy_named_functions:toy_objective_actor_pre_train",
        "loss": "toy_named_functions:toy_objective_loss",
    }
    # The module has no decorator and the class names no worker module.
    write_module("toy_named_functions", TOY_WORKER_FUNCTIONS)
    args = SimpleNamespace(loss_family="toy_objective", loss_family_ref=f"{__name__}:NamedFunctionsToyAlgorithm")

    resolve_objective_paths(args)

    # Slime loads a function by its dotted path.
    assert args.custom_loss_function_path == "toy_named_functions.toy_objective_loss"
    assert args.reef_actor_pre_train_hook_path == "toy_named_functions.toy_objective_actor_pre_train"
    assert "toy_named_functions" not in WORKER_HOOKS

    # A job of another family clears the paths of the five kinds of worker function.
    reset_objective_paths(args)
    assert [vars(args)[argument] for argument in WORKER_FUNCTION_ARGUMENTS.values()] == [None] * 5


@pytest.mark.unit
def test_a_function_that_the_class_names_replaces_a_registered_one(write_module) -> None:
    write_module(
        "toy_both_forms",
        "from reef.train.slime_backend.algorithm import worker_hook\n"
        "\n"
        "@worker_hook('custom_loss_function_path')\n"
        "def registered_loss(args, batch, logits, sum_of_sample_mean):\n"
        "    return None\n"
        "\n"
        "@worker_hook('reef_actor_pre_train_hook_path')\n"
        "def toy_objective_actor_pre_train(actor, rollout_data):\n"
        "    return None\n"
        "\n"
        "def toy_objective_loss(args, batch, logits, sum_of_sample_mean):\n"
        "    return None\n",
    )
    args = SimpleNamespace(loss_family="toy_objective", loss_family_ref=f"{__name__}:BothFormsToyAlgorithm")

    resolve_objective_paths(args)

    # The class names the loss: its reference wins over the decorator of the same argument.
    assert WORKER_HOOKS["toy_both_forms"]["custom_loss_function_path"] == "registered_loss"
    assert args.custom_loss_function_path == "toy_both_forms.toy_objective_loss"
    # The class names no function before the step: the registered one stays.
    assert args.reef_actor_pre_train_hook_path == "toy_both_forms.toy_objective_actor_pre_train"


@pytest.mark.unit
@pytest.mark.parametrize(
    "reference",
    [
        "recipes.toy.slime.worker.toy_loss",
        "recipes.toy.slime.worker:",
        ":toy_loss",
        "recipes.toy.slime.worker:Losses.toy_loss",
        "recipes/toy/slime/worker.py:toy_loss",
        len,
    ],
)
def test_a_class_with_a_malformed_function_reference_is_refused_when_it_is_defined(reference: object) -> None:
    with pytest.raises(TypeError, match=r"Malformed\.before_step must be a 'package\.module:function' reference"):

        class Malformed(_TestAlgorithm):
            before_step = reference


@pytest.mark.unit
def test_only_a_worker_imports_a_function_that_the_class_names(monkeypatch, write_module) -> None:
    # The training service resolves the family and reads its references: it imports no module of a function.
    reference = f"{__name__}:MissingModuleToyAlgorithm"
    spec = resolve_loss_family(reference)
    assert spec.worker_functions() == {"loss": "toy_module_that_does_not_exist:toy_objective_loss"}

    # A worker imports each function at its start. The error names the class, the attribute and the reference.
    with pytest.raises(
        RuntimeError,
        match=(
            r"MissingModuleToyAlgorithm\.loss names 'toy_module_that_does_not_exist:toy_objective_loss', which the "
            r"worker cannot import: No module named 'toy_module_that_does_not_exist'"
        ),
    ):
        resolve_objective_paths(SimpleNamespace(loss_family="toy_objective", loss_family_ref=reference))

    # The module imports, and holds no function of that name.
    write_module("toy_named_functions", TOY_WORKER_FUNCTIONS)
    monkeypatch.setattr(NamedFunctionsToyAlgorithm, "loss", "toy_named_functions:toy_objective_los")
    with pytest.raises(
        RuntimeError,
        match=r"NamedFunctionsToyAlgorithm\.loss names 'toy_named_functions:toy_objective_los', which the worker",
    ):
        resolve_objective_paths(
            SimpleNamespace(loss_family="toy_objective", loss_family_ref=f"{__name__}:NamedFunctionsToyAlgorithm")
        )


@pytest.mark.unit
def test_objective_resolution_only_ignores_the_missing_objective_module(monkeypatch) -> None:
    # The built-in sft family (reef.train.slime_backend.sft) declares no hooks.
    module_path = f"{type(resolve_loss_family('sft')).__module__}.objective"

    def missing_objective(name: str) -> None:
        assert name == module_path
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(importlib, "import_module", missing_objective)
    args = SimpleNamespace(loss_family="sft")
    resolve_objective_paths(args)
    assert vars(args) == {"loss_family": "sft"}


@pytest.mark.unit
def test_objective_resolution_imports_the_worker_module_that_the_family_names(monkeypatch, write_module) -> None:
    # The older form: a family names no function. Its worker module registers them with ``@worker_hook``, and the
    # family names that module in ``worker_module`` when it is not ``objective`` beside its class.
    module_name = "named_worker_module_hooks"
    write_module(
        module_name,
        "from reef.train.slime_backend.algorithm import worker_hook\n"
        "\n"
        "@worker_hook('custom_loss_function_path')\n"
        "def toy_objective_loss(args, batch, logits, sum_of_sample_mean):\n"
        "    return None\n",
    )
    monkeypatch.setattr(CustomLossToyAlgorithm, "worker_module", module_name)
    assert CustomLossToyAlgorithm.worker_module_path() == module_name
    assert CustomLossToyAlgorithm.worker_functions() == {}
    args = SimpleNamespace(loss_family="toy_objective", loss_family_ref=f"{__name__}:CustomLossToyAlgorithm")
    resolve_objective_paths(args)
    assert args.custom_loss_function_path == f"{module_name}.toy_objective_loss"

    # A family that names no module keeps the convention; SDPO names its module.
    assert ToyAlgorithm.worker_module_path() == f"{__name__}.objective"
    assert resolve_loss_family("sdpo", SLIME_OBJECTIVES).worker_module_path() == "recipes.sdpo.slime.worker"


@pytest.mark.unit
def test_objective_resolution_rejects_a_missing_required_objective_module(monkeypatch) -> None:
    module_path = "recipes.tttd.slime.worker"

    def missing_objective(name: str) -> None:
        assert name == module_path
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    # The family registers when its package imports; only its objective module is missing.
    resolve_loss_family(TTTD_REFERENCE)
    monkeypatch.setattr(importlib, "import_module", missing_objective)
    with pytest.raises(
        RuntimeError,
        match=(
            r"TttdAlgorithm names no worker function in loss, token_advantages, and its worker module "
            r"recipes\.tttd\.slime\.worker registers none: the loss family 'tttd' needs "
            r"custom_advantage_function_path, custom_loss_function_path"
        ),
    ):
        resolve_objective_paths(SimpleNamespace(loss_family="tttd", loss_family_ref=TTTD_REFERENCE))


@pytest.mark.unit
def test_objective_resolution_rejects_missing_required_hook_registrations(monkeypatch) -> None:
    # Load the spec before import_module is patched, so only the objective module's import sees the patch.
    resolve_loss_family(TTTD_REFERENCE)
    monkeypatch.setattr(importlib, "import_module", lambda _name: ModuleType("empty_objective"))
    # Another test of the process may have imported the real objective module, which registered its hooks.
    # The resolver reads the one registry object, so the test empties that object and pytest restores it.
    for registered_module in list(WORKER_HOOKS):
        monkeypatch.delitem(WORKER_HOOKS, registered_module)
    with pytest.raises(RuntimeError, match="custom_loss_function_path"):
        resolve_objective_paths(SimpleNamespace(loss_family="tttd", loss_family_ref=TTTD_REFERENCE))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("family_class", "required_channel"),
    [
        ("CustomLossToyAlgorithm", "custom_loss_function_path"),
        ("PgPrimitiveToyAlgorithm", "custom_pg_loss_function_path"),
    ],
)
def test_objective_resolution_derives_core_hook_requirements(
    monkeypatch, family_class: str, required_channel: str
) -> None:
    reference = f"{__name__}:{family_class}"
    # Load the spec before import_module is patched, so only the objective module's import sees the patch.
    resolve_loss_family(reference)
    monkeypatch.setattr(importlib, "import_module", lambda _name: ModuleType("empty_objective"))
    for registered_module in list(WORKER_HOOKS):
        monkeypatch.delitem(WORKER_HOOKS, registered_module)
    with pytest.raises(RuntimeError, match=required_channel):
        resolve_objective_paths(SimpleNamespace(loss_family="toy_objective", loss_family_ref=reference))


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("No module named 'worker_dependency'", name="worker_dependency"),
        ImportError("objective module raised an import error"),
    ],
)
def test_objective_resolution_propagates_nested_import_failures(monkeypatch, error: ImportError) -> None:
    def broken_objective(_name: str) -> None:
        raise error

    # Load the spec before import_module is patched, so only the objective module's import sees the patch.
    resolve_loss_family(TTTD_REFERENCE)
    monkeypatch.setattr(importlib, "import_module", broken_objective)
    with pytest.raises(type(error), match=str(error)):
        resolve_objective_paths(SimpleNamespace(loss_family="tttd", loss_family_ref=TTTD_REFERENCE))


@pytest.mark.unit
def test_family_spec_modules_stay_driver_side() -> None:
    # The spec module is the driver-side half of a family package: the driver
    # imports it without the GPU stack, so no torch/megatron/slime imports at
    # any scope. The worker module and the modules that only its hooks
    # import are worker side.
    offenders: list[str] = []
    for family in _BUNDLED_FAMILIES:
        path = _family_spec_file(family)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                targets = [node.module or ""]
            offenders.extend(
                f"{path.relative_to(_REPO_ROOT)}: {target}"
                for target in targets
                if target.split(".", 1)[0] in {"torch", "megatron", "slime"}
            )
    assert offenders == []


@pytest.mark.unit
@pytest.mark.parametrize("family", _BUNDLED_FAMILIES)
def test_response_aligned_keys_declare_their_dtype(family: str) -> None:
    # The worker slices these per response token with the declared dtype, so
    # a key without one would fail at the first batch instead of at boot.
    spec = resolve_loss_family(family, SLIME_OBJECTIVES)
    missing = set(spec.response_aligned_keys) - set(spec.rollout_tensor_dtypes)
    assert not missing, f"{family} declares {sorted(missing)} response-aligned without a dtype"


@pytest.mark.unit
def test_dotted_family_reference_survives_a_fresh_worker_process(tmp_path) -> None:
    # The recipe's declaration does not travel with args: a worker process that
    # only sees the canonical name of a recipe's family cannot resolve it.
    # loss_family_ref carries the import path across.
    import subprocess

    package = tmp_path / "toy_worker_family"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from reef.train.slime_backend.algorithm import SlimeAlgorithm\n"
        "\n"
        "class ToyWorkerAlgorithm(SlimeAlgorithm):\n"
        "    loss_family = 'toy_worker'\n"
        "    loss_type = 'sft_loss'\n"
        "\n"
        "    def validate_specific_args(self, args, source):\n"
        "        return None\n",
        encoding="utf-8",
    )
    script = (
        "from argparse import Namespace\n"
        "from reef.train.slime_backend.loss_families import (\n"
        "    UnknownLossFamilyError, resolve_args_loss_family, resolve_objective_paths\n"
        ")\n"
        "try:\n"
        "    resolve_args_loss_family(Namespace(loss_family='toy_worker'))\n"
        "    print('canonical:resolved')\n"
        "except UnknownLossFamilyError:\n"
        "    print('canonical:unknown')\n"
        "args = Namespace(loss_family='toy_worker', loss_family_ref='toy_worker_family:ToyWorkerAlgorithm')\n"
        "print('ref:' + resolve_args_loss_family(args).loss_family)\n"
        "resolve_objective_paths(args)\n"
        "print('objective:ok')\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH", "")])),
    }
    result = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=env)
    assert result.stdout.split() == ["canonical:unknown", "ref:toy_worker", "objective:ok"]
