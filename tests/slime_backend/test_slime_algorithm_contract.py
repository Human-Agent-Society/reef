"""Lightweight tests for the resolution of Slime loss families and the bridge policies."""

from __future__ import annotations

import ast
import importlib
import os
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.objectives import SLIME_ALGORITHMS

from reef.train.slime_backend.objectives.base import WORKER_FUNCTION_ARGUMENTS, SlimeAlgorithm, module_level_names
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    UnknownLossFamilyError,
    family_of_reference,
    loss_family_reference,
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

    before_train = "toy_named_functions:toy_objective_actor_pre_train"
    loss = "toy_named_functions:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


class MissingModuleToyAlgorithm(_TestAlgorithm):
    """A family that names a function of a module that has no source file."""

    loss = "toy_module_that_does_not_exist:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


class BrokenModuleToyAlgorithm(_TestAlgorithm):
    """A family that names a function of a module whose source defines it, and whose import fails."""

    loss = "toy_broken_worker:toy_objective_loss"

    def __init__(self):
        super().__init__(loss_family="toy_objective", loss_type="custom_loss")


NOT_A_SPEC = object()
AN_INSTANCE = ToyAlgorithm()

TOY = f"{__name__}:ToyAlgorithm"


def cookbook_family(name: str) -> SlimeAlgorithm:
    """The family of a cookbook algorithm or of the test family ``pg``, by its name; else the built-in ``name``."""
    return resolve_loss_family(SLIME_ALGORITHMS.get(name, name))


@pytest.mark.property
def test_each_built_in_family_resolves_by_its_name_and_trains_its_loss_type() -> None:
    loss_types = {
        "importance_sampling": "custom_loss",
        "sft": "sft_loss",
        "slime": "policy_loss",
        "sao": "policy_loss",
        "sdft": "custom_loss",
        "opd": "custom_loss",
        "opsd": "custom_loss",
        "sdpo": "custom_loss",
        "tttd": "custom_loss",
        "openclawrl": "custom_loss",
    }
    assert {name: resolve_loss_family(name).loss_type for name in BUILTIN_LOSS_FAMILIES} == loss_types
    for name, reference in BUILTIN_LOSS_FAMILIES.items():
        # The name and the reference of its class give one instance in a process, which the driver stamps by name.
        assert resolve_loss_family(reference) is resolve_loss_family(name)
        assert loss_family_reference(resolve_loss_family(name)) == name


@pytest.mark.integration
def test_a_class_reference_resolves_without_any_table() -> None:
    spec = resolve_loss_family(TOY)
    assert isinstance(spec, ToyAlgorithm)
    assert resolve_loss_family(TOY) is spec
    assert loss_family_reference(spec) == TOY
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
        resolve_loss_family("reef.train.slime_backend.objectives.base:SlimeAlgorithm")
    with pytest.raises(UnknownLossFamilyError, match=r"must be 'package\.module:ClassName'"):
        resolve_loss_family(":ALGORITHM")
    with pytest.raises(UnknownLossFamilyError, match="non-empty loss_family"):
        resolve_loss_family(f"{__name__}:UnnamedAlgorithm")


@pytest.mark.property
def test_an_unknown_family_lists_the_built_in_names() -> None:
    expected = ", ".join(sorted(BUILTIN_LOSS_FAMILIES))
    for name in ("missing", *(f"{family}_missing" for family in BUILTIN_LOSS_FAMILIES)):
        with pytest.raises(UnknownLossFamilyError) as error:
            resolve_loss_family(name)
        assert str(error.value) == (
            f"unsupported Slime loss family '{name}': the built-in ones are {expected}; or name a 'package.module:SPEC' class"
        )


@pytest.mark.property
def test_sft_and_grouped_pg_have_opposite_advantage_contracts() -> None:
    from reef.train.slime_backend.preparation import to_slime_rollout_data

    for count in range(1, 5):
        samples = [[str(i), [10, 11, 12], [1, 1], [], 0.5] for i in range(count)]
        payload = {"samples": samples, "rollout_ids": list(range(count)), "external_step_sizes": [count]}
        advantages = [0.5 - i for i in range(count)]
        sft = {**payload, "loss": "sft"}
        pg = {**payload, "loss": "pg"}
        with pytest.raises(ValueError, match=r"(?s)sft ignores advantages.*use a loss family that reads advantages"):
            to_slime_rollout_data({**sft, "advantages": advantages}, cookbook_family("sft"))
        assert to_slime_rollout_data(sft, cookbook_family("sft"))["loss"] == "sft"
        with pytest.raises(ValueError, match="requires one Reef advantage per sample"):
            to_slime_rollout_data(pg, cookbook_family("pg"))
        data = to_slime_rollout_data({**pg, "advantages": advantages}, cookbook_family("pg"))
        assert data["advantages"] == [[weight, weight] for weight in advantages]


@pytest.mark.property
@pytest.mark.parametrize("family, expected_loss", [("pg", "policy_loss"), ("openclawrl", "custom_loss")])
def test_backend_validation_matches_the_loss_and_source_of_old_probabilities(family, expected_loss):
    spec = cookbook_family(family)
    for loss, use_rollout, keep_old, steps in product(
        ("policy_loss", "sft_loss", "custom_loss"), (False, True), (False, True), (None, 1, 2)
    ):
        args = SimpleNamespace(
            loss_type=loss,
            use_rollout_logprobs=use_rollout,
            keep_old_actor=keep_old,
            num_steps_per_rollout=steps,
        )
        if loss != expected_loss:
            refusal = f"loss-type {expected_loss}"
        elif use_rollout:
            refusal = "remove --use-rollout-logprobs"
        elif family == "openclawrl" and steps == 2:
            refusal = "num-steps-per-rollout"
        elif family == "openclawrl" and keep_old:
            refusal = "keep-old-actor"
        else:
            spec.validate_backend_args(args)
            continue
        with pytest.raises(RuntimeError, match=refusal):
            spec.validate_backend_args(args)


@pytest.mark.integration
def test_openclawrl_knobs_travel_from_argv_onto_args() -> None:
    # The objective reads its knobs off args by name, so the parse -> stamp
    # path is what keeps a Megatron actor from silently running a default.
    from reef.train.slime_backend.objectives.openclawrl.algorithm import OpenclawrlSettings

    topk = cookbook_family("openclawrl")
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

    # An argv naming none of the options stamps the paper defaults rather than leaving args bare.
    defaults = SimpleNamespace()
    topk.apply_driver_options(defaults, None)
    assert vars(defaults) == {
        "loss_family": "openclawrl",
        "openclawrl_w_rl": 1.0,
        "openclawrl_w_opd": 1.0,
        "openclawrl_adv_diff_clip": 1.0,
        "openclawrl_hint_selection": "sequence_optimal",
        "openclawrl_subset_mode": "student",
        "openclawrl_topk": 4,
    }
    # A weight of zero or less and a negative clip are valid settings.
    OpenclawrlSettings(w_rl=0.0, w_opd=-0.5, adv_diff_clip=-1.0)

    # The driver forwards the parsed Settings into bind on every real boot.
    assert topk.bind(settings) is topk
    with pytest.raises(TypeError, match="OpenclawrlSettings"):
        topk.bind(SimpleNamespace(teacher_url="http://teacher"))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "value"),
    [
        # These fields share a numeric domain. Exercise each one with a non-finite and a non-numeric value.
        ("w_rl", float("nan")),
        ("w_opd", float("inf")),
        ("adv_diff_clip", float("-inf")),
        ("w_rl", True),
        ("w_opd", "1.0"),
        ("adv_diff_clip", None),
        ("hint_selection", "greedy"),
        ("hint_selection", ""),
        ("subset_mode", "hybrid"),
        ("subset_mode", ""),
        ("topk", 0),
        ("topk", True),
        ("topk", 2.0),
    ],
)
def test_openclawrl_rejects_settings_outside_their_domain(name, value) -> None:
    from reef.train.slime_backend.objectives.openclawrl.algorithm import OpenclawrlSettings

    with pytest.raises(ValueError, match=name):
        OpenclawrlSettings(**{name: value})
    # The same option must accept its default through the driver and reach the intended worker attribute.
    family = cookbook_family("openclawrl")
    default = getattr(OpenclawrlSettings(), name)
    settings, remaining = family.parse_driver_options([f"--openclawrl-{name.replace('_', '-')}={default}"])
    assert not remaining
    args = SimpleNamespace()
    family.apply_driver_options(args, settings)
    assert getattr(args, f"openclawrl_{name}") == default


@pytest.mark.property
def test_bound_algo_rejects_payload_for_a_different_loss_family():
    for family in ("sft", "pg", "sao", "openclawrl"):
        bound = cookbook_family(family).bind()
        for loss in ("sft", "pg", "sao", "openclawrl"):
            if family == loss:
                bound.validate_payload({"loss": loss})
            else:
                with pytest.raises(ValueError, match="received payload loss"):
                    bound.validate_payload({"loss": loss})


@pytest.mark.integration
@pytest.mark.parametrize(("updates", "warmup"), [(1, 0), (2, 2), (3, 1)])
def test_sao_algo_owns_critic_actor_schedule(updates, warmup) -> None:
    algo = cookbook_family("sao").bind(critic_steps_per_actor=updates, critic_only_steps=warmup)
    actor = _Group([{"actor": True}])
    critic = _Group([{"values": [0.25]}])
    for step in range(warmup + 2):
        result = algo.train(step, "packed", actor_group=actor, critic_group=critic, resolve=_resolve)
        assert critic.calls == [(i, "packed", None) for i in range(step + 1) for _ in range(updates)]
        assert actor.calls == [(i, "packed", critic.result) for i in range(warmup, step + 1)]
        assert result.worker_results == (actor.result if step >= warmup else [])
        assert result.actor_trained is (step >= warmup)
        assert result.durable_metrics == {"sao/critic_updates": updates, "sao/actor_trained": int(step >= warmup)}


@pytest.mark.integration
def test_sao_schedule_supports_warmup_and_validates_configuration() -> None:
    family = cookbook_family("sao")
    with pytest.raises(ValueError, match="critic_steps_per_actor"):
        family.bind(critic_steps_per_actor=0)
    with pytest.raises(ValueError, match="critic_only_steps"):
        family.bind(critic_only_steps=-1)
    with pytest.raises(ValueError, match="rollout_index"):
        family.bind().train(-1, "packed", actor_group=_Group([]), critic_group=_Group([]), resolve=_resolve)


@pytest.mark.property
def test_sao_rollout_metrics_count_the_producing_artifacts_and_clamp_clock_skew(monkeypatch):
    from reef.train.slime_backend.objectives.sao import algorithm

    monkeypatch.setattr(algorithm, "time", SimpleNamespace(time=lambda: 100.0))
    sao = cookbook_family("sao")
    for artifacts in product((None, "a", "b"), repeat=3):
        for timestamps in product((None, 97.5, 160.0), repeat=3):
            metrics = sao.rollout_metrics(
                {
                    "producing_artifact_ids": artifacts,
                    "rollout_created_ats": timestamps,
                    "response_lengths": [1, 3, 4],
                    "loss_masks": [[1], [1, 0, 1], [1, 1, 1, 1]],
                }
            )
            expected = {"sao/effective_token_rate": 7 / 8}
            known = set(artifacts) - {None}
            if known:
                expected["sao/producing_artifacts"] = len(known)
            observed = 3 - timestamps.count(None)
            if observed:
                late = timestamps.count(97.5)
                expected["sao/queue_age_s_max"] = 2.5 if late else 0.0
                expected["sao/queue_age_s_mean"] = 2.5 * late / observed
            assert metrics == expected, (artifacts, timestamps)


# ---------------------------------------------------------------------------
# Family conformance: the layout and naming conventions documented in
# reef/train/slime_backend/objectives/base.py.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ADAPTERS_ROOT = _REPO_ROOT / "reef" / "train" / "slime_backend" / "reef_adapters"
_BUNDLED_FAMILIES = ("opd", "openclawrl", "opsd", "sao", "sdft", "sdpo", "tttd")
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
    "opsd": frozenset({"custom_loss_function_path", "reef_actor_pre_train_hook_path"}),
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
    return cookbook_family(loss_family).loss_family


def _module_source_file(module_name: str) -> Path:
    """The source file of a module of the repository: a package's ``__init__.py``, else ``<module>.py``.

    Derived from the module name, not ``__file__``, so the contracts read the
    repository sources even when the suite runs against an installed wheel.
    """
    path = _REPO_ROOT.joinpath(*module_name.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def _family_spec_file(loss_family: str) -> Path:
    """The source file of the module that defines a family's spec class."""
    return _module_source_file(type(cookbook_family(loss_family)).__module__)


def _family_package_dir(loss_family: str) -> Path:
    """The source directory holding a family's spec module and its worker module."""
    return _family_spec_file(loss_family).parent


def _family_source_files() -> list[Path]:
    """Every cookbook family's source files."""
    files: set[Path] = set()
    for family in _BUNDLED_FAMILIES:
        files.update(_family_package_dir(family).rglob("*.py"))
    return sorted(files)


@pytest.mark.property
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


@pytest.mark.property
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


@pytest.mark.property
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
                    if flag.startswith(canonical):
                        continue
                    offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno} {flag}")
    assert offenders == []


@pytest.mark.property
@pytest.mark.parametrize("family", _BUNDLED_FAMILIES)
def test_objective_entry_points_are_named_by_channel(family: str) -> None:
    pkg = _family_package_name(family)
    spec = cookbook_family(family)

    # The functions that the class names: each one is a function of the module that its reference names. The
    # test reads the source, as the training service imports no worker module.
    named: dict[str, str] = {}
    for attribute, reference in spec.worker_functions().items():
        module_name, _, function_name = reference.partition(":")
        module_tree = ast.parse(_module_source_file(module_name).read_text(encoding="utf-8"))
        defined = {node.name for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        assert function_name in defined, (family, attribute, reference)
        named[WORKER_FUNCTION_ARGUMENTS[attribute]] = function_name

    # The worker also slices every response-aligned field. Channels without dtypes fail only on the first real batch.
    for key in spec.response_aligned_keys:
        assert spec.rollout_tensor_dtypes.get(key), (family, key)
    functions = named
    assert functions.keys() == _EXPECTED_OBJECTIVE_CHANNELS[family], family
    # Each function that the algorithm needs is named.
    needed = {WORKER_FUNCTION_ARGUMENTS[attribute] for attribute in spec.needed_worker_functions()}
    assert needed <= functions.keys(), family
    assert spec.worker_function_problems() == [], family

    for channel, fn_name in functions.items():
        assert fn_name == _OBJECTIVE_ENTRY_NAMES[channel].format(pkg=pkg), (channel, fn_name)


@pytest.fixture
def write_module(monkeypatch, tmp_path):
    """Write the source of a module that a worker of the test imports by name. The module leaves the process when
    the test ends. The caches of the source check and of the resolved families forget it: a class does not change
    in a process, but a test changes the reference of one."""
    names: list[str] = []

    def forget() -> None:
        module_level_names.cache_clear()
        family_of_reference.cache_clear()

    def write(name: str, source: str) -> None:
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        names.append(name)
        # The import system caches the files of each directory of sys.path: a finder made before the write does not
        # see the new module.
        importlib.invalidate_caches()
        forget()

    monkeypatch.syspath_prepend(tmp_path)
    yield write
    for name in names:
        sys.modules.pop(name, None)
    forget()


TOY_WORKER_FUNCTIONS = (
    "def toy_objective_loss(args, batch, logits, sum_of_sample_mean):\n"
    "    return None\n"
    "\n"
    "def toy_objective_actor_pre_train(actor, rollout_data):\n"
    "    return None\n"
)


@pytest.mark.integration
def test_a_worker_sets_the_path_of_each_function_that_the_class_names(write_module) -> None:
    assert NamedFunctionsToyAlgorithm.worker_functions() == {
        "before_train": "toy_named_functions:toy_objective_actor_pre_train",
        "loss": "toy_named_functions:toy_objective_loss",
    }
    write_module("toy_named_functions", TOY_WORKER_FUNCTIONS)
    args = SimpleNamespace(loss_family="toy_objective", loss_family_ref=f"{__name__}:NamedFunctionsToyAlgorithm")

    resolve_objective_paths(args)

    # Slime loads a function by its dotted path.
    assert args.custom_loss_function_path == "toy_named_functions.toy_objective_loss"
    assert args.reef_actor_pre_train_hook_path == "toy_named_functions.toy_objective_actor_pre_train"
    # A function that the class does not name leaves its argument unset.
    assert not hasattr(args, "custom_advantage_function_path")


@pytest.mark.property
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
    # Validate the same grammar for every channel, including hooks a worker might never execute.
    for channel in WORKER_FUNCTION_ARGUMENTS:
        with pytest.raises(TypeError, match=rf"Malformed\.{channel} must be a 'package\.module:function' reference"):
            type("Malformed", (_TestAlgorithm,), {channel: reference})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("attribute", "advice"),
    [
        ("worker_module", "name each worker function in its attribute"),
        ("required_objective_hooks", "lists the attributes in required_worker_functions"),
        ("before_step", "the attribute is before_train"),
    ],
)
def test_a_class_that_sets_an_attribute_of_the_older_form_is_refused_when_it_is_defined(
    attribute: str, advice: str
) -> None:
    # A removed attribute would be ignored without a word, and the worker would train without the function.
    replacement = type("Worker", (_TestAlgorithm,), {"before_train": "toy_named_functions:toy_objective_loss"})
    assert replacement.worker_functions() == {"before_train": "toy_named_functions:toy_objective_loss"}
    with pytest.raises(TypeError, match=rf"Older sets {attribute}, which was removed: .*{advice}"):
        type("Older", (_TestAlgorithm,), {attribute: "toy_named_functions:toy_objective_loss"})
    with pytest.raises(TypeError, match=r"Unknown\.required_worker_functions names before_step; the worker functions"):
        type("Unknown", (_TestAlgorithm,), {"required_worker_functions": ("before_step",)})


@pytest.mark.integration
def test_the_training_service_refuses_a_wrong_function_without_importing_its_module(monkeypatch, write_module) -> None:
    # The training service reads the source file of the module; it imports no worker module.
    imported: list[str] = []
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *rest: imported.append(name) or real_import(name, *rest)
    )
    with pytest.raises(
        UnknownLossFamilyError,
        match=(
            r"MissingModuleToyAlgorithm\.loss names 'toy_module_that_does_not_exist:toy_objective_loss': no source file"
        ),
    ):
        resolve_loss_family(f"{__name__}:MissingModuleToyAlgorithm")

    # The module exists and defines no function of that name: a misspelt reference fails at the service's start.
    write_module("toy_named_functions", TOY_WORKER_FUNCTIONS)
    monkeypatch.setattr(NamedFunctionsToyAlgorithm, "loss", "toy_named_functions:toy_objective_los")
    family_of_reference.cache_clear()
    with pytest.raises(
        UnknownLossFamilyError,
        match=r"NamedFunctionsToyAlgorithm\.loss names 'toy_named_functions:toy_objective_los': toy_named_functions "
        r"defines no toy_objective_los",
    ):
        resolve_loss_family(f"{__name__}:NamedFunctionsToyAlgorithm")
    assert "toy_named_functions" not in imported and "toy_named_functions" not in sys.modules


@pytest.mark.integration
def test_only_the_required_loss_channel_unlocks_worker_resolution(write_module, monkeypatch):
    write_module("toy_named_functions", TOY_WORKER_FUNCTIONS)
    for cls, required in ((CustomLossToyAlgorithm, "loss"), (PgPrimitiveToyAlgorithm, "token_loss")):
        reference = f"{__name__}:{cls.__name__}"
        for loss, token_loss in product((None, "toy_named_functions:toy_objective_loss"), repeat=2):
            monkeypatch.setattr(cls, "loss", loss)
            monkeypatch.setattr(cls, "token_loss", token_loss)
            family_of_reference.cache_clear()
            if not getattr(cls, required):
                with pytest.raises(
                    UnknownLossFamilyError, match=rf"{cls.__name__} needs a worker function in {required}"
                ):
                    resolve_loss_family(reference)
                continue
            args = SimpleNamespace(loss_family="toy_objective", loss_family_ref=reference)
            resolve_objective_paths(args)
            for channel in ("loss", "token_loss"):
                expected = "toy_named_functions.toy_objective_loss" if getattr(cls, channel) else None
                assert getattr(args, WORKER_FUNCTION_ARGUMENTS[channel], None) == expected


@pytest.mark.integration
def test_a_worker_whose_module_does_not_import_names_the_class_and_the_attribute(write_module) -> None:
    # The source defines the function, so the service accepts the family; the worker's import fails, and its
    # error names the class, the attribute and the reference.
    write_module(
        "toy_broken_worker",
        "raise ImportError('a package of the GPU workers is missing')\n"
        "\n"
        "def toy_objective_loss(args, batch, logits, sum_of_sample_mean):\n"
        "    return None\n",
    )
    reference = f"{__name__}:BrokenModuleToyAlgorithm"
    assert resolve_loss_family(reference).worker_functions() == {"loss": "toy_broken_worker:toy_objective_loss"}
    with pytest.raises(
        RuntimeError,
        match=(
            r"BrokenModuleToyAlgorithm\.loss names 'toy_broken_worker:toy_objective_loss', which the worker cannot "
            r"import: a package of the GPU workers is missing"
        ),
    ):
        resolve_objective_paths(SimpleNamespace(loss_family="toy_objective", loss_family_ref=reference))


@pytest.mark.property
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


@pytest.mark.integration
def test_dotted_family_reference_survives_a_fresh_worker_process(tmp_path) -> None:
    # The recipe's declaration does not travel with args: a worker process that
    # only sees the canonical name of a recipe's family cannot resolve it.
    # loss_family_ref carries the import path across.
    import subprocess

    package = tmp_path / "toy_worker_family"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from reef.train.slime_backend.objectives.base import SlimeAlgorithm\n"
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
        "from reef.train.slime_backend.objectives.loss_families import (\n"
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
