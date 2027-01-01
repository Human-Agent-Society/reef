"""Contract for Slime's algorithms by a job's ``objective``: their resolution by a built-in name or a reference, and
the loss family of each."""

import subprocess
import sys
from collections.abc import Mapping

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.plugins import PluginConfigError, class_reference
from reef.protocol.training.job_data import JobData
from reef.train.objectives import TrainingSignal
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    loss_family_reference,
    resolve_loss_family,
)
from reef.train.slime_backend.objectives.native import SlimeNativeAlgorithm
from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm
from reef.train.slime_backend.objectives.openclawrl.algorithm import OpenclawrlAlgorithm
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm
from reef.train.slime_backend.objectives.sao.algorithm import SaoAlgorithm
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from tests.support.grouped_pg import PgAlgorithm
from tests.support.objectives import SLIME_ALGORITHMS


class ExampleObjective(SftAlgorithm):
    """Another name for the ``sft`` loss, whose jobs train nothing."""

    name = "test-example-objective"

    def prepare_job(self, batch: JobData, state: Mapping[str, object]) -> TrainingSignal:
        return TrainingSignal("skip", {**state, "skipped": True}, metrics={"reason": "no signal"})


class NamelessObjective(SlimeAlgorithm):
    loss_type = "sft_loss"

    def validate_specific_args(self, args, source):
        pass


class TextEpochsObjective(ExampleObjective):
    supports_multiple_epochs = "yes"  # type: ignore[assignment]


class LaggedObjective(ExampleObjective):
    max_artifact_lag = 2


def plain_preparation(batch, state):
    return TrainingSignal("skip", state)


@pytest.mark.property
def test_builtin_jobs_and_worker_class_references_agree():
    distillation = {"sdft": SdftAlgorithm, "opd": OpdAlgorithm, "opsd": OpsdAlgorithm, "sdpo": SdpoAlgorithm}
    expected = {
        **distillation,
        "sft": SftAlgorithm,
        "slime_dataset": SlimeNativeAlgorithm,
        "sao": SaoAlgorithm,
        "tttd": TttdAlgorithm,
        "openclawrl": OpenclawrlAlgorithm,
    }
    assert BUILTIN_ALGORITHMS.keys() == expected.keys()
    for name, cls in expected.items():
        reference = class_reference(cls)
        job = resolve_objective(name)
        family = "slime" if name == "slime_dataset" else name
        assert BUILTIN_ALGORITHMS[name] == BUILTIN_LOSS_FAMILIES[family] == reference
        assert type(job) is cls and job.objective_name() == name
        assert resolve_objective(name) is not job
        assert job.loss_family == loss_family_reference(job) == family
        assert resolve_loss_family(family) is resolve_loss_family(reference)
        assert job.worker_function_problems() == []
        if name in distillation:
            assert not job.supports_multiple_epochs
    for family in BUILTIN_LOSS_FAMILIES.keys() - expected.keys():
        with pytest.raises(ValueError, match=f"unknown Slime objective '{family}'"):
            resolve_objective(family)


def test_slime_dataset_is_the_slime_family_and_prepares_no_job():
    dataset = resolve_objective("slime_dataset")
    assert type(dataset) is SlimeNativeAlgorithm
    assert dataset.loss_family == "slime" and dataset.objective_name() == "slime_dataset"
    with pytest.raises(RuntimeError, match="a dataset job trains on Slime's own rollouts"):
        dataset.prepare_job(JobData("d", ()), {})
    with pytest.raises(ValueError, match="'slime_dataset' does not support 2 epochs per job"):
        dataset.validate_scheduling(StepScheduling(epochs=2))


def test_a_class_reference_resolves_without_any_table():
    objective = resolve_objective(f"{__name__}:ExampleObjective")
    assert isinstance(objective, ExampleObjective) and objective.loss_family == "sft"
    assert type(resolve_objective("reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm")) is TttdAlgorithm
    # A reference makes no name: the objective's own name stays unknown to the next resolution.
    with pytest.raises(ValueError, match="unknown Slime objective"):
        resolve_objective(ExampleObjective.name)


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("plain_preparation", "must name a class that inherits SlimeAlgorithm"),
        ("TrainingSignal", "must name a class that inherits SlimeAlgorithm"),
        ("MissingObjective", "cannot import Slime objective"),
        ("SlimeAlgorithm", "names an abstract class"),
        ("NamelessObjective", "non-empty name"),
        ("TextEpochsObjective", "supports_multiple_epochs as a bool"),
        ("LaggedObjective", "declares max_artifact_lag"),
    ],
)
def test_a_reference_to_no_valid_objective_is_refused(reference, message):
    with pytest.raises(ValueError, match=message):
        resolve_objective(f"{__name__}:{reference}")


def test_an_unknown_name_lists_the_built_in_names():
    with pytest.raises(
        ValueError,
        match=(
            r"unknown Slime objective 'missing': the built-in ones are opd, openclawrl, opsd, sao, sdft, sdpo, sft, slime_dataset, tttd; "
            r"or name a 'package\.module:WeightAlgorithm' class"
        ),
    ):
        resolve_objective("missing")
    with pytest.raises(PluginConfigError, match=r"must be 'package\.module:ClassName'"):
        resolve_objective(":ExampleObjective")
    with pytest.raises(PluginConfigError, match="cannot import Slime objective"):
        resolve_objective("no_such_package.module:Objective")


def test_a_tinker_algorithm_is_no_slime_algorithm():
    with pytest.raises(ValueError, match="must name a class that inherits SlimeAlgorithm"):
        resolve_objective("reef.train.tinker_backend.objectives.tttd:TttdTinkerAlgorithm")


def test_the_workers_import_a_class_family_by_the_reference_of_the_jobs_algorithm():
    objective = resolve_objective(SLIME_ALGORITHMS["pg"])
    reference = loss_family_reference(objective)
    assert reference == SLIME_ALGORITHMS["pg"]
    assert type(resolve_loss_family(reference)) is PgAlgorithm
    # The family's name alone names no family: only a built-in family resolves by its name.
    with pytest.raises(RuntimeError, match="unsupported Slime loss family 'pg'"):
        resolve_loss_family("pg")
    # A subclass under another name keeps its base's loss family, and the workers import the subclass itself.
    example = resolve_objective(f"{__name__}:ExampleObjective")
    assert example.loss_family == "sft"
    assert loss_family_reference(example) == f"{__name__}:ExampleObjective"


def test_a_job_checks_its_schedule_against_its_objective():
    # An objective only says what its loss tolerates: SAO's clipped ratio
    # accepts a second pass, TTTD's unclipped importance sampling does not.
    assert SaoAlgorithm.supports_multiple_epochs is True
    assert TttdAlgorithm.supports_multiple_epochs is False
    resolve_objective(SLIME_ALGORITHMS["sao"]).validate_scheduling(StepScheduling(epochs=2))
    with pytest.raises(ValueError, match="'tttd' does not support 2 epochs per job"):
        resolve_objective("tttd").validate_scheduling(StepScheduling(epochs=2))
    TttdAlgorithm().validate_scheduling(StepScheduling(shuffle=True))


def test_a_skipped_job_keeps_the_proposed_state_without_resolving_a_loss():
    state = {"steps": 7}
    prepared = prepare_slime_job(
        JobData("empty", ()),
        f"{__name__}:ExampleObjective",
        state,
        StepScheduling(),
        step_size=1,
    )
    assert prepared.action == "skip" and prepared.payload is None
    assert prepared.next_algorithm_state == {"steps": 7, "skipped": True}
    assert state == {"steps": 7}
    assert prepared.metrics == {"reason": "no signal"}


def test_a_built_in_objective_resolves_in_a_process_without_torch_ray_and_slime():
    # The process imports nothing that registers an objective: a job names a built-in algorithm, and the backend
    # imports its class. No torch, Ray or Slime loads.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family\n"
                "from reef.train.slime_backend.objectives import resolve_objective\n"
                "from reef.train.step_scheduling import StepScheduling\n"
                "for name in ('tttd', 'openclawrl', 'sao'):\n"
                "    objective = resolve_objective(name)\n"
                "    objective.validate_scheduling(StepScheduling())\n"
                "    family = resolve_loss_family(loss_family_reference(objective))\n"
                "    assert type(family) is type(objective)\n"
                "assert not {'torch', 'ray', 'slime', 'tinker'} & sys.modules.keys()\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.property
@given(st.sampled_from(["sdft", "sdpo", "opd", "opsd", "openclawrl"]), st.integers(1, 12))
@example("opsd", 2)
@example("openclawrl", 1)
def test_scheduled_optimizer_groups_require_fresh_scores_even_after_reloading_an_objective(objective, count):
    from reef.train.step_scheduling import plan_rollout_steps

    algorithm = resolve_objective(objective)
    identifiers = [i for i in range(2 * count) for _ in range(2)]
    plan = plan_rollout_steps(identifiers, StepScheduling(), step_size=2)
    assert len(plan.step_groups) == count
    family = resolve_loss_family(loss_family_reference(algorithm))
    assert family.single_step_rollout
    for step in plan.step_groups:
        algorithm.validate_rollout_steps(1)
        family.validate_rollout_steps(1)
        assert len(step) == 2
    if count == 1:
        algorithm.validate_rollout_steps(count)
    else:
        for selected in (algorithm, family):
            with pytest.raises(ValueError, match=f"one optimizer step per rollout, got {count}"):
                selected.validate_rollout_steps(len(plan.step_groups))
            selected.validate_rollout_steps(1)
    resolve_objective("sft").validate_rollout_steps(count)
