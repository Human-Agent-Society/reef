"""The Reef server builds Slime's training component, then the runtime that serves its checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.config_helpers import connect_training_objects
from tests.support.runtime_stubs import StubTrainingComponent

from recipes.sao.recipe import SAORecipe
from reef.api.settings import ServiceSettings
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.inference.null import NullInferenceRuntime
from reef.inference.registry import BUILTIN_FACTORIES, RuntimeFactory

# The Slime component module imports Ray; the base installation has none.
slime_component = pytest.importorskip("reef.train.slime_backend.component", exc_type=ImportError)


class ClosingComponent(StubTrainingComponent):
    """A stub component that records whether the factory released it."""

    def __init__(self) -> None:
        super().__init__(name="slime")
        self.closed = False

    def close(self) -> None:
        self.closed = True
        super().close()


SAO_PARAMETERS = {"trajectory": {"objective": "sao"}}


@pytest.fixture
def created(monkeypatch):
    """The settings each Slime component was created from, and the components, without Ray or GPUs."""
    calls: list[tuple[slime_component.SlimeSettings, ClosingComponent]] = []

    def create(settings):
        component = ClosingComponent()
        calls.append((settings, component))
        return component

    monkeypatch.setattr(slime_component, "SlimeTrainingComponent", create)
    return calls


def training_settings(**changes) -> ServiceSettings:
    values = {
        "recipe": "recipes.sao.recipe:SAORecipe",
        "training_backend": "slime",
        "inference_backend": "none",
        "inference_num_gpus": 0,
        "ray_address": "ray://head:10001",
        "ray_namespace": "training-cluster",
        "train_timeout_s": 14400,
        "training_backend_options": {"global-batch-size": 8, "hf-checkpoint": "model"},
        "execution_config": {"execution": {"training": {"backend": "ray", "options": {"queue": "gpu"}}}},
    }
    return ServiceSettings(**{**values, **changes})


def test_slime_without_serving_builds_the_component_and_a_null_runtime(created):
    component, runtime = connect_training_objects(
        training_settings(), model_path="model", default_parameters=SAO_PARAMETERS, objectives=SAORecipe.objectives
    )
    try:
        [(settings, built)] = created
        assert component is built
        assert isinstance(runtime, NullInferenceRuntime)
        # A relative model path reaches the drivers as an absolute path, against this process's working directory.
        # The loss type is that of the loss family of the recipe's objective.
        assert settings.arguments == (
            "--loss-type=policy_loss",
            "--global-batch-size=8",
            f"--hf-checkpoint={Path.cwd() / 'model'}",
        )
        # The recipe declares sao by name; each job's driver, a new process, gets its reference.
        assert (settings.loss_family, settings.recipe) == (
            "recipes.sao.slime.algorithm:SaoAlgorithm",
            "recipes.sao.recipe:SAORecipe",
        )
        assert (settings.ray_address, settings.namespace) == ("ray://head:10001", "training-cluster")
        assert settings.train_timeout_s == 14400.0
        # The deployment's execution section selects the workers' executors.
        assert settings.execution == {"execution": {"training": {"backend": "ray", "options": {"queue": "gpu"}}}}
    finally:
        runtime.shutdown()
        component.close()


def test_the_objective_s_options_are_the_flags_of_its_loss_family(created):
    options = {"global-batch-size": 8, "hf-checkpoint": "model", "loss-type": "policy_loss"}
    component, runtime = connect_training_objects(
        training_settings(training_backend_options=options, objective_options={"lambda_alpha": 0.5}),
        model_path="model",
        default_parameters=SAO_PARAMETERS,
        objectives=SAORecipe.objectives,
    )
    try:
        [(settings, _)] = created
        assert "--sao-lambda-alpha=0.5" in settings.arguments
        assert settings.arguments.count("--loss-type=policy_loss") == 1
    finally:
        runtime.shutdown()
        component.close()

    both = {"global-batch-size": 8, "hf-checkpoint": "model", "sao-lambda-alpha": 0.1}
    with pytest.raises(DeployConfigError, match="both set sao-lambda-alpha"):
        connect_training_objects(
            training_settings(training_backend_options=both, objective_options={"lambda-alpha": 0.5}),
            model_path="model",
            default_parameters=SAO_PARAMETERS,
            objectives=SAORecipe.objectives,
        )


def test_slime_requires_a_ray_cluster_before_creating_the_component(created, monkeypatch):
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    with pytest.raises(RuntimeConfigError, match=r"training\.ray-address or RAY_ADDRESS"):
        connect_training_objects(
            training_settings(ray_address=None),
            model_path="model",
            default_parameters=SAO_PARAMETERS,
            objectives=SAORecipe.objectives,
        )
    assert created == []


def test_a_serving_factory_that_builds_no_inference_runtime_releases_the_training_component(created, monkeypatch):
    built: list[ClosingComponent] = []

    class WrongServingFactory(RuntimeFactory):
        kind = "none"

        def __call__(self, config, model_path, recipe_config, environ):
            built.append(ClosingComponent())
            return built[-1]

    monkeypatch.setitem(BUILTIN_FACTORIES, "none", WrongServingFactory)
    with pytest.raises(TypeError, match="must build an InferenceRuntime, not ClosingComponent: a runtime serves"):
        connect_training_objects(
            training_settings(), model_path="model", default_parameters=SAO_PARAMETERS, objectives=SAORecipe.objectives
        )
    [(_, component)] = created
    assert component.closed
