"""Build recipe instances and deployment live objects from service settings.

This module owns the pure recipe-loading and object-selection helpers that
``reef.deploy.server.startup`` and ``reef.deploy.server.services`` share.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from reef.config.parsing import mounted_recipe_settings
from reef.config.recipe_settings import RecipeSettings
from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for, training_recipe_config
from reef.control.recipe import Recipe, WeightTrainingRecipe
from reef.control.recipe.base import ALGORITHM_SECTION
from reef.control.recipe.config_fields import resolve_config_field_values
from reef.control.recipe.loading import build_recipe, load_recipe, weight_training_selection
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.errors import ConfigError
from reef.deploy.server.serving import serving_runtime_config
from reef.execution.executor.config import ExecutorSettings, role_executor_settings
from reef.inference.contracts import InferenceRuntime
from reef.inference.http import InferenceProxyRuntime, resolve_proxy_runtime
from reef.inference.registry import RuntimeRegistry
from reef.train.component import build_training_component, training_backend_facts
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings

#: The keys a recipe that trains weights through a component reads at the top of its config.
COMPOSED_RECIPE_KEYS = frozenset({"components", "model", "data", "execution", "executors", "harness"})


def _training_recipe_type(name: str) -> type[WeightTrainingRecipe] | None:
    """The explicit class for ``name`` when it is a weight-training recipe."""
    recipe_type = recipe_class_for(name)
    if recipe_type is not None and issubclass(recipe_type, WeightTrainingRecipe):
        return recipe_type
    return None


def connect_weight_objects(
    settings: ServiceSettings,
    *,
    model_path: str,
    runs_training: bool,
) -> LiveObjects:
    """The runtime and the training objects of a weight-training deployment in one process.

    The result holds the facts of the selected training backend, which come from the component config alone
    (``training_backend_facts``), and the serving runtime, which comes from the deployment's ``inference``
    settings and the facts' ``artifact_format`` (``reef.deploy.server.serving``). With ``runs_training``, the
    process is a training service, and the result also holds the training component. No other process builds it:
    control reads the facts and asks the training service through the jobs queue (``reef.train.service.worker``).
    """
    backend = training_deployment_for(settings.training_backend)
    config = backend.component_config(asdict(settings))
    facts = training_backend_facts(config, model_path=model_path)
    component = build_training_component(config, model_path=model_path) if runs_training else None
    try:
        runtime = RuntimeRegistry().build(
            serving_runtime_config(settings, backend, facts.artifact_format), model_path=model_path
        )
    except BaseException:
        if component is not None:
            component.close()
        raise
    return LiveObjects(runtime=runtime, training=facts if component is None else component)


def _upstream_runtime(settings: ServiceSettings) -> InferenceRuntime | None:
    """The proxy runtime ``reef.upstream_url`` names, or None to leave recipes
    to their own resolution (a recipe-config ``runtime`` section, else the
    ``REEF_UPSTREAM_URL`` environment)."""
    if not settings.upstream_url:
        return None
    return InferenceProxyRuntime(
        base_url=settings.upstream_url,
        api_key=settings.upstream_api_key or None,
        api=settings.upstream_api,
        inference_timeout_s=settings.inference_timeout_s,
    )


def weight_recipe_config(
    recipe_type: type[WeightTrainingRecipe], recipe: RecipeSettings, settings: ServiceSettings, env: Mapping[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The config of a weight-training recipe of the settings ``recipe`` in the deployment of ``settings``, and its
    fields' values resolved against ``env``.

    The config holds the recipe's own settings (``recipe.config``), the deployment's model path, the recipe's
    ``activation`` and ``pipeline`` sections, and the options of the recipe's algorithm (``recipe.algorithm``) as its
    ``algorithm`` section. ``load_recipe(recipe_type, config, env, field_values=values)`` builds
    the recipe from the result, as each service does. A deployment that names no model gives none.
    ``RecipeConfigError``: a setting is not a field of the recipe.
    """
    recipe_config = training_recipe_config(recipe_type, recipe.recipe_config, model_path=settings.model_path or None)
    if recipe.activation_settings is not None:
        recipe_config["activation"] = dict(recipe.activation_settings)
    if recipe.pipeline_settings is not None:
        recipe_config["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.report_setting is not None:
        recipe_config["report"] = recipe.report_setting
    if recipe.algorithm_options:
        recipe_config[ALGORITHM_SECTION] = dict(recipe.algorithm_options)
    return recipe_config, resolve_config_field_values(recipe_type, recipe_config.get("data", {}), env)


def composed_recipe_config(
    recipe_type: type[Recipe],
    config: dict[str, Any],
    weight_type: type[WeightTrainingRecipe],
    recipe: RecipeSettings,
    settings: ServiceSettings,
) -> dict[str, Any]:
    """The config of ``recipe_type``, a composite that trains weights through one of its components of class
    ``weight_type``: ``config`` with the deployment's model path, when it names one, as every component's model, and the recipe's
    ``pipeline`` section and algorithm options (``recipe.algorithm``) in that component's config. Raise
    ``ValueError`` for a key that the composite does not read."""
    unknown = sorted(
        key for key in config if key not in COMPOSED_RECIPE_KEYS and key not in recipe_type.config_sections
    )
    if unknown:
        raise ValueError(
            f"reef.{unknown[0]} is not a setting of {recipe_type.__name__}; a component's settings go under "
            "components.<name>.config"
        )
    if settings.model_path:
        config = {**config, "model": {**dict(config.get("model", {})), "path": settings.model_path}}
    weight_sections: dict[str, Any] = {}
    if recipe.pipeline_settings is not None:
        if "recipes" in recipe.pipeline_settings:
            raise ValueError("set recipes on the trainer that runs them in components.<name>.config.recipes")
        weight_sections["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.algorithm_options:
        weight_sections[ALGORITHM_SECTION] = dict(recipe.algorithm_options)
    if weight_sections:
        # The component that trains weights keeps these sections under its own config.
        components = dict(config["components"])
        for name, section in components.items():
            if recipe_class_for(section["implementation"]) is weight_type:
                components[name] = {**section, "config": {**section.get("config", {}), **weight_sections}}
        config = {**config, "components": components}
    if recipe.activation_settings is not None:
        # The composite activates the artifacts of all its components with one rule.
        config = {**config, "activation": dict(recipe.activation_settings)}
    if recipe.report_setting is not None:
        # The composite refuses it: each component sets its own report type.
        config = {**config, "report": recipe.report_setting}
    return config


def recipe_of(recipe: RecipeSettings, settings: ServiceSettings, env: Mapping[str, str]) -> Recipe:
    """The recipe that ``recipe`` describes (``mounted_recipe_settings``), with the settings of the deployment,
    ``settings``, such as its model path. It builds no live object.

    A weight recipe loads with its fields from the flat config (``weight_recipe_config``); a composite that trains
    weights through a component with the deployment's model (``composed_recipe_config``); any other class, and
    ``recipe``, the record-only recipe, with its sections (``with_recipe_sections``). Raise ``ValueError`` for a
    recipe that does not load.
    """
    weight_type = _training_recipe_type(recipe.recipe)
    if weight_type is not None:
        config, values = weight_recipe_config(weight_type, recipe, settings, env)
        return load_recipe(weight_type, config, env, field_values=values)
    config = dotted_recipe_config(recipe, settings)
    recipe_type = recipe_class_for(recipe.recipe)
    if recipe_type is None:
        raise ValueError(f"recipe.implementation {recipe.recipe!r} is recipe or a package.module:ClassName")
    if config.get("runtime"):
        raise ValueError("a recipe has no runtime: the deployment's inference.runtime selects it")
    weight_training = weight_training_selection(recipe_type, config)
    if weight_training is not None:
        return build_recipe(
            recipe.recipe,
            env,
            config=composed_recipe_config(recipe_type, config, weight_training[0], recipe, settings),
        )
    return build_recipe(recipe.recipe, env, config=with_recipe_sections(config, recipe))


def deployment_objects(settings: ServiceSettings, env: Mapping[str, str], *, runs_training: bool) -> LiveObjects:
    """The runtime and the training objects of the deployment of ``settings``, which its sections alone decide.

    A deployment with ``training.backend`` trains weights: the result holds the facts of that backend, the serving
    runtime of the ``inference`` section, and, with ``runs_training``, the training component
    (``connect_weight_objects``). Any other deployment holds the runtime of ``inference.runtime``, else the proxy
    to ``inference.upstream-url``, else the proxy that ``REEF_UPSTREAM_URL`` names in ``env``, else none. The
    harness objects come after (``harness_components``).
    """
    if settings.training_backend is not None:
        return connect_weight_objects(
            settings,
            # A deployment that names no model trains and serves each scenario's own (RFC #1972).
            model_path=settings.model_path or "",
            runs_training=runs_training,
        )
    runtime = (
        RuntimeRegistry().build(settings.inference_runtime, model_path=settings.model_path or "", environ=env)
        if settings.inference_runtime
        else _upstream_runtime(settings)
    )
    return LiveObjects(runtime=resolve_proxy_runtime(env, runtime))


def deployment_harness(settings: ServiceSettings) -> HarnessDeploymentSettings | None:
    """The deployment's ``harness`` section, parsed, with its ``sandbox.harness-runs`` and ``sandbox.harness-agent``;
    ``None`` for a deployment without one, which evolves no harness. Raise ``ConfigError`` for a section that
    ``HarnessDeploymentSettings`` refuses."""
    if settings.harness_settings is None:
        return None
    try:
        section = HarnessDeploymentSettings.from_config(settings.harness_settings or {}, setting="harness")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return replace(section, run_sandbox=settings.harness_run_sandbox, agent_sandbox=settings.harness_agent_sandbox)


def deployment_adapter(settings: ServiceSettings) -> str | None:
    """The adapter of the deployment's harness (``deployment_harness``), or ``None`` for a deployment that evolves
    no harness: what a process that builds no harness objects knows of the harness, such as the inference
    service."""
    harness = deployment_harness(settings)
    return None if harness is None else harness.adapter


def with_harness_components(
    live: LiveObjects,
    harness: HarnessDeploymentSettings | None,
    environ: Mapping[str, str],
    *,
    runs_training: bool,
    worker_executor: ExecutorSettings | None = None,
    model_name: str | None = None,
) -> LiveObjects:
    """``live`` with the harness objects of the deployment whose ``harness`` section is ``harness``.

    For a deployment with a ``harness`` section, the result holds the ``HarnessFacts`` of the section and the
    models of the harness runs (``reef.control.scenario.live_objects.harness_models``): the runtime of ``live``,
    named the served model ``model_name`` when the runtime names none, and the section's named models. With
    ``runs_training``, the process is a training service, and the result also holds a new
    ``HarnessTrainingComponent`` built from the section and those models
    (``HarnessTrainingComponent.from_settings``), whose run workers ``worker_executor`` places; ``environ`` holds
    the variables that its sandbox and its agent's isolation read. No other process builds the component. For
    ``harness`` None, the result is ``live``. The served endpoint must be in ``live`` before the call, because the
    models read it once. A deployment that also trains weights names the harness component in the evaluation calls.

    Raise ``ConfigError`` for a ``harness`` section that names no usable executor, agent or model. The training
    service builds the job objects of each job's harness settings when the job runs
    (``HarnessTrainingComponent.job_objects``).
    """
    if harness is None:
        return live
    # A deployment that also trains weights keeps each component in its own directory: the evaluation calls name
    # the harness component, so that the snapshot's hooks for it stay out.
    component = None if live.training_facts is None else HARNESS_COMPONENT
    models = harness_models(harness, live, environ, model_name=model_name, component=component)
    built = (
        HarnessTrainingComponent.from_settings(harness, models, environ=environ, worker_executor=worker_executor)
        if runs_training
        else None
    )
    return replace(
        live, harness=built if built is not None else HarnessFacts.from_settings(harness), harness_models=models
    )


def harness_components(
    live: LiveObjects, settings: ServiceSettings, environ: Mapping[str, str], *, runs_training: bool
) -> LiveObjects:
    """``live`` with the harness objects of the deployment of ``settings`` (``with_harness_components``): its ``harness`` section (``deployment_harness``), the run workers that
    ``execution.evolution`` places, and the served model's name ``reef.model_path``."""
    return with_harness_components(
        live,
        deployment_harness(settings),
        environ,
        runs_training=runs_training,
        worker_executor=role_executor_settings(settings.execution_config, "evolution"),
        model_name=settings.model_path or None,
    )


def composes_components(settings: ServiceSettings) -> bool:
    """Whether the deployment of ``settings`` declares several components: it trains weights
    (``training.backend``) and evolves a harness (a ``harness`` section). Its harness runs then call this Reef,
    so that they sample the snapshot that the scenario serves."""
    return settings.training_backend is not None and settings.harness_settings is not None


def dotted_recipe_config(recipe: RecipeSettings, settings: ServiceSettings) -> dict[str, Any]:
    """The flat config of the recipe class that ``recipe.recipe`` names by its ``package.module:ClassName``, when
    the class trains no weights itself: the recipe's own config (``RecipeSettings.recipe_config``), and the
    ``execution``, ``executors`` and ``harness`` sections of the deployment of ``settings``, whose adapter a harness
    recipe reads (``HarnessEvolutionRecipe.adapter``)."""
    config = {**dict(recipe.recipe_config), **dict(settings.execution_config)}
    if settings.harness_settings is not None:
        config["harness"] = dict(settings.harness_settings)
    return config


def with_recipe_sections(config: Mapping[str, Any], recipe: RecipeSettings) -> dict[str, Any]:
    """``config`` with the ``pipeline``, ``activation`` and ``report`` sections that ``recipe`` sets."""
    sections = dict(config)
    if recipe.pipeline_settings is not None:
        sections["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.activation_settings is not None:
        sections["activation"] = dict(recipe.activation_settings)
    if recipe.report_setting is not None:
        sections["report"] = recipe.report_setting
    return sections


@dataclass(frozen=True)
class DeploymentRecipes(RecipeLoader):
    """Loads the recipe that a scenario mounts (``ScenarioSettings.recipe``) with the settings of the deployment.

    Values: ``settings`` are the deployment's settings. ``environ`` is a copied environment without queue client
    or server credentials; recipe config fields and stages read only that copy. Purpose: ``build_dispatcher``
    gives one to the dispatcher, whose scenario factory loads each mounted recipe with it.
    """

    settings: ServiceSettings
    environ: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "environ",
            {
                name: value
                for name, value in self.environ.items()
                if name not in {"REEF_QUEUE_TOKEN", "REEF_QUEUE_TOKENS"}
            },
        )

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        """The recipe of ``recipe``, read with the deployment's other settings (``mounted_recipe_settings``,
        ``recipe_of``). Raise ``ValueError`` for a recipe that does not load."""
        return recipe_of(mounted_recipe_settings(recipe), self.settings, self.environ)

    def stage_environ(self) -> Mapping[str, str]:
        return self.environ
