"""Scenario settings, ownership, sync, and contract collaborator for ``Dispatcher``."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from reef.control import ingest
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.serving import ScenarioServing
from reef.control.workers.data_sync import ItemSync
from reef.control.workers.store_changes import ScenarioWork
from reef.core.activation import ActivationRule
from reef.core.errors import ScenarioNotFoundError
from reef.core.recipe_rounds.report_schema import request_body_schema
from reef.core.serving_config import ServingConfig
from reef.core.values import deep_merge
from reef.evaluation.activation import activation_setting, scenario_activation_reference
from reef.protocol.samples import SAMPLE_KINDS
from reef.storage.data.sync import ScenarioUses


from reef.storage.scenario.evaluations import EvaluationSource, EvaluationStore
from reef.storage.scenario.store import ScenarioSettings


def checked_activation(activation: object) -> Mapping[str, object] | None:
    """``activation``, a scenario's own rule from a client, as ``ScenarioSettings.activation`` stores it; None is no own
    rule. Raise ``PluginConfigError`` for one that names no built-in rule, or whose config the rule refuses."""
    return None if activation is None else activation_setting(scenario_activation_reference(activation))


class DispatcherSettings(ItemSync, ScenarioUses, EvaluationSource):
    """Read and update settings and item ownership for the scenarios served by this deployment.

    Dispatcher pairs its ScenarioWork (work) with its ScenarioServing (serving).
    Both must use one registry, so ``work.access.registry is serving.registry``.
    The stored owner_change_step identifies the next unfinished operation across restarts.

    Scenario routes use this service for settings. The data sync worker calls sync_items after a write.
    """

    def __init__(self, work: ScenarioWork, serving: ScenarioServing) -> None:
        if work.access.registry is not serving.registry:
            raise ValueError("settings and serving must use the same scenario registry")
        self.work = work
        self.serving = serving

    def scenario_contract(self, scenario: str) -> dict[str, Any]:
        """What ``scenario`` accepts. ``parameters_schema`` is the JSON Schema of a training job's parameters, by the
        kind of its samples: only the kinds whose schema the training backend's facts declare
        (``TrainingBackendFacts.parameters_schema``). ``report_schema`` is the JSON Schema of a report body
        (``Report.json_schema``) of the scenario's report type, or the one that its running recipe run stores
        (``RecipeRun.report_schema``, with ``agent_record_id``: ``request_body_schema``); ``allOf`` both when it has both, and ``None`` when it has neither. The run comes
        from the store, not from memory: the data service answers this too, and control changes the runs."""
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            current = registry.require(scenario)
            pipeline = current.trainer.pipeline
            component = current.training_component
            schemas = {
                kind: None if component is None else component.facts.parameters_schema(kind) for kind in SAMPLE_KINDS
            }
            run = scenario_recipe_runs(current).running()
            report_schemas = [
                schema
                for schema in (
                    None if current.report_type is None else current.report_type.json_schema(),
                    None if run is None or run.report_schema is None else request_body_schema(run.report_schema),
                )
                if schema is not None
            ]
            return {
                "scenario": scenario,
                # The class name of the recipe's jobs class, which the recipe reports: it may run in another process.
                "jobs": pipeline.facts.jobs_class.rpartition(":")[2].rpartition(".")[2],
                "training_mode": current.trainer.pipeline.context.training_mode,
                "status": dict(current.trainer.pipeline_status()),
                "required_request_types": sorted(rt.value for rt in pipeline.facts.request_types),
                "parameters_schema": {kind: schema for kind, schema in schemas.items() if schema is not None},
                "report_schema": (
                    {"allOf": report_schemas} if len(report_schemas) > 1 else next(iter(report_schemas), None)
                ),
            }

    @contextmanager
    def evaluation_store(self, scenario: str) -> Iterator[EvaluationStore]:
        """Borrow the loaded store without waiting for unrelated artifact commits."""
        with self.work.access.locked(scenario, wait_for_newest_commit=False) as current:
            yield current.store.evaluations

    def scenario_owner(self, scenario: str) -> str | None:
        """The owner of ``scenario`` in the data store, or None when the scenario does not exist.

        A scenario that the data sync has not opened yet has the owner with its own name.
        """
        registry = self.work.access.registry
        if not registry.directory.has(scenario):
            return None
        return registry.storage.read_settings(scenario).owner or scenario

    def set_scenario_owner(self, scenario: str, owner: str) -> None:
        """Give ``scenario`` the owner ``owner``, and load it again, so that it reads the items of that owner.

        Repeating the same owner resumes an interrupted reload or copy request and otherwise does nothing.
        A scenario gets its owner when it is created, so few can take another (``ScenarioRegistry.check_owner_change``).
        A queued or running evaluation of a named benchmark runs task files of the present owner, so it also holds the
        change back. The data service then copies the scenario's artifacts and records to items of ``owner``. Raise ``ValueError`` otherwise, and
        ``ScenarioNotFoundError`` for a scenario that does not exist.
        """
        access = self.work.access
        with access.locked(scenario) as current:
            settings = access.registry.storage.read_settings(scenario)
            access.registry.check_owner_change(scenario, settings.owner or scenario, owner)
            if settings.owner != owner:
                if any(open_one.request.benchmark is not None for open_one in current.store.evaluations.active()):
                    raise ValueError(f"scenario {scenario!r} runs an evaluation of a benchmark of {settings.owner!r}")
                settings = replace(settings, owner=owner, owner_change_step="reload")
                access.registry.storage.write_settings(scenario, settings)
            if settings.owner_change_step is not None:
                self.work.finish_owner_copy(scenario, settings=settings, just_loaded=False)

    def check_use(self, scenario: str, trajectories: bool, train_tasks: bool) -> None:
        """Raise ``ValueError`` unless ``scenario`` can train on the items that it is to use (``ingest.check_use``).

        A scenario that mounts no recipe may use any train task: the ``src`` script of a recipe run reads, evaluates
        and trains on them, whatever Reef's own trainer reads (RFC #2370).
        """
        access = self.work.access
        with access.locked(scenario) as current:
            mounts_recipe = access.registry.storage.read_settings(scenario).recipe is not None
            ingest.check_use(current, trajectories, train_tasks and mounts_recipe)

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        """Sync each loaded scenario of ``owner`` among ``scenarios`` with that owner's items.

        A scenario that is not loaded syncs when it opens. A scenario of another owner does not use the items.
        """
        if self.work.data_store is None:
            return
        registry = self.work.access.registry
        for scenario in sorted(set(scenarios)):
            with registry.lock_for(scenario):
                current = registry.get_loaded(scenario)
                if current is None or registry.storage.read_settings(scenario).owner != owner:
                    continue
                self.work.consume_new_records(current, "data")

    def set_evaluation_and_activation(
        self,
        scenario: str,
        *,
        artifact_evaluation: Mapping[str, object] | None,
        activation: object,
        from_recipe: bool = False,
    ) -> Mapping[str, object] | None:
        """Store how Reef evaluates and activates each new artifact of an existing scenario, together.

        ``artifact_evaluation`` is the checked ``ArtifactEvaluationSettings`` as JSON, or None to evaluate none.
        ``activation`` is the scenario's own rule, a built-in rule in the mapping form, or None to follow the
        deployment's rule. ``from_recipe`` is ``ScenarioSettings.activation_from_recipe``: true only when a caller
        repeats a stored rule that has it. Return the rule as stored. Raise ``PluginConfigError`` for an ``activation`` that names
        no built-in rule, and for a changed ``activation`` that ``ScenarioRegistry.check_new_rule`` refuses, such as a
        ``review_kinds`` name that is no part of the harness. Raise ``ValueError`` when the rule that would apply is
        ``evaluated`` and ``artifact_evaluation`` is None, because then no new artifact activates. A refused pair stores nothing.
        The loaded instance applies the rule to the artifacts that training makes from now on.
        """
        stored_activation = checked_activation(activation)
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            current = registry.require(scenario)
            stored = registry.storage.read_settings(scenario)
            settings = replace(
                stored,
                artifact_evaluation=artifact_evaluation,
                activation=stored_activation,
                activation_from_recipe=from_recipe,
            )
            rule = self.changed_rule(scenario, stored, settings)
            registry.storage.write_settings(scenario, settings)
            current.set_activation_rule(rule)
        return stored_activation

    def changed_rule(self, scenario: str, stored: ScenarioSettings, settings: ScenarioSettings) -> ActivationRule:
        """The activation rule that applies to ``scenario`` with ``settings``, which a client gave in place of
        ``stored``, checked. Raise ``PluginConfigError`` for a changed ``activation`` that
        ``ScenarioRegistry.check_new_rule`` refuses, and ``ValueError`` for a rule that reads scores without
        ``artifact_evaluation``."""
        rule = self.work.access.registry.activation_rule(scenario, settings)
        if settings.activation != stored.activation:
            self.work.access.registry.check_new_rule(scenario, settings, rule)
        if settings.artifact_evaluation is None and rule.reads_scores():
            raise ValueError(
                "the evaluated activation activates an artifact only after its evaluation: "
                "set artifact_evaluation, or select another activation"
            )
        return rule

    def creation_activation(
        self, scenario: str, activation: object, recipe: Mapping[str, Any] | None
    ) -> Mapping[str, object] | None:
        """``activation``, the rule that a request gives a new ``scenario`` that mounts ``recipe``, in the form that
        ``ScenarioSettings.activation`` stores. None stays None: the recipe's rule applies. The checks are those of
        ``set_evaluation_and_activation`` for a scenario without ``artifact_evaluation``, and raise the same errors.
        A scenario that exists keeps its rule, so ``activation`` is not checked and the result is None. It stores
        nothing."""
        if self.work.access.registry.directory.has(scenario):
            return None
        stored = ScenarioSettings(recipe=recipe)
        settings = replace(stored, activation=checked_activation(activation))
        if settings.activation is not None:
            self.changed_rule(scenario, stored, settings)
        return settings.activation

    def set_serving_config(self, scenario: str, update: Mapping[str, object]) -> dict[str, Any]:
        """Validate and store the serving configuration under the scenario lock.

        Queue a serving request so inference applies it without an activation. Return the stored
        ``serving_config`` and the ``effective_serving_config``."""
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            current = registry.require(scenario)
            settings = registry.storage.read_settings(scenario)
            config = settings.serving_config.updated(update)
            effective = current.effective_serving_config(config)
            registry.storage.write_settings(scenario, replace(settings, serving_config=config))
            current.set_serving_config(config)
            if self.serving.publisher is not None:
                self.serving.publisher.publish(current)
            return {
                "serving_config": current.serving_config.to_json(),
                "effective_serving_config": effective,
            }

    def check_recipe(self, scenario: str, recipe: object) -> None:
        """Check that ``scenario``, which need not exist, can mount ``recipe`` (``ScenarioRegistry.check_recipe``).
        None, which unmounts a recipe, passes. Raise ``ValueError`` for a recipe that is not an object or null, or
        that the registry refuses."""
        if recipe is None:
            return
        if not isinstance(recipe, Mapping):
            raise ValueError("recipe must be an object or null")
        self.work.access.registry.check_recipe(scenario, recipe)

    def set_recipe(self, scenario: str, recipe: object) -> dict[str, Any]:
        """Mount ``recipe`` on ``scenario``, or unmount its recipe for None (``remove_recipe``), and load the scenario
        again with it (``ScenarioRegistry.set_recipe``). Return the stored setting under ``recipe``. Raise
        ``ValueError`` for a recipe that is not an object or null, or that the registry refuses."""
        if recipe is None:
            return self.remove_recipe(scenario, {})
        if not isinstance(recipe, Mapping):
            raise ValueError("recipe must be an object or null")
        current = self.work.access.registry.set_recipe(scenario, recipe)
        return {"recipe": current.recipe_setting}

    def remove_recipe(self, scenario: str, changes: Mapping[str, Any]) -> dict[str, Any]:
        """Unmount the recipe of ``scenario``, and load the scenario again: it runs the recipe of a scenario that
        mounts none (``RecipeLoader.unmounted``). One write stores all of the change:

        - no ``recipe``, and no ``samples_config``, which sets the samples class of the recipe;
        - the ``activation`` of ``changes``, checked as ``set_evaluation_and_activation`` does; without one, the
          scenario's own rule, else the rule of the recipe (``ScenarioRegistry.activation_without_recipe``), so the
          scenario goes on with the rule that it had, until it mounts another recipe;
        - the ``artifact_evaluation`` of ``changes``, the checked settings as JSON or None, when it holds one.

        A scenario that mounts no recipe only gets ``changes`` (``set_evaluation_and_activation``). Return ``recipe``
        and each setting of ``changes`` as stored. Raise ``ScenarioNotFoundError`` for an unknown scenario, the errors of
        ``set_evaluation_and_activation`` for ``changes``, and ``ValueError`` when a scenario cannot store the rule of the
        recipe, or the scenario does not load without the recipe; then nothing changes.
        """
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            if not registry.directory.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            stored = registry.storage.read_settings(scenario)
            if stored.recipe is None:
                registry.replace_recipe(scenario, stored, stored)
                if changes:
                    self.set_evaluation_and_activation(
                        scenario,
                        artifact_evaluation=changes.get("artifact_evaluation", stored.artifact_evaluation),
                        activation=changes.get("activation", stored.activation),
                        from_recipe=stored.activation_from_recipe and "activation" not in changes,
                    )
            else:
                settings = replace(
                    stored,
                    recipe=None,
                    samples_config={},
                    artifact_evaluation=changes.get("artifact_evaluation", stored.artifact_evaluation),
                    activation=(
                        checked_activation(changes["activation"])
                        if "activation" in changes
                        else registry.activation_without_recipe(scenario, stored)
                    ),
                    activation_from_recipe="activation" not in changes and stored.activation is None,
                )
                if changes:
                    self.changed_rule(scenario, stored, settings)
                registry.replace_recipe(scenario, stored, settings)
            kept = registry.storage.read_settings(scenario)
            values = {"artifact_evaluation": kept.artifact_evaluation, "activation": kept.activation}
            return {"recipe": kept.recipe, **{key: values[key] for key in values if key in changes}}

    def set_samples_config(self, scenario: str, config: object) -> dict[str, Any]:
        """Store ``config`` as the scenario's ``samples_config`` and load the scenario again with it
        (``ScenarioRegistry.set_samples_config``). Return the stored setting under ``samples_config``. Raise
        ``ValueError`` for a config that is not an object of objects by component, or that the registry refuses."""
        if not isinstance(config, Mapping):
            raise ValueError("samples_config must map component names to objects")
        current = self.work.access.registry.set_samples_config(scenario, config)
        return {"samples_config": current.samples_config}

    def scenario_settings(self, scenario: str) -> dict[str, Any]:
        """The settings of an existing scenario as JSON, for ``GET /reef/scenarios/{scenario}/settings``.

        ``training_mode`` is the mode of the recipe that the scenario runs (``Scenario.training_mode``), the mode
        that ``/reef/status`` gives. ``artifact_evaluation`` and
        ``activation`` are the stored settings, or None. ``effective_activation`` is the rule that applies: the
        scenario's ``activation``, else the deployment's. ``serving_config`` is the stored serving config, and
        ``effective_serving_config`` the serving fields of each component with the values that the scenario serves
        with (``Scenario.effective_serving_config``): those of the stored config, which control may have changed
        after this process loaded the scenario, or the deployment's when the runtime refuses the stored config, as
        a load does. ``served`` is what the scenario serves, by component (``ScenarioServing.served_mapping``).
        ``samples_config`` is the stored ``ScenarioSettings.samples_config``. ``recipe`` is the stored ``ScenarioSettings.recipe``: the recipe that the
        scenario mounts, or None for the deployment's. ``model`` is the model that the scenario's root names
        (``Scenario.model``), or None when it names none and the deployment's model answers. ``job_parameters`` are the parameters of a training job by the
        kind of its samples: the recipe's (``PipelineContext.job_parameters``) over the training component's own
        defaults (``TrainingBackendFacts.job_defaults``), which is what a job of the kind trains with and what a
        request's ``parameters`` merge into. A kind that the recipe gives none is left out. Raise
        ``ScenarioNotFoundError`` for an unknown scenario.
        """
        access = self.work.access
        with access.locked(scenario) as current:
            settings = access.registry.storage.read_settings(scenario)
            try:
                effective_serving = current.effective_serving_config(settings.serving_config)
            except ValueError:
                effective_serving = current.effective_serving_config(ServingConfig())
            stepping = current.stepping_trainers()[0].trainer
            job_parameters = stepping.pipeline.context.job_parameters
            # The job loop reads the component's defaults again when it submits a job, and they are not part of a
            # job's ID (``reef.control.trainers.job_loop.JobLoop.submit``). Here they tell a client what a job would train with.
            component = None if stepping.job_loop is None else stepping.job_loop.component
            return {
                "scenario": scenario,
                "training_mode": current.training_mode,
                "artifact_evaluation": settings.artifact_evaluation,
                "activation": settings.activation,
                "effective_activation": access.registry.effective_activation(scenario, settings),
                "serving_config": settings.serving_config.to_json(),
                "effective_serving_config": effective_serving,
                "served": self.serving.served_mapping(current),
                "samples_config": settings.samples_config,
                "recipe": settings.recipe,
                "model": current.model,
                "job_parameters": {
                    kind: (
                        dict(parameters)
                        if component is None
                        else deep_merge(component.facts.job_defaults(kind), parameters)
                    )
                    for kind, parameters in job_parameters.items()
                },
            }
