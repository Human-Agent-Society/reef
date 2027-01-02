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
from reef.core.recipe_rounds.report_schema import request_body_schema
from reef.core.serving_config import ServingConfig
from reef.evaluation.activation import activation_setting, check_rule_can_activate, scenario_activation_reference
from reef.protocol.records import RequestType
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
        """What ``scenario`` accepts. ``required_request_types`` names the records that a scenario can
        store. ``parameters_schema`` is the JSON Schema of a training job's parameters, by the
        kind of its samples: only the kinds whose schema the training backend's facts declare
        (``TrainingBackendFacts.parameters_schema``). ``report_schema`` is the JSON Schema of a report body that the
        scenario's running recipe run stores (``RecipeRun.report_schema``, with ``agent_record_id``:
        ``request_body_schema``), and ``None`` when it stores none. The run comes from the store, not from memory: the
        data service answers this too, and control changes the runs."""
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            current = registry.require(scenario)
            component = current.training_component
            schemas = {
                kind: None if component is None else component.facts.parameters_schema(kind) for kind in SAMPLE_KINDS
            }
            run = scenario_recipe_runs(current).running()
            return {
                "scenario": scenario,
                "status": dict(current.trainer.record_loss_status()),
                "required_request_types": [kind.value for kind in RequestType],
                "parameters_schema": {kind: schema for kind, schema in schemas.items() if schema is not None},
                "report_schema": (
                    None if run is None or run.report_schema is None else request_body_schema(run.report_schema)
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

    def check_use(self, scenario: str, trajectories: bool) -> None:
        """Raise ``ValueError`` unless ``scenario`` can train on the items that it is to use (``ingest.check_use``)."""
        with self.work.access.locked(scenario) as current:
            ingest.check_use(current, trajectories)

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        """Wake the local training workers of each loaded scenario among ``scenarios``.

        A scenario that is not loaded syncs when it opens. This takes no scenario lock and checks no owner, so a
        held lock on one scenario cannot delay data writes of other scenarios; a wake for a scenario of another owner
        runs a cycle that finds nothing.
        """
        if self.work.data_store is None:
            return
        for scenario in sorted(set(scenarios)):
            self.work.wake_training(scenario)

    def change_settings(self, scenario: str, changes: Mapping[str, Any]) -> dict[str, object]:
        """Check ``changes`` and store them in one write, so that a refused change stores nothing.

        ``changes`` holds one or more of these keys. A key that it leaves out keeps its stored value, also a stored
        ``activation`` that Reef refuses now.

        - ``artifact_evaluation``: the checked ``ArtifactEvaluationSettings`` as JSON, or None to evaluate none.
        - ``activation``: the scenario's own rule, a built-in rule in the mapping form, or None for the default
          rule, ``always``. The loaded instance applies it to the artifacts that training makes from now on.
        - ``serving_config``: the serving fields to merge into the stored ones (``ServingConfig.updated``). Control
          queues a serving request, so inference applies them without an activation.

        Return each changed setting as stored, and ``effective_serving_config`` with ``serving_config``. Raise
        ``PluginConfigError`` for an ``activation`` that names no built-in rule, and for a changed ``activation`` that
        ``check_rule_can_activate`` refuses. Raise ``ValueError`` when the rule that would apply is ``evaluated`` and
        ``artifact_evaluation`` is None, because then no new artifact activates, and for serving fields that the
        runtime refuses.
        """
        checked = dict(changes)
        if "activation" in checked:
            checked["activation"] = checked_activation(checked["activation"])
        registry = self.work.access.registry
        with registry.lock_for(scenario):
            current = registry.require(scenario)
            stored = registry.storage.read_settings(scenario)
            if "serving_config" in checked:
                checked["serving_config"] = stored.serving_config.updated(checked["serving_config"])
            settings = replace(stored, **checked)
            sets_rule = "artifact_evaluation" in checked or "activation" in checked
            rule = self.changed_rule(stored, settings) if sets_rule else None
            result: dict[str, object] = {}
            if "artifact_evaluation" in checked:
                result["artifact_evaluation"] = settings.artifact_evaluation
            if "activation" in checked:
                result["activation"] = settings.activation
            if "serving_config" in checked:
                result["serving_config"] = settings.serving_config.to_json()
                result["effective_serving_config"] = current.effective_serving_config(settings.serving_config)
            registry.storage.write_settings(scenario, settings)
            if rule is not None:
                current.set_activation_rule(rule)
            if "serving_config" in checked:
                current.set_serving_config(settings.serving_config)
                if self.serving.publisher is not None:
                    self.serving.publisher.publish(current)
            return result

    def changed_rule(self, stored: ScenarioSettings, settings: ScenarioSettings) -> ActivationRule:
        """The activation rule that applies to a scenario with ``settings``, which a client gave in place of
        ``stored``, checked. Raise ``PluginConfigError`` for a changed ``activation`` that ``check_rule_can_activate``
        refuses, and ``ValueError`` for a rule that reads scores without ``artifact_evaluation``."""
        rule = self.work.access.registry.activation_rule(settings)
        if settings.activation != stored.activation:
            check_rule_can_activate(rule)
        if settings.artifact_evaluation is None and rule.reads_scores():
            raise ValueError(
                "the evaluated activation activates an artifact only after its evaluation: "
                "set artifact_evaluation, or select another activation"
            )
        return rule

    def creation_activation(self, scenario: str, activation: object) -> Mapping[str, object] | None:
        """``activation``, the rule that a request gives a new ``scenario``, in the form that
        ``ScenarioSettings.activation`` stores. None stays None: the default rule applies. The checks are those of
        ``change_settings`` for a scenario without ``artifact_evaluation``, and raise the same errors.
        A scenario that exists keeps its rule, so ``activation`` is not checked and the result is None. It stores
        nothing."""
        if self.work.access.registry.directory.has(scenario):
            return None
        stored = ScenarioSettings()
        settings = replace(stored, activation=checked_activation(activation))
        if settings.activation is not None:
            self.changed_rule(stored, settings)
        return settings.activation

    def scenario_settings(self, scenario: str) -> dict[str, Any]:
        """The settings of an existing scenario as JSON, for ``GET /reef/scenarios/{scenario}/settings``.

        ``artifact_evaluation`` and
        ``activation`` are the stored settings, or None. ``effective_activation`` is the rule that applies: the
        scenario's ``activation``, or ``never`` when Reef refuses the stored one, else ``always``.
        ``serving_config`` is the stored serving config, and
        ``effective_serving_config`` the serving fields of each component with the values that the scenario serves
        with (``Scenario.effective_serving_config``): those of the stored config, which control may have changed
        after this process loaded the scenario, or the deployment's when the runtime refuses the stored config, as
        a load does. ``serves`` is the stored flag (``ScenarioSettings.serves``), and ``served`` is
        what the scenario serves, by component (``ScenarioServing.served_mapping``).
        ``model`` is the model that the scenario's root names
        (``Scenario.model``), or None when it names none and the deployment's model answers. ``start`` is what the
        scenario was created from (``RootSource.to_dict``). ``job_parameters`` are the parameters of a training job by the
        kind of its samples: the training component's own
        defaults (``TrainingBackendFacts.job_defaults``), which is what a job of the kind trains with and what a
        request's ``parameters`` merge into. Raise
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
            # The job loop reads the component's defaults again when it submits a job, and they are not part of a
            # job's ID (``reef.control.trainers.job_loop.JobLoop.submit``). Here they tell a client what a job would train with.
            component = None if stepping.job_loop is None else stepping.job_loop.component
            return {
                "scenario": scenario,
                "artifact_evaluation": settings.artifact_evaluation,
                "activation": settings.activation,
                "effective_activation": access.registry.effective_activation(settings),
                "serving_config": settings.serving_config.to_json(),
                "effective_serving_config": effective_serving,
                "serves": settings.serves,
                "served": self.serving.served_mapping(current),
                "model": current.model,
                "start": current.start.to_dict(),
                "job_parameters": {
                    kind: {} if component is None else dict(component.facts.job_defaults(kind))
                    for kind in SAMPLE_KINDS
                },
            }
