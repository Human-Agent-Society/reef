"""Scenario settings, ownership, sync, and contract collaborator for ``Dispatcher``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.control import ingest
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.committer_artifacts import ComponentArtifact
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.serving import ScenarioServing
from reef.control.workers.data_sync import ItemSync
from reef.control.workers.served_models import ServedModelsPublisher
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.serving_config import ServingConfig
from reef.core.values import deep_merge
from reef.core.work.data import check_owner
from reef.evaluation.activation import activation_setting, scenario_activation_reference
from reef.protocol.base import ReefError
from reef.protocol.samples import SAMPLE_KINDS
from reef.storage.data.store import DataStore
from reef.storage.data.sync import ScenarioUses
from reef.storage.scenario.store import ScenarioStorage


class DispatcherSettingsHost(ABC):
    """Supply the services that read and change one deployment's scenario settings.

    ``access`` locks instances in ``registry``, whose settings live in ``storage``.
    Serving and local workers use those same instances. The data store and publisher are
    optional. Copy and sample requests apply to the named scenario in this deployment.
    """

    registry: ScenarioRegistry
    access: ScenarioAccess
    storage: ScenarioStorage
    serving: ScenarioServing
    data_store: DataStore | None
    publisher: ServedModelsPublisher | None
    local_workers: LocalTrainingWorkers

    @abstractmethod
    def request_artifact_copy(self, scenario: str, *, artifact_ids: Sequence[str] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def request_samples(self, current: Scenario, trigger: str) -> None:
        raise NotImplementedError


class DispatcherSettings(ItemSync, ScenarioUses):
    """Apply scenario settings within one deployment.

    Values: ``dispatcher`` is the single ``DispatcherSettingsHost`` whose registry, storage and workers
    serve the same scenarios. All reads and changes use that host. This object keeps no copy of the settings.

    Purpose: the dispatcher uses this object to report and change scenario settings. Data writes use
    ``ScenarioUses`` to check ownership and item use. The sync worker calls ``sync_items`` after a write.
    """

    def __init__(self, dispatcher: DispatcherSettingsHost) -> None:
        self.dispatcher = dispatcher

    def scenario_contract(self, scenario: str) -> dict[str, Any]:
        """What ``scenario`` accepts. ``parameters_schema`` is the JSON Schema of a training job's parameters, by the
        kind of its samples: only the kinds whose schema the training backend's facts declare
        (``TrainingBackendFacts.parameters_schema``). ``report_schema`` is the JSON Schema of a report body
        (``Report.json_schema``) of the scenario's report type, or ``None`` when the recipe declares none."""
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.registry.require(scenario)
            pipeline = current.trainer.pipeline
            component = current.training_component
            schemas = {
                kind: None if component is None else component.facts.parameters_schema(kind) for kind in SAMPLE_KINDS
            }
            return {
                "scenario": scenario,
                # The class name of the recipe's jobs class, which the recipe reports: it may run in another process.
                "jobs": pipeline.facts.jobs_class.rpartition(":")[2].rpartition(".")[2],
                "training_mode": current.trainer.pipeline.training_mode,
                "status": dict(current.trainer.pipeline_status()),
                "required_request_types": sorted(rt.value for rt in pipeline.required_request_types),
                "parameters_schema": {kind: schema for kind, schema in schemas.items() if schema is not None},
                "report_schema": None if current.report_type is None else current.report_type.json_schema(),
            }

    def train_from(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer of ``scenario`` from ``artifact_id``; what serves stays."""
        with self.dispatcher.registry.lock_for(scenario):
            return self.dispatcher.registry.require(scenario).train_from(artifact_id, component)

    def scenario_owner(self, scenario: str) -> str | None:
        """The owner of ``scenario`` in the data store, or None when the scenario does not exist.

        A scenario that the data sync has not opened yet has the owner with its own name.
        """
        if not self.dispatcher.registry.has(scenario):
            return None
        return self.dispatcher.storage.read_settings(scenario).owner or scenario

    def set_scenario_owner(self, scenario: str, owner: str) -> None:
        """Give ``scenario`` the owner ``owner``, and load it again, so that it reads the items of that owner.

        A scenario gets its owner when it is created, so only a scenario that still has the default owner (its
        own name) and uses none of its trajectory or task items can take another. The data service then copies the
        scenario's artifacts and records to items of ``owner``. Raise ``ValueError`` otherwise, and
        ``ScenarioNotFoundError`` for a scenario that does not exist.
        """
        check_owner(owner)
        with self.dispatcher.access.locked(scenario) as current:
            settings = self.dispatcher.storage.read_settings(scenario)
            if settings.owner == owner:
                return
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            if settings.owner != scenario or (samples is not None and samples.page(limit=1)):
                raise ValueError(f"scenario {scenario!r} has the owner {settings.owner!r}; it is set at creation")
            self.dispatcher.storage.write_settings(scenario, replace(settings, owner=owner))
        self.dispatcher.registry.reload(scenario)
        # A copy that ran before, such as the one that the creation commit asked for, filled the default owner's
        # store; the new owner's store gets the scenario's artifacts too.
        self.dispatcher.request_artifact_copy(scenario)

    def check_use(self, scenario: str, trajectories: bool, train_tasks: bool) -> None:
        """Raise ``ValueError`` unless ``scenario`` can train on the items that it is to use (``ingest.check_use``)."""
        with self.dispatcher.access.locked(scenario) as current:
            ingest.check_use(current, trajectories, train_tasks)

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        """Sync each loaded scenario of ``owner`` among ``scenarios`` with that owner's items (``apply_sync``).

        A scenario that is not loaded syncs when it opens. A scenario of another owner does not use the items.
        """
        if self.dispatcher.data_store is None:
            return
        for scenario in sorted(set(scenarios)):
            with self.dispatcher.registry.lock_for(scenario):
                current = self.dispatcher.registry.get_loaded(scenario)
                if current is not None and self.dispatcher.storage.read_settings(scenario).owner == owner:
                    self.apply_sync(current, owner)

    def apply_sync(self, current: Scenario, owner: str) -> None:
        """Wake the workers of the loaded scenario ``current``, which read the items that the write changed, and queue
        a record selection, which reads the record items that it uses. The caller holds the scenario's lock.
        """
        if self.dispatcher.data_store is None:
            raise ReefError("this dispatcher has no data store")
        self.dispatcher.request_samples(current, "data")
        self.dispatcher.local_workers.wake(current)
        for component_trainer in current.trainers:
            if not component_trainer.trainer.trains:
                component_trainer.trainer.data.read_new_records()

    def set_evaluation_and_activation(
        self,
        scenario: str,
        *,
        artifact_evaluation: Mapping[str, object] | None,
        activation: object,
    ) -> Mapping[str, object] | None:
        """Store how Reef evaluates and activates each new artifact of an existing scenario, together.

        ``artifact_evaluation`` is the checked ``ArtifactEvaluationSettings`` as JSON, or None to evaluate none.
        ``activation`` is the scenario's own rule, a built-in rule in the mapping form, or None to follow the
        deployment's rule. Return the rule as stored. Raise ``PluginConfigError`` for an ``activation`` that names
        no built-in rule. Raise ``ValueError`` when the rule that would apply is ``evaluated`` and
        ``artifact_evaluation`` is None, because then no new artifact activates. A refused pair stores nothing.
        The loaded instance applies the rule to the artifacts that training makes from now on.
        """
        stored_activation = (
            None if activation is None else activation_setting(scenario_activation_reference(activation))
        )
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.registry.require(scenario)
            settings = replace(
                self.dispatcher.storage.read_settings(scenario),
                artifact_evaluation=artifact_evaluation,
                activation=stored_activation,
            )
            rule = self.dispatcher.registry.activation_rule(scenario, settings)
            if artifact_evaluation is None and rule.reads_scores():
                raise ValueError(
                    "the evaluated activation activates an artifact only after its evaluation: "
                    "set artifact_evaluation, or select another activation"
                )
            self.dispatcher.storage.write_settings(scenario, settings)
            current.set_activation_rule(rule)
        return stored_activation

    def set_serving_config(self, scenario: str, update: Mapping[str, object]) -> dict[str, Any]:
        """Validate and store the serving configuration under the scenario lock.

        Queue a serving request so inference applies it without an activation. Return the stored
        ``serving_config`` and the ``effective_serving_config``."""
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.registry.require(scenario)
            settings = self.dispatcher.storage.read_settings(scenario)
            config = settings.serving_config.updated(update)
            effective = current.effective_serving_config(config)
            self.dispatcher.storage.write_settings(scenario, replace(settings, serving_config=config))
            current.set_serving_config(config)
            if self.dispatcher.publisher is not None:
                self.dispatcher.publisher.publish(current)
            return {
                "serving_config": current.serving_config.to_json(),
                "effective_serving_config": effective,
            }

    def set_samples_config(self, scenario: str, config: object) -> dict[str, Any]:
        """Store ``config`` as the scenario's ``samples_config`` and load the scenario again with it
        (``ScenarioRegistry.set_samples_config``). Return the stored setting under ``samples_config``. Raise
        ``ValueError`` for a config that is not an object of objects by component, or that the registry refuses."""
        if not isinstance(config, Mapping):
            raise ValueError("samples_config must map component names to objects")
        current = self.dispatcher.registry.set_samples_config(scenario, config)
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
        with self.dispatcher.access.locked(scenario) as current:
            settings = self.dispatcher.storage.read_settings(scenario)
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
                "effective_activation": self.dispatcher.registry.effective_activation(scenario, settings),
                "serving_config": settings.serving_config.to_json(),
                "effective_serving_config": effective_serving,
                "served": self.dispatcher.serving.served_mapping(current),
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
