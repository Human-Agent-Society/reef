"""Build the trainers of one scenario from their specs and the live objects of their holders.

The scenario factory makes one ``TrainerSpec`` for each component that the deployment trains, and gives them to
``build_trainers`` with the objects of the scenario's storage session.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from reef.artifact.components import ScenarioComponents
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.training_slot import TrainingSlot
from reef.core.components import RECORDS_COMPONENT
from reef.observability.base import ExperimentLogger
from reef.protocol.samples import SampleKind
from reef.samples.service.records import ServiceRecordReader
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import ComponentTaskReads, ComponentTaskStorage, TaskReads, TaskStorage
from reef.storage.scenario.data_service import DataServiceReads
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import SampleListing, SampleStore, TrainerSamples
from reef.train.component import ScenarioRoot, TrainingComponent, component_root
from reef.train.harness_backend.job_values import CommittedArtifacts, ComponentArtifacts

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class TrainerSpec:
    """What one trainer is built from, apart from its scenario.

    Values: ``stages`` is the pipeline's stage classes and their configs. ``job_parameters`` is the parameters of
    each job by the kind of its samples; None gives every kind empty parameters. ``component`` is the scenario
    component that the trainer trains, None for a trainer that trains none.

    Live objects from their holder: ``job_component`` runs the trainer's jobs; None is a trainer that only reads
    records. ``data_store`` keeps the data directory of each job; None keeps them in a temporary directory
    (``JobLoop``).

    A trainer with a job component runs in the training mode ``manual``: a job starts from a training request alone.

    Purpose: the scenario factory makes one for each component that it trains
    (``reef.control.scenario.factory.request_trainer_specs``), and ``build_trainer`` builds the trainer.
    """

    stages: PipelineSettings
    job_parameters: Mapping[SampleKind, Mapping[str, Any]] | None = None
    component: str | None = None
    job_component: TrainingComponent | None = None
    data_store: DataStore | None = None
    #: Whether the trainer must start from the scenario's root. When it is false and the job component refuses the
    #: root, the trainer has no start: it trains the requests that name ``train_from``, until a person sets a start.
    needs_root_start: bool = True
    #: The component that the trainer's committed states name (``JobLoopState.component``), or None.
    state_component: str | None = None


@dataclass(frozen=True)
class ComponentTrainerSpecs:
    """The trainer specs of a scenario of several trainers.

    Values: ``specs`` holds the spec of each component's trainer under the component's name, in the order that the
    trainers are built.

    Purpose: the scenario factory makes one for a deployment that trains several components, and ``build_trainers``
    builds one trainer for each component.
    """

    specs: Mapping[str, TrainerSpec]


def build_trainer(
    spec: TrainerSpec,
    scenario: str,
    records: RecordStore,
    *,
    algorithm_state: Mapping[str, Any] | None = None,
    experiment_logger: ExperimentLogger | None = None,
    task_storage: TaskStorage | None = None,
    task_reads: TaskReads | None = None,
    sample_listing: SampleListing | None = None,
    data_service: DataServiceReads | None = None,
    artifacts: ComponentArtifacts | None = None,
    samples: TrainerSamples | None = None,
    root: ScenarioRoot | None = None,
    model: str | None = None,
    training_slot: TrainingSlot | None = None,
) -> Trainer:
    """Build the trainer of ``spec`` for the scenario ``scenario``.

    With ``spec.job_component``, the trainer submits jobs through a ``JobLoop`` on it, whose scenario component is the
    component of ``artifacts``, and a trainer with no ``algorithm_state`` starts from ``root``. Without it, the
    trainer only reads records. Each job carries ``model``, the model that the scenario names, or None, and each
    submission binds ``training_slot``, the process's training, to the scenario when it is given. ``records``,
    ``task_storage``, ``task_reads`` and ``samples`` belong to the scenario's storage session (``Trainer.build``).

    Raise ``PluginConfigError`` when a stage refuses its config.
    """
    if spec.job_component is None:
        job_loop = None
    else:
        job_loop = JobLoop(
            spec.job_component,
            scenario=scenario,
            scenario_component=None if artifacts is None else artifacts.component,
            scenario_model=model,
            data_store=spec.data_store,
            training_slot=training_slot,
            state_component=spec.state_component,
        )
    return Trainer.build(
        scenario,
        records,
        pipeline_factory=partial(TrainingPipeline.of, spec.stages),
        job_loop=job_loop,
        root=root,
        job_parameters=spec.job_parameters,
        algorithm_state=algorithm_state,
        needs_root_start=spec.needs_root_start,
        experiment_logger=experiment_logger,
        # A trainer without jobs has no mode of its own, and its jobs class (``NoJobData``) takes no request.
        training_mode="auto" if job_loop is None else "manual",
        task_storage=task_storage,
        task_reads=task_reads,
        sample_listing=sample_listing,
        # A stage reads records again through the data service when the deployment names it.
        record_reader=(
            None if data_service is None else ServiceRecordReader(data_service.url, data_service.credentials, scenario)
        ),
        samples=samples,
    )


def trainer_component(trained: str | None, components: ScenarioComponents) -> str:
    """The component that the lone trainer of a scenario that serves ``components`` binds: the component that it
    trains (``trained``) when the scenario serves it, else the one component of a scenario that serves one, else the
    records component (``RECORDS_COMPONENT``)."""
    if trained is not None and trained in components.names:
        return trained
    if components.single and components.names:
        return components.names[0]
    return RECORDS_COMPONENT


def close_trainers(trainers: Sequence[ComponentTrainer]) -> None:
    """Close ``trainers`` after the build of their scenario failed. An error of one close is logged, so each other
    trainer still closes and the caller raises the error of the build."""
    for component_trainer in trainers:
        try:
            component_trainer.trainer.close()
        except Exception:
            logger.exception("the trainer of %r did not close", component_trainer.component)


def build_trainers(
    specs: TrainerSpec | ComponentTrainerSpecs,
    scenario: str,
    records: RecordStore,
    *,
    components: ScenarioComponents,
    algorithm_states: Mapping[str, Mapping[str, Any] | None],
    trainer_keys: Mapping[str, str] | None = None,
    experiment_logger: ExperimentLogger | None = None,
    task_storage: TaskStorage | None = None,
    task_reads: TaskReads | None = None,
    sample_listing: SampleListing | None = None,
    data_service: DataServiceReads | None = None,
    artifacts: CommittedArtifacts | None = None,
    samples: SampleStore | None = None,
    root: ScenarioRoot | None = None,
    model: str | None = None,
    training_slot: TrainingSlot | None = None,
) -> tuple[ComponentTrainer, ...]:
    """Build every trainer of the scenario ``scenario`` with ``build_trainer``, each bound to the component that
    it evolves.

    ``specs`` is the scenario's one spec, or the specs of its several components:

    - ``ComponentTrainerSpecs`` give one trainer for each component, in the order of ``specs``. Each trainer gets its
      own view of the scenario's objects: the committed artifacts of the component, and the component's directory of
      ``root``.
    - One ``TrainerSpec`` gives one trainer. It is bound to the scenario's only component, or to ``records`` when
      the scenario serves none.

    ``trainer_keys`` gives the key of each trainer in the scenario's stores, by component (``TrainerStores.key_of``).
    Without one, the key is the component's name with ``ComponentTrainerSpecs``, and ``""`` with one ``TrainerSpec``. A
    trainer reads the samples of its key, and the task stores under ``<key>/``; with the key ``""``, the task stores
    without a prefix.

    ``components`` is what the scenario serves. ``algorithm_states`` holds each trainer's recovered state under its
    component name; a trainer with none is new. ``records`` is the scenario's records, ``task_storage`` opens the
    generated task stores of its session, ``task_reads`` opens their reads for the stages (``task_storage`` when
    None), ``sample_listing`` lists its samples for the stages (``samples`` when None), ``data_service`` is where the
    stages read records again (``ServiceRecordReader``; the trainer's stores when None), and ``samples`` is the samples that it trains on. ``artifacts`` reads the
    scenario's committed snapshots, and ``root`` is its root snapshot, where a new trainer starts. ``model`` is the
    model that the scenario names, or None; each trainer's jobs carry it (``TrainingJob.model``). Each submission binds
    ``training_slot`` to the scenario when it is given (``JobLoop``). The scenario runs
    the trainers as separate workers that take turns, one step at a time.

    Raise ``ValueError`` when one ``TrainerSpec`` is given for a scenario that serves several components. When a
    trainer fails to build, the ones that were built before it are closed.

    Purpose: the scenario factory calls it once for each scenario that it recovers, with the specs of the
    components that the scenario trains (``reef.control.scenario.factory.request_trainer_specs``).
    """
    if isinstance(specs, ComponentTrainerSpecs):
        trainers: list[ComponentTrainer] = []
        try:
            for component, spec in specs.specs.items():
                key = component if trainer_keys is None else trainer_keys[component]
                trainer = build_trainer(
                    spec,
                    scenario,
                    records,
                    algorithm_state=algorithm_states.get(component),
                    experiment_logger=experiment_logger,
                    task_storage=(
                        task_storage if task_storage is None or not key else ComponentTaskStorage(task_storage, key)
                    ),
                    task_reads=task_reads if task_reads is None or not key else ComponentTaskReads(task_reads, key),
                    sample_listing=sample_listing,
                    data_service=data_service,
                    artifacts=None if artifacts is None else ComponentArtifacts(artifacts, component),
                    samples=None if samples is None else samples.for_trainer(key),
                    root=None if root is None else component_root(root, component),
                    model=model,
                    training_slot=training_slot,
                )
                trainers.append(ComponentTrainer(component, trainer, key))
        except BaseException:
            close_trainers(trainers)
            raise
        return tuple(trainers)
    component = trainer_component(specs.component, components)
    key = "" if trainer_keys is None else trainer_keys[component]
    trainer = build_trainer(
        specs,
        scenario,
        records,
        algorithm_state=algorithm_states.get(component),
        experiment_logger=experiment_logger,
        task_storage=task_storage if task_storage is None or not key else ComponentTaskStorage(task_storage, key),
        task_reads=task_reads if task_reads is None or not key else ComponentTaskReads(task_reads, key),
        sample_listing=sample_listing,
        data_service=data_service,
        artifacts=None if artifacts is None else ComponentArtifacts(artifacts, component),
        samples=None if samples is None else samples.for_trainer(key),
        root=(
            root
            if root is None or components.single or component not in components.names
            else component_root(root, component)
        ),
        model=model,
        training_slot=training_slot,
    )
    return (ComponentTrainer(component, trainer, key),)
