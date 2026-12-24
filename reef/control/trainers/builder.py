"""Build the trainers of one scenario from a recipe's values and the live objects of their holders.

A recipe is configuration: it builds no trainer (RFC #1390). The scenario factory reads a ``TrainerSpec`` from the
recipe, or one for each component of a composite recipe, and gives it to ``build_trainers`` with the objects of
the scenario's storage session.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from reef.artifact.components import ScenarioComponents
from reef.control.recipe.host import RecipeHost
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.recipe_calls import RecipeCalls
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.training_slot import TrainingSlot
from reef.core.components import RECORDS_COMPONENT
from reef.observability.base import ExperimentLogger
from reef.protocol.reports import Report
from reef.protocol.samples import SampleKind
from reef.samples.generated_tasks.training import TASK_STORE_NAME
from reef.samples.service.generating import QueuedGenerations
from reef.samples.service.making import QueuedSampleSets
from reef.samples.service.records import ServiceRecordReader
from reef.storage.coordination.work_queue import WorkQueue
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

    Values from the recipe: ``name`` is the recipe's name, for error messages. ``stages`` is the pipeline's stage
    classes and their configs. ``report_type`` is the report contract, or None for any report. ``training_mode`` is
    ``auto`` or ``manual``. ``job_parameters`` is the parameters of each job by the kind of its samples; None gives
    every kind empty parameters. ``component`` is the scenario component that the recipe trains
    (``Recipe.trained_component``), None for a recipe that trains none.

    Live objects from their holder: ``job_component`` runs the trainer's jobs; None is a trainer that only reads
    records. ``data_store`` keeps the data directory of each job; None keeps them in a temporary directory
    (``JobLoop``). ``sample_queue`` is the queue to which the trainer's stage sends its record sets, whose samples
    the samples service makes (``QueuedSampleSets``); None makes them in this process. ``samples_in_process`` is
    whether the process also runs the samples service (``send_samples``).

    Purpose: the scenario factory reads one from a recipe (``reef.control.scenario.factory.read_trainer_specs``), and
    ``build_trainer`` builds the trainer.
    """

    name: str
    stages: PipelineSettings
    report_type: type[Report] | None = None
    training_mode: str = "auto"
    job_parameters: Mapping[SampleKind, Mapping[str, Any]] | None = None
    component: str | None = None
    job_component: TrainingComponent | None = None
    data_store: DataStore | None = None
    sample_queue: WorkQueue | None = None
    samples_in_process: bool = False
    #: Where the trainer keeps the calls that control makes for its recipe; None in a process that makes none.
    recipe_calls: RecipeCalls | None = None
    #: Where the trainer's recipe runs; None runs it in this process.
    recipe_host: RecipeHost | None = None
    #: Whether the trainer must start from the scenario's root. When it is false and the job component refuses the
    #: root, the trainer has no start: it trains the requests that name ``train_from``, until a person sets a start.
    needs_root_start: bool = True
    #: The component that the trainer's committed states name (``JobLoopState.component``), or None.
    state_component: str | None = None

    def __post_init__(self) -> None:
        if self.training_mode not in ("auto", "manual"):
            raise ValueError("training_mode must be 'auto' or 'manual'")


@dataclass(frozen=True)
class ComponentTrainerSpecs:
    """The trainer specs of a scenario of several trainers.

    Values: ``specs`` holds the spec of each component's trainer under the component's name, in the order that the
    trainers are built. ``report_type`` is the report contract that the scenario's ingress checks, or None for any
    report.

    Purpose: the scenario factory reads one from a composite recipe, or makes one for a scenario that trains several
    components on training requests, and ``build_trainers`` builds one trainer for each component.
    """

    specs: Mapping[str, TrainerSpec]
    report_type: type[Report] | None = None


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
    admitted_report_type: type[Report] | None = None,
    training_slot: TrainingSlot | None = None,
) -> Trainer:
    """Build the trainer of ``spec`` for the scenario ``scenario``.

    With ``spec.job_component``, the trainer submits jobs through a ``JobLoop`` on it, whose scenario component is
    the component of ``artifacts``, and a trainer with no ``algorithm_state`` starts from ``root``. Without it, the
    trainer only reads records. Each job carries ``model``, the model that the scenario names, or None, and each
    submission binds ``training_slot``, the process's training, to the scenario when it is given. ``admitted_report_type`` is the
    contract that the scenario's ingress admits, when several trainers share it (``Trainer.build``). ``records``, ``task_storage``, ``task_reads`` and ``samples`` belong to the
    scenario's storage session (``Trainer.build``).

    Raise ``PluginConfigError`` when a stage refuses its config, or when a trainer that trains has no
    ``job_samples``.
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
        pipeline_factory=partial(
            TrainingPipeline.of,
            spec.stages,
            host=spec.recipe_host,
            data_service=data_service,
            recipe_calls=spec.recipe_calls,
        ),
        job_loop=job_loop,
        root=root,
        job_parameters=spec.job_parameters,
        algorithm_state=algorithm_state,
        report_type=spec.report_type,
        admitted_report_type=admitted_report_type,
        needs_root_start=spec.needs_root_start,
        experiment_logger=experiment_logger,
        training_mode=spec.training_mode,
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
    """The component that the one trainer of a recipe that is no composite binds in a scenario that serves
    ``components``: the component that the recipe trains (``trained``) when the scenario serves it, else the one
    component of a scenario that serves one, else the records component (``RECORDS_COMPONENT``)."""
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
      ``root``. Each trainer releases the reports that
      ``ComponentTrainerSpecs.report_type`` admits and its own contract refuses.
    - One ``TrainerSpec`` gives one trainer. It is bound to the scenario's only component, or to ``records`` when
      the scenario serves none.

    ``trainer_keys`` gives the key of each trainer in the scenario's stores, by component (``TrainerStores.key_of``).
    Without one, the key is the component's name with ``ComponentTrainerSpecs``, and ``""`` with one ``TrainerSpec``. A
    trainer reads the samples of its key, and the task stores under ``<key>/``; with the key ``""``, the task stores
    without a prefix.

    A spec with a ``sample_queue`` has its trainer's stage send its record sets there (``send_samples``).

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

    Purpose: the scenario factory calls it once for each scenario that it recovers, with the specs that it reads
    from the scenario's recipe (``reef.control.scenario.factory.read_trainer_specs``).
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
                    # Ingress admits what any component accepts; each trainer then releases the reports shaped for
                    # another.
                    admitted_report_type=specs.report_type,
                )
                trainers.append(ComponentTrainer(component, trainer, key))
                send_samples(spec, trainer, scenario, component, key)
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
    trainers = [ComponentTrainer(component, trainer, key)]
    try:
        send_samples(specs, trainer, scenario, component, key)
    except BaseException:
        close_trainers(trainers)
        raise
    return tuple(trainers)


def send_samples(spec: TrainerSpec, trainer: Trainer, scenario: str, component: str, trainer_key: str) -> None:
    """Have the stage of ``trainer``, the trainer ``trainer_key`` of ``component`` in ``scenario``, send its work to
    the samples service through ``spec.sample_queue``. Without a queue, the stage does all of it itself.

    - Its record sets (``TrainingPipeline.use_sample_queue``): the recipe asks for their samples, and the pipeline
      queues them (``QueuedSampleSets``). In a process that runs the samples service, only when its class calls a
      model (``Samples.model_call_concurrency``); the stage makes the other samples itself.
    - The jobs of a generated-task stage's rounds (``TrainingPipeline.use_generations``, ``QueuedGenerations``),
      always: the recipe asks for them, and the pipeline queues them, so the stage owns no thread and no queue.
    """
    pipeline = trainer.pipeline
    queue = spec.sample_queue
    if queue is None:
        return
    samples_config = spec.stages.samples.config
    if not spec.samples_in_process or pipeline.facts.model_call_concurrency > 0:
        pipeline.use_sample_queue(
            QueuedSampleSets(
                queue,
                scenario,
                component=component,
                trainer=trainer_key,
                samples_class=pipeline.facts.samples_class,
                samples_config=samples_config,
                report_type=spec.report_type,
                source=spec.stages.source,
            )
        )
    task_storage = pipeline.stores.task_storage
    generation = pipeline.facts.generation
    if generation is not None and task_storage is not None:
        pipeline.use_generations(
            QueuedGenerations(
                queue,
                scenario,
                component=component,
                trainer=trainer_key,
                samples_class=pipeline.facts.samples_class,
                samples_config=samples_config,
                report_type=spec.report_type,
                generation=generation,
                task_store=task_storage.open(TASK_STORE_NAME),
            )
        )
