"""The samples service: it turns a scenario's new records into samples through the ``samples`` work queue.

``worker`` holds the queue protocol (``request_selection``), the ``SampleProducers`` contract and the
``SamplesWorker``. ``making`` holds the ``make_samples`` items: the samples of record sets that control formed, which
control queues (``QueuedSampleRequests``) and the samples service makes (``SampleMaker``). ``generating`` holds the
``generate_tasks`` items: the jobs of a generated-task stage's rounds, which control queues (``QueuedGenerations``)
and the samples service runs (``TaskGeneration``). ``records`` reads a trainer's records again by ID
(``TrainerRecords``). The service runs the samples classes (``reef.samples``).
"""

from reef.samples.service.generating import (
    GENERATE_TASKS_KIND,
    GENERATE_TASKS_KIND_CONTRACT,
    GeneratedTasks,
    QueuedGenerations,
    TaskGeneration,
    TaskWork,
)
from reef.samples.service.making import (
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    SAMPLES_QUEUE,
    MadeSamples,
    MadeSet,
    QueuedSampleRequests,
    SampleMaker,
    SampleSources,
    SampleWork,
    ScenarioStores,
    SetToMake,
    StoredSampleSources,
)
from reef.samples.service.worker import (
    BACKGROUND_POLL_METADATA_KEY,
    BACKGROUND_POLL_SECONDS,
    MAX_BACKGROUND_POLL_SECONDS,
    PROGRESS_METADATA_KEY,
    RECORD_SELECTION_KIND,
    RECORD_SELECTION_KIND_CONTRACT,
    SAMPLES_CONTRACT,
    TRIGGER_METADATA_PREFIX,
    TRIGGERS,
    ItemSelection,
    ProducedSamples,
    RecordSelection,
    SampleProducers,
    SamplesWorker,
    Selection,
    SelectionProgress,
    SelectionRequest,
    background_poll_seconds,
    request_selection,
    running_progress,
    selection_key,
    selection_triggers,
)

__all__ = [
    "BACKGROUND_POLL_METADATA_KEY",
    "BACKGROUND_POLL_SECONDS",
    "GENERATE_TASKS_KIND",
    "GENERATE_TASKS_KIND_CONTRACT",
    "MAKE_SAMPLES_KIND",
    "MAKE_SAMPLES_KIND_CONTRACT",
    "MAX_BACKGROUND_POLL_SECONDS",
    "PROGRESS_METADATA_KEY",
    "RECORD_SELECTION_KIND",
    "RECORD_SELECTION_KIND_CONTRACT",
    "SAMPLES_CONTRACT",
    "SAMPLES_QUEUE",
    "TRIGGERS",
    "TRIGGER_METADATA_PREFIX",
    "GeneratedTasks",
    "ItemSelection",
    "MadeSamples",
    "MadeSet",
    "ProducedSamples",
    "QueuedGenerations",
    "QueuedSampleRequests",
    "RecordSelection",
    "SampleMaker",
    "SampleProducers",
    "SampleSources",
    "SampleWork",
    "SamplesWorker",
    "ScenarioStores",
    "Selection",
    "SelectionProgress",
    "SelectionRequest",
    "SetToMake",
    "StoredSampleSources",
    "TaskGeneration",
    "TaskWork",
    "background_poll_seconds",
    "request_selection",
    "running_progress",
    "selection_key",
    "selection_triggers",
]
