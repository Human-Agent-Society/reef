"""The samples service: it turns a scenario's new records into samples through the ``samples`` work queue.

``reef.protocol.samples.queues`` defines the messages and queue. ``worker`` holds
``request_selection``, the ``SampleProducers`` contract and the
``SamplesWorker``. ``making`` handles ``make_samples`` items: the samples of record sets that control formed, which
control queues (``QueuedSampleSets``) and the samples service makes (``SampleMaker``). ``generating`` handles the
``generate_tasks`` items: the jobs of a generated-task stage's rounds, which control queues (``QueuedGenerations``)
and the samples service runs (``TaskGeneration``). ``records`` reads a trainer's records again by ID
(``TrainerRecords``). The service runs the samples classes (``reef.samples``).
"""

from reef.protocol.samples.queues import (
    BACKGROUND_POLL_METADATA_KEY,
    GENERATE_TASKS_KIND,
    GENERATE_TASKS_KIND_CONTRACT,
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    PROGRESS_METADATA_KEY,
    RECORD_SELECTION_KIND,
    RECORD_SELECTION_KIND_CONTRACT,
    SAMPLES_CONTRACT,
    SAMPLES_QUEUE,
    TRIGGER_METADATA_PREFIX,
    TRIGGERS,
    GeneratedTasks,
    MadeSamples,
    MadeSet,
    ProducedSamples,
    RecordSelection,
    SampleWork,
    SelectionProgress,
    SetToMake,
    TaskWork,
    running_progress,
    selection_key,
    selection_triggers,
)
from reef.samples.service.generating import QueuedGenerations, TaskGeneration
from reef.samples.service.making import (
    QueuedSampleSets,
    SampleMaker,
    SampleSources,
    ScenarioStores,
    StoredSampleSources,
)
from reef.samples.service.worker import (
    BACKGROUND_POLL_SECONDS,
    MAX_BACKGROUND_POLL_SECONDS,
    ItemSelection,
    SampleProducers,
    SamplesWorker,
    Selection,
    SelectionRequest,
    background_poll_seconds,
    request_selection,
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
    "QueuedSampleSets",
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
