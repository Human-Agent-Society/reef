"""The samples service: it turns a scenario's new records into samples through the ``samples`` work queue.

``worker`` holds the queue protocol (``request_selection``), the ``SampleProducers`` contract and the
``SamplesWorker``. Like the generator service (``reef.samples.generator``), it is a service around the
record-to-sample contracts, not one of them.
"""

from reef.samples.service.worker import (
    BACKGROUND_POLL_METADATA_KEY,
    BACKGROUND_POLL_SECONDS,
    MAX_BACKGROUND_POLL_SECONDS,
    PROGRESS_METADATA_KEY,
    RECORD_SELECTION_KIND,
    RECORD_SELECTION_KIND_CONTRACT,
    SAMPLES_CONTRACT,
    SAMPLES_QUEUE,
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
    "MAX_BACKGROUND_POLL_SECONDS",
    "PROGRESS_METADATA_KEY",
    "RECORD_SELECTION_KIND",
    "RECORD_SELECTION_KIND_CONTRACT",
    "SAMPLES_CONTRACT",
    "SAMPLES_QUEUE",
    "TRIGGERS",
    "TRIGGER_METADATA_PREFIX",
    "ItemSelection",
    "ProducedSamples",
    "RecordSelection",
    "SampleProducers",
    "SamplesWorker",
    "Selection",
    "SelectionProgress",
    "SelectionRequest",
    "background_poll_seconds",
    "request_selection",
    "running_progress",
    "selection_key",
    "selection_triggers",
]
