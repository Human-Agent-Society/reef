"""The step that makes a trainer's samples from its new records, for tests that drive a trainer by hand.

A trainer's own cycle only reads the sample store, so a test calls ``make_samples`` before the cycle.
"""

from __future__ import annotations

import time

from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer import Trainer
from reef.core.work.samples import ProducedSamples
from reef.samples.service.worker import Selection
from reef.samples.staleness import ServedArtifacts


def produce_samples(
    trainer: Trainer,
    selection: Selection | None = None,
    served: ServedArtifacts | None = None,
) -> ProducedSamples:
    """Read the job ends of ``trainer``'s state, judge the stored samples against ``served``
    (``TrainingPipeline.mark_stale``; nothing is stale without it), then push every record that arrived since the last
    call into the pipeline and make samples of the formed record sets, which are judged as they are stored.
    Return whether the trainer received new input (samples, requests, or a new judgment), whether background
    work of the pipeline still runs, and when a set that waits for time alone is due, so the record selection comes
    back. ``selection`` gets the counts so far after each page of records and after the stage runs, and names the
    task in the samples that the step stores."""
    with trainer._lock:
        if not trainer.trains:
            return ProducedSamples(changed=False, background=False)
        before_samples = trainer._pipeline.stored_sample_count
        trainer.data.read_job_end(JobLoopState.from_dict(trainer._state))
        # Another samples process can have stored the samples of later records since this trainer loaded;
        # the records that stored samples consumed never form a record set again.
        newly_consumed, trainer._consumed_record_sequence = trainer._pipeline.store.consumed_record_ids_after(
            after_sequence=trainer._consumed_record_sequence
        )
        trainer.consumed_record_ids.update(newly_consumed)
        before_records = trainer._data_offset + trainer._used_read

        def report() -> None:
            if selection is not None:
                selection.progress(
                    trainer._data_offset + trainer._used_read - before_records,
                    trainer._pipeline.stored_sample_count - before_samples,
                )

        # Each write of the step checks first that the selection's worker still holds it.
        trainer._pipeline.selection = selection
        try:
            # The selection judges the stored samples first, so that the samples that this step stores are
            # judged against the same artifacts when they are stored.
            judged = trainer._pipeline.mark_stale(ServedArtifacts() if served is None else served)
            trainer._pipeline.selection_task = None if selection is None else selection.task_id
            try:
                first_sequence = trainer.data.read_records(report)
                stored = trainer._pipeline.produce()
            finally:
                trainer._pipeline.selection_task = None
            report()
            trainer._pipeline.settle_ended_records(trainer.committed_record_ids)
            trainer.skipped_record_ids -= trainer.committed_record_ids
            if trainer.skipped_record_ids:
                trainer._pipeline.check_lease()
                trainer._pipeline.store.end_records(trainer.skipped_record_ids)
        finally:
            trainer._pipeline.selection = None
        due = trainer._pipeline.next_due()
        return ProducedSamples(
            changed=stored or judged,
            background=trainer._pipeline.background_jobs_running(),
            records_read=trainer._data_offset + trainer._used_read - before_records,
            samples_created=trainer._pipeline.stored_sample_count - before_samples,
            due_in_seconds=None if due is None else max(0.0, due - time.monotonic()),
            record_sequences=None if first_sequence is None else (first_sequence, trainer._data_sequence),
        )


def make_samples(trainer: Trainer, served: ServedArtifacts | None = None) -> bool:
    """Make the samples of every new record of ``trainer``, and judge them against ``served``; none is stale without
    it. Return whether background work still runs."""
    return produce_samples(trainer, served=served).background
