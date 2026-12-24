"""The ``samples`` queue of a training pipeline, and the reads of a trainer's records.

``reef.core.work.samples`` defines the messages and queue. ``making`` queues ``make_samples`` items: the record sets
that a pipeline formed (``QueuedSampleSets``). ``worker`` holds ``Selection``, the attempt of a record selection.
``records`` reads a trainer's records again by ID (``TrainerRecords``).
"""
