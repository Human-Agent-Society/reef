"""The samples service: it turns a scenario's new records into samples through the ``samples`` work queue.

``reef.core.work.samples`` defines the messages and queue. ``worker`` holds
``request_selection``, the ``SampleProducers`` contract and the
``SamplesWorker``. ``making`` handles ``make_samples`` items: the samples of record sets that control formed, which
control queues (``QueuedSampleSets``) and the samples service makes (``SampleMaker``). ``generating`` handles the
``generate_tasks`` items: the jobs of a generated-task stage's rounds, which control queues (``QueuedGenerations``)
and the samples service runs (``TaskGeneration``). ``records`` reads a trainer's records again by ID
(``TrainerRecords``). The service runs the samples classes (``reef.samples``).
"""
