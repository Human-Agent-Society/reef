"""The training service: it runs training jobs through the ``jobs`` and ``training_checks`` work queues.

``worker`` holds the queue protocol (``JOBS_CONTRACT``, ``CHECKS_CONTRACT``), the ``JobQueueComponent`` that
control's trainers submit jobs to, and the workers of the training service that run the jobs and answer the checks.
``messages`` holds the payloads, results and progress entries of the two queues.
"""
