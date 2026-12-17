"""The training service runs the jobs and checks declared in reef.protocol.training.queues.

``worker`` holds the component that Control submits jobs to and the workers that execute jobs and checks.
``messages`` re-exports the message types from ``reef.protocol.training.jobs`` for existing callers.
"""
