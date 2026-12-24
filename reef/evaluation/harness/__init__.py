"""Harness candidate evaluation: run evaluation tasks as runs, keep every score, and decide by the scores.

``scoring``
    ``TaskScorer``, the scorer a deployment names in
    ``evolution.evaluation.scorer``, and what Reef keeps of one scored
    run.
``runner``
    The worker pool that runs and scores runs.
``history``
    Every tree, run and decision of a scenario; the score cache.
``evaluator``
    ``HarnessTaskEvaluator``: scores any tree on any tasks through the
    cache, and scores a ``HarnessCandidate`` against the head tree.
``policy``
    The publication policies ``compare``, ``floor`` and ``none``, and the
    rules that they decide by: ``compare_scores`` and ``check_floor``.
``tasks``
    The tasks each job evaluates, and the collection of traffic prompts.
``settings``
    The ``evolution.evaluation`` section.
"""
