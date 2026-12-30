"""Samples made from recorded calls: the readers and builders that recipe rounds and task rollouts share.

A sample is a ``TrajectorySample``, which trains directly (``reef.protocol.samples``).

* ``recorded.py``: readers of recorded inferences, and the builders of policy samples. Its ``SampleAssembly`` makes a
  report and its inference records, or the calls of a task rollout, into one policy sample, or one multi-turn sample.
* ``report_context.py``: one report and the calls that it scores (``ReportContext``), and the readers of its score
  and its task.
* ``student_call.py``: the last call of a trajectory as chat messages, for a request that a teacher reads.

Purpose: the actions of a recipe round (``reef.control.operations``) register sets of these samples, and the training
backends use the same builders for the calls of a rollout (``reef.train.task_rollouts``).

The modules in this directory depend only on ``reef.core`` and ``reef.protocol``.
"""
