"""Distillation on the Slime backend: one implementation that every distillation algorithm shares.

- ``algorithm`` — the driver side, torch-free: the two axes, teacher source
  and divergence, with the representation (whole distribution or top-K),
  the EMA rate, the importance-sampling cap and the skipped tokens
  (:class:`DistillAlgorithmSettings`); the seven-column wire row (the policy row plus
  ``teacher_tokens`` and ``sample_weight``); and :class:`DistillAlgorithm`,
  the base that each distillation algorithm (``sdft``, ``opd``, ``sdpo``)
  subclasses with its prefix and its defaults.
- ``objective`` computes the exact or top-K divergences and their gradients
  across vocabulary shards. It provides the shared loss and pre-train hook.
- ``reduction`` applies response masks, importance weights and sample weights
  to the per-token divergences and computes the metrics for each worker.
- ``teacher`` — the teacher's weights (the student's current ones, a
  slow-moving copy of them, or a separate checkpoint, switched in and out
  through the actor's backups), the teacher of a worker process, and the
  forward-only pass over every sample's teacher sequence.
"""
