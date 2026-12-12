"""The ``opsd`` algorithm on Slime: on-policy self-distillation from a hint, with an anchor on the solved attempts,
one module for each process that runs a part.

The method follows On-Policy Self-Distillation (arXiv:2601.18734): the model is its own teacher, and the teacher
reads privileged text that the student does not read. Here the text is a hint for the task, which a stronger model
wrote before training, and the outcome of each attempt decides its target. A failed attempt distils the
self-teacher that read the hint. A solved attempt distils the weights of the start on the student's own sequence,
so the model keeps what it could do already.

- ``algorithm`` — the training service and each worker's start: ``OpsdSettings`` and ``OpsdAlgorithm``, no torch.
  Every job trains.
- ``worker`` — the GPU workers: the two teachers' passes before each step, and the loss of each step.

A job selects it with the ``objective`` parameter ``opsd``. ``reef.samples.distill.HintSamples`` makes its samples.
"""

from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm, OpsdSettings

__all__ = ["OpsdAlgorithm", "OpsdSettings"]
