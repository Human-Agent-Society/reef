"""The built-in ``openclawrl`` algorithm on the Slime backend: OpenClaw-RL (arXiv:2603.10165), one module for each
process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``OpenclawrlSettings`` and
  ``OpenclawrlAlgorithm``, no torch. Every job trains, with the judge's score as the advantage of each sample.
- ``worker`` — the GPU workers: the four worker functions that the class names, and the loss of each step as steps.
- ``teacher`` — the frozen teacher's forward passes over the teacher candidates of each sample.
- ``selection`` — the teacher candidate that each token of a reply learns from.
- ``distillation`` — the distillation term of the loss: a surrogate on the student's top-K ids.
- ``vocab_parallel`` — the student's log-probabilities at chosen ids when tensor parallelism splits the vocabulary.
"""
