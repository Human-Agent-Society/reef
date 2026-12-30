"""Artifact-agnostic contracts for evaluating and selecting candidate updates.

An evaluation runs rollouts and gives their scores (``RolloutScores``). ``Evaluation`` is the base class of the
rules that read the scores of a new version (``VersionScores``) and decide whether Reef accepts it: the publication
policy of a harness job and the activation rule of a scenario. Training on tasks assembles the same rollouts into
samples.

Scores and acceptance rules come from ``reef.protocol.evaluation``. This package owns execution and API types.

- ``scores`` defines rollout failure causes, the action for each cause, and how a rollout ended.
- ``collection`` holds the collection that an evaluation runs on.
- ``policy`` uses the shared harness and model values to define rollout requests and runners.
- ``requests`` holds a client's request to evaluate one artifact, and the settings of such an evaluation.
- ``selection`` defines backend candidate evaluation and publication decisions.
- ``calls`` holds the model calls of an evaluation rollout.
"""
