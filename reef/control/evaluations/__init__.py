"""Artifact evaluation admission, scheduling, retries, activations, settlement, and automatic triggers.

``ArtifactEvaluations`` starts and tracks evaluations for a deployment's
scenarios. ``EvaluationAdmission`` validates requests and prepares work items.
``AcceptedEvaluations`` stores an accepted evaluation and queues its first work.
``EvaluationResults`` advances and ends evaluations from the work queue.
``EvaluationActivations`` retries and recovers artifact activations.
``AutomaticEvaluations`` triggers evaluations for new training artifacts.
Pure planning helpers live in ``retries``, ``scheduling``, and ``settlement``.
"""
