"""The evaluation service: it runs the rollouts of an artifact evaluation through the ``evaluations`` work queue.

``worker`` holds the queue protocol (``EVALUATIONS_CONTRACT``), the ``EvaluationRolloutWorker`` that runs one
rollout and writes its score, and the ``TaskTemplateWorker`` that builds a task's sandbox templates.
``artifact_endpoint`` answers the rollouts' model calls from the evaluated artifact. ``task_templates`` holds the
``TaskTemplateBuilder`` contract (``evaluation.task_template_builder``), and ``trials`` the ``TrialObserver``
contract that reads each trial before the worker removes it (``evaluation.trial_observer``).
"""
