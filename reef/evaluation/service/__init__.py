"""The evaluation service: it runs the rollouts of an artifact evaluation through the ``evaluations`` work queue.

``worker`` holds the queue protocol (``EVALUATIONS_CONTRACT``), the ``EvaluationRolloutWorker`` that runs one
rollout and writes its score, and the ``TaskTemplateWorker`` that builds a task's sandbox templates. ``messages``
holds the payload and the results of the queue's items, and the IDs of the items. ``harnesses`` holds the harness of
a rollout: a Harbor agent configuration or a harness tree. ``endpoints`` opens the candidate's model for each
rollout, and ``calls`` keeps the model calls of a rollout and of its task's verifier. ``artifact_endpoint`` answers
the rollouts' model calls from the evaluated artifact. ``task_templates`` holds the ``TaskTemplateBuilder`` contract
(``evaluation.task_template_builder``), and ``trials`` the ``TrialObserver`` contract that reads each trial before
the worker removes it (``evaluation.trial_observer``).
"""
