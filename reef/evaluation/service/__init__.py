"""The evaluation service: it runs the rollouts of an artifact evaluation through the ``evaluations`` work queue.

``reef.core.work.evaluation`` defines the queue, messages and item IDs.
In ``worker``, ``EvaluationRolloutWorker`` runs a rollout.
The rollout_results module scores trials and saves verifier output and diagnostics. ``TaskTemplateWorker`` builds
a task's sandbox templates. ``harnesses`` turns a tree specification into a runnable agent. ``endpoints`` opens the candidate's model for each
rollout, and ``calls`` keeps the model calls of a rollout and of its task's verifier. ``artifact_endpoint`` answers
the rollouts' model calls from the evaluated artifact. ``task_templates`` holds the ``TaskTemplateBuilder`` contract
(``evaluation.task_template_builder``), and ``trials`` the ``TrialObserver`` contract that reads each trial before
the worker removes it (``evaluation.trial_observer``). ``rollout_preparer`` holds the ``RolloutPreparer`` contract,
which prepares each attempt of a rollout and wraps the lab of its trial.
"""
