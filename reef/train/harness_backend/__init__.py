"""Harness evolution: the backend that evolves one harness tree, and the contract its methods implement.

A built-in method imports its contract directly::

    from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob

One job goes from the head tree to a kept tree in ``backend``:
``HarnessBackend`` is the job as the harness training
component (``component``) runs it (prepare, evaluate, settle). It holds the deployment's ``HarnessAlgorithm`` and calls ``HarnessAlgorithm.run`` once
per job in ``propose``; the tree the method leaves in the job's workspace is
the candidate. The harness training component builds the backend from the
settings of the job and of the deployment (``settings``) and the deployment's models
(``reef.harness.runs.harness_models``);
methods never subclass it.

The evaluation and the activation are Reef's, shared with weight training:
``reef.evaluation`` decides whether a candidate is kept, and the scenario's
activation rule decides whether a kept tree serves.

What a method sees: ``contract`` defines what a method implements
(``HarnessAlgorithm``) and what a job gives it (``HarnessJob``: the ``Workspace`` and
the ``Services``); ``workspace`` is the job's directory (``Workspace``,
``Trace``), where the method also writes what it says about its job
(``write_output``). ``agent`` runs the deployment's coding agent for a method
(``harness.agent``) and holds ``AgentMethod``, a method that is a folder of
prompts. ``multimodal`` reads the deployment's gateway for images, embeddings,
speech and decisions (``harness.multimodal``). ``methods`` holds the built-in methods, which a job names by
their names (``BUILTIN_METHODS``): ``reefine``.

The rest supports a job: ``services`` implements the services of a job, ``calls``
the record of its model calls, ``state`` the committed algorithm state, and ``records`` the
job records. ``job_values`` holds the values of a job: the prepared job
(``PreparedHarnessJob``) and the committed artifacts that a job reads its head
from (``CommittedArtifacts``, ``ComponentArtifacts``). ``facts`` is what the backend states from its settings without a
component (``reef.train.component.TrainingBackendFacts``).
The tree itself is ``reef.harness.tree``; the evaluation, the history and the
publication policies are ``reef.evaluation.harness``.
"""
