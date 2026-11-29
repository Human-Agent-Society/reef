Operate a deployment
====================

Use these tasks on a running deployment: check it, choose what serves and where training starts, set how often
training saves, and recover after a restart.

Before you start
----------------

Set ``REEF_URL`` and ``REEF_TOKEN``. The examples use the scenario ``code-repair``.

Check health and status
-----------------------

.. code:: bash

   curl -f "$REEF_URL/healthz"
   curl -sS -H "Authorization: Bearer $REEF_TOKEN" "$REEF_URL/reef/status"

``/healthz`` answers ``{"ok": true}`` when HTTP is up, without checking engines. ``/reef/status`` shows jobs and errors.
Each process that ``reef serve`` starts logs to ``<reef.run-dir>/<process>.log``: ``reef.log`` for the Reef server,
``inference.log`` for a local inference engine and ``generator.log`` for the generator.

Read the artifacts
------------------

.. code:: bash

   curl -sS -H "Authorization: Bearer $REEF_TOKEN" "$REEF_URL/reef/scenarios/code-repair/artifacts"

A new scenario starts from the base model or harness seed (``operation: creation``); see the
`artifact API <../reference/http-api-artifacts.rst>`__.

Set what a scenario serves
--------------------------

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"served": {"<id>": 100}}' \
     "$REEF_URL/reef/scenarios/code-repair/update"

`Traffic splits <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__ gives the body rules. Runtime limits:

- Tinker serves any number of artifacts per scenario; an adapter engine serves one.
- Full weights need one remote component per checkpoint (``inference.remote.url`` and ``inference.remote.slot-urls``).
- A removed artifact's route stops ``inference.timeout-s`` plus 5 seconds (305 by default) after the new routes
  publish, later if serving work or a release fails. No API reports free slots: if a replacement fails, wait and resend.

To check it, poll ``GET /reef/scenarios/code-repair/inference/status?model=<id>`` until ``state`` is ``ready``.

Activation rule
---------------

``activation.module`` decides whether a new artifact serves: ``always`` (default), ``never``, or ``evaluated``
(`activation section <../reference/configuration-recipe.rst#the-activation-section>`__). Under ``always``,
``review_kinds`` holds back the listed harness changes. To check it, read ``active`` in the artifact list after a job.

Train from an artifact
----------------------

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"artifact_id": "<id>"}' \
     "$REEF_URL/reef/scenarios/code-repair/train-from"

This moves the default training start and cancels the job from the old one; serving does not change. For one job,
use `manual train_from <../reference/http-api-training.rst#post-reef-train>`__; to roll back serving,
`restore <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-restore>`__; for backend rules, see the
`API <../reference/http-api-training.rst#post-reef-scenarios-scenario-train-from>`__. To check it, the next training artifact's
``parent_artifact_id`` is ``<id>``.

Slime cannot train from another deployment's artifact. To continue from its checkpoint, create a new deployment and
scenario with new ``save`` and ``save-hf`` directories, and set ``training.options.load`` to the old directory and
``ckpt-step`` to the rollout.

Set the checkpoint cadence
--------------------------

Set ``recipe.config.job_parameters.save_interval`` (units in `job parameters
<../reference/http-api-training.rst#post-reef-train>`__; Tinker counts optimizer steps). Every job also saves at its end.
Megatron also needs its own ``save-interval`` when ``save`` is set.

Slime retention keeps the next job's start, and a job fails when its checkpoint does not fit.
``training.options.reef-checkpoint-max-storage`` and ``reef-checkpoint-min-free-space`` set absolute limits. Retention
plans for about 8 times the HF export per saved rollout, 2 times with ``--no-save-optim`` (each job then rebuilds the
fp32 master weights from bf16 and starts Adam again), and 1.2 times with LoRA.
To check it, ``GET /reef/scenarios/code-repair/jobs`` lists each job's ``checkpoints`` by ``step``.

Restart and recovery
--------------------

Keep the `stores and checkpoints <storage.rst#back-up-a-deployment>`__ persistent. After a restart, training resumes
from the last save; unsaved work runs again. When a scenario's ``artifact_head_sync.state`` is ``conflict``, later
commits wait and the earlier commit stays. To check recovery, read ``/reef/status``. See
`control failover <split-services.rst#restart-a-service>`__ and the `commit order <../concepts/state-model.rst#commit-ordering>`__.

Related
-------

`The core loop <../concepts/core-loop.rst>`__, `Troubleshooting <troubleshooting.rst>`__, `HTTP API <../reference/http-api.rst>`__.
