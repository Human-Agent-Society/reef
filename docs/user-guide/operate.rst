Operate a deployment
====================

Use these tasks on a running deployment: check it, mount a recipe on a scenario, choose what serves and where
training starts, set how often training saves, and recover after a restart. The deployment file, ``serve.yaml``, is
fixed while Reef runs. Each scenario's recipe file, ``recipe.yaml``, can change.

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

Mount or replace the recipe of a scenario
-----------------------------------------

.. code:: bash

   reef scenario mount code-repair recipe.yaml

The command reads the recipe file, expands its ``${VAR}`` references from the environment, and mounts the recipe on
the scenario. It creates the scenario when it does not exist. Only the service token mounts a recipe (``--token``,
by default ``$REEF_TOKEN``). Over HTTP, send the recipe as a JSON object in ``recipe`` of
`POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"recipe": {"implementation": "recipes.minimal.recipe:MinimalRecipe", "jobs": {"job-samples": 4}}}' \
     "$REEF_URL/reef/scenarios/code-repair/update"

- Reef checks the recipe before it stores it, and answers 400 with the failed check. For example, a weight recipe
  needs ``training.backend`` in the deployment file, and a harness recipe needs a ``harness`` section.
- The new recipe applies from the next decision of control. A job that runs finishes, and the training start stays.
- ``{"recipe": null}`` unmounts the recipe. The scenario then keeps its records and trains nothing.

To check it, ``GET /reef/scenarios/code-repair/settings`` shows the mounted recipe in ``recipe``.
`The recipe file <../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__ has the keys of a recipe file
and every check.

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

The ``activation`` section of the recipe file decides whether a new artifact serves. ``activation.module`` is
``always`` (default), ``never``, or ``evaluated``
(`activation section <../reference/configuration-recipe.rst#the-activation-section>`__). To change it, edit the
recipe file and mount it again. Under ``always``, ``review_kinds`` holds back the listed harness changes. To check
it, read ``active`` in the artifact list after a job.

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
scenario. In the new deployment file, set new ``save`` and ``save-hf`` directories, and set ``training.options.load``
to the old directory and ``ckpt-step`` to the rollout.

Set the checkpoint cadence
--------------------------

Set ``recipe.config.job_parameters.save_interval`` in the recipe file, and mount the file again (units in
`job parameters <../reference/http-api-training.rst#post-reef-train>`__; Tinker counts optimizer steps). Every job
also saves at its end. On Slime, Megatron also needs its own ``save-interval`` in ``training.options`` of the
deployment file when ``save`` is set.

Slime retention keeps the next job's start, and a job fails when its checkpoint does not fit.
``training.options.reef-checkpoint-max-storage`` and ``reef-checkpoint-min-free-space`` set absolute limits. Retention
plans for about 8 times the HF export per saved rollout, 2 times with ``--no-save-optim`` (each job then rebuilds the
fp32 master weights from bf16 and starts Adam again), and 1.2 times with LoRA.
To check it, ``GET /reef/scenarios/code-repair/jobs`` lists each job's ``checkpoints`` by ``step``.

Restart and recovery
--------------------

Keep the `stores and checkpoints <production.rst#back-up-a-deployment>`__ persistent. After a restart, training resumes
from the last save; unsaved work runs again. When a scenario's ``artifact_head_sync.state`` is ``conflict``, later
commits wait and the earlier commit stays. To check recovery, read ``/reef/status``. See
`control failover <production.rst#restart-a-service>`__ and the `commit order <../concepts/state-model.rst#commit-ordering>`__.

Troubleshoot
------------

Read the response body, ``/reef/status`` and the logs under ``reef.run-dir`` (default ``.reef/run/``).
Find the symptom, then apply its fix.

Reef does not start
~~~~~~~~~~~~~~~~~~~

``reef serve -c serve.yaml --print-config`` shows each setting of the deployment file and its source. Flags
override the file, and the file reads environment variables only through ``${VAR}``. Paths are relative to the working directory. When readiness
fails, check model downloads, GPUs and ``inference.log``.

A request fails
~~~~~~~~~~~~~~~

- **401:** check the Bearer token. **404:** check the scenario and what it serves.
- **503 during startup:** poll ``/reef/scenarios/{scenario}/inference/status`` until ``state`` is ``ready``.
- **Other:** see the `inference errors <../reference/http-api-inference.rst#post-v1-chat-completions>`__; most provider 4xx pass through.

A report does not train
~~~~~~~~~~~~~~~~~~~~~~~

- **No recipe:** a scenario that mounts no recipe keeps its records and trains nothing.
  `Mount a recipe <#mount-or-replace-the-recipe-of-a-scenario>`__.
- **The scenario does not load after a change of the deployment file:** its recipe no longer fits the deployment.
  `Mount a recipe <#mount-or-replace-the-recipe-of-a-scenario>`__ that fits; the mount loads the scenario again.
- **No job:** check ``job_data_ready`` and ``pipeline`` in the status, and whether the group is complete. Consumed or
  stale samples do not train again.
- **400:** the body names the failed check. **409:** send the same content again, or use another ``agent_record_id``.
- **Failed job:** read its traceback and check the recipe's loss flags.
- **Disk full:** see `checkpoint retention <operate.rst#set-the-checkpoint-cadence>`__; move files Reef does not own
  out of the checkpoint directory.
- **Work repeats after a restart:** only saved checkpoints keep progress.
- **Slime job fails after train-from:** the artifact is from another deployment, or retention deleted its checkpoint;
  start a `new deployment <operate.rst#train-from-an-artifact>`__ from the checkpoint.

A harness does not change
~~~~~~~~~~~~~~~~~~~~~~~~~

- A tie or an unchanged tree publishes nothing: read the step page. Check the model's tool-call support and the
  evaluation timeouts.
- **No receipts:** upgrade ``reef-client``. **No endpoint binding:** install with ``reef-client harness connect``.
- **Sync refuses:** fix the changed files and sync again, or drop them with ``sync --discard``.

Related
-------

`Use Reef <use-reef.rst>`__, `Run Reef in production <production.rst>`__, `HTTP API <../reference/http-api.rst>`__.
