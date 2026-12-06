Operate a deployment
====================

This runbook has one section for each task on a running deployment, with the command and the result to check.
No task restarts Reef.

- **You will:** check a deployment, change what a scenario trains and serves, and recover after a restart.
- **You need:** a running deployment (`Use Reef <use-reef.rst>`__), and a terminal with ``REEF_URL`` and
  ``REEF_TOKEN`` (the service token) set. The examples use the scenario ``demo`` of Use Reef.

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   export REEF_TOKEN=reef-local

Check health and status
-----------------------

See whether Reef answers, and what its jobs do:

.. code:: bash

   curl -f "$REEF_URL/healthz"
   curl -sS -H "Authorization: Bearer $REEF_TOKEN" "$REEF_URL/reef/status"

``/healthz`` answers ``{"ok": true}`` when HTTP is up; it does not check the engines. ``/reef/status`` shows the
jobs and the errors. Each process logs to ``<reef.run-dir>/<process>.log``, such as ``reef.log`` and
``inference.log``.

Read the artifacts
------------------

List the versions (artifacts) of a scenario, newest first:

.. code:: bash

   curl -sS -H "Authorization: Bearer $REEF_TOKEN" "$REEF_URL/reef/scenarios/demo/artifacts"

``active`` marks the version that serves. The first one is the base model or the harness seed
(``operation: creation``). See the `artifact API <../reference/http-api-artifacts.rst>`__ for every field.

Mount or replace a recipe
-------------------------

Give a scenario its recipe, or a new one. The command creates the scenario if it does not exist:

.. code:: bash

   reef scenario mount demo recipe.yaml --url "$REEF_URL"

Result: the command prints the scenario and its recipe. ``GET /reef/scenarios/demo/settings`` shows it in
``recipe``.

- The command expands ``${VAR}`` from the environment. It needs the service token (``--token``, default
  ``$REEF_TOKEN``).
- Reef answers 400 with the failed check. For example, a weight recipe needs ``training.backend`` in the deployment
  file, and a harness recipe needs a ``harness`` section.
- The new recipe applies from the next decision of control. A running job finishes. The next job continues from
  the current weights or harness tree.

Over HTTP, send the recipe in ``recipe`` of
`POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"recipe": {"implementation": "recipes.minimal.recipe:MinimalRecipe", "jobs": {"job-samples": 4}}}' \
     "$REEF_URL/reef/scenarios/demo/update"

``{"recipe": null}`` unmounts the recipe: the scenario keeps its records and trains nothing.
`The recipe file <../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__ gives every key and check.

Hold new versions back
----------------------

Keep new versions from serving at once. This ``activation`` section of ``recipe.yaml`` keeps each one inactive
until you choose it:

.. code:: yaml

   activation:
     module: never

Mount the file again. Or set the rule of one scenario with ``POST .../update``:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"activation": {"module": "never"}}' \
     "$REEF_URL/reef/scenarios/demo/update"

Result: after the next job, the new artifact has ``active: false`` in the artifact list.

- ``always`` (default): each new version serves at once. Its config ``review_kinds`` lists kinds of harness file,
  such as ``[skill]``: a new harness version that changes one of them waits until you serve it.
- ``never``: you `set what the scenario serves <#set-what-a-scenario-serves>`__.
- ``evaluated``: a version serves when its evaluation mean score reaches ``min_mean_score``. It needs the scenario's
  automatic evaluation: ``artifact_evaluation`` in
  `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__, with the fields of
  an evaluation request.

See `The activation section <../reference/configuration-recipe.rst#the-activation-section>`__ for each rule's
config.

Set what a scenario serves
--------------------------

Choose which version answers, or split the traffic:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"served": {"<id>": 100}}' \
     "$REEF_URL/reef/scenarios/demo/update"

Result: Reef answers before the engines start. Poll
``GET /reef/scenarios/demo/inference/status?model=<id>`` until ``state`` is ``ready``. See
`traffic splits <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__ for the body rules.

Runtime limits:

- Tinker serves any number of artifacts per scenario; an adapter engine serves one.
- Full weights need one remote component per checkpoint (``inference.remote.url`` and
  ``inference.remote.slot-urls``).
- A removed artifact's route stops ``inference.timeout-s`` plus 5 seconds (305 by default) after the new routes
  publish, or later if serving work or a release fails.
- No API reports free slots. If a replacement fails, wait and send it again.

To roll back serving, use `restore <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-restore>`__.

Train from an artifact
----------------------

Start the next jobs from another version. Serving does not change:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"artifact_id": "<id>"}' \
     "$REEF_URL/reef/scenarios/demo/train-from"

Result: the next training artifact's ``parent_artifact_id`` is ``<id>``. The job from the old start is cancelled.
For one job only, use `manual train_from <../reference/http-api-training.rst#post-reef-train>`__. The
`API <../reference/http-api-training.rst#post-reef-scenarios-scenario-train-from>`__ gives each backend's rules.

Slime cannot train from another deployment's artifact. To continue from its checkpoint, create a new deployment and
scenario. In its deployment file, set new ``save`` and ``save-hf`` directories, ``training.options.load`` to the old
directory, and ``ckpt-step`` to the rollout.

Set the checkpoint cadence
--------------------------

Choose how often a job saves: set ``save_interval`` in ``recipe.config.job-parameters`` of the recipe file, and
mount it again. Recipe file keys use hyphens; the keys inside ``job-parameters`` and inside ``activation.config``
use underscores:

.. code:: yaml

   recipe:
     config:
       job-parameters:
         save_interval: 2

Every job also saves at its end. The units are in
`job parameters <../reference/http-api-training.rst#post-reef-train>`__; Tinker counts optimizer steps. On Slime with
``save`` set, Megatron also needs ``save-interval`` in ``training.options`` of the deployment file.

Result: ``GET /reef/scenarios/demo/jobs`` lists each job's ``checkpoints`` by ``step``.

Slime retention keeps the checkpoint that the next job starts from. A job fails when its checkpoint does not fit:

- ``training.options.reef-checkpoint-max-storage`` and ``reef-checkpoint-min-free-space`` set absolute limits.
- Retention plans for about 8 times the HF export per saved rollout, 1.2 times with LoRA.
- With ``--no-save-optim``, 2 times: each job rebuilds the fp32 master weights from bf16 and restarts Adam.

Restart and recovery
--------------------

Keep the `stores and checkpoints <production.rst#back-up-a-deployment>`__ on persistent storage. After a restart,
training resumes from the last save, and unsaved work runs again. When a scenario's ``artifact_head_sync.state`` is
``conflict``, later commits wait and the earlier commit stays. Read ``/reef/status`` to check recovery. See also
`control failover <production.rst#restart-a-service>`__ and the
`commit order <../concepts/state-model.rst#commit-ordering>`__.

Troubleshoot
------------

Read the response body, ``/reef/status`` and the logs under ``reef.run-dir`` (default ``.reef/run/``). Then find
the symptom.

Reef does not start
~~~~~~~~~~~~~~~~~~~

- ``reef serve -c serve.yaml --print-config`` shows each setting of the deployment file and its source.
- Flags override the file. The file reads environment variables only through ``${VAR}``. Paths are relative to the
  working directory.
- When readiness fails, check the model downloads, the GPUs and ``inference.log``.

A request fails
~~~~~~~~~~~~~~~

- **401:** check the Bearer token.
- **404:** check the scenario and what it serves.
- **503 during startup:** poll ``/reef/scenarios/{scenario}/inference/status`` until ``state`` is ``ready``.
- **Other:** see the `inference errors <../reference/http-api-inference.rst#post-v1-chat-completions>`__. Most
  provider 4xx errors pass through.

A report does not train
~~~~~~~~~~~~~~~~~~~~~~~

- **No recipe:** the scenario trains nothing. `Mount a recipe <#mount-or-replace-a-recipe>`__.
- **The scenario does not load after a change of the deployment file:** its recipe no longer fits.
  `Mount a recipe <#mount-or-replace-a-recipe>`__ that fits; the mount loads the scenario again.
- **No job:** check ``job_data_ready`` and ``pipeline`` in the status: a job starts when ``ready_samples``
  reaches ``job_samples``. Consumed or stale samples do not train again.
- **400:** the body names the failed check. **409:** send the same content again, or use another
  ``agent_record_id``.
- **Failed job:** read its traceback, and check the recipe's loss flags.
- **Disk full:** see `the checkpoint limits <#set-the-checkpoint-cadence>`__. Move files that Reef does not own out
  of the checkpoint directory.
- **Work repeats after a restart:** only saved checkpoints keep progress.
- **Slime job fails after train-from:** the artifact is from another deployment, or retention deleted its
  checkpoint. Start a `new deployment <#train-from-an-artifact>`__ from the checkpoint.

A harness does not change
~~~~~~~~~~~~~~~~~~~~~~~~~

- A tie or an unchanged tree publishes nothing: read the step page. Check the model's tool-call support and the
  evaluation timeouts.
- **No receipts:** a receipt is the record ID of a model call, which a report names
  (`A coding agent <connect-an-agent.rst#a-coding-agent>`__ finds the last one). When the agent's calls give none,
  upgrade ``reef-client``.
- **No endpoint binding:** the agent does not send its model calls to Reef. Install with
  ``reef-client harness connect``.
- **Sync refuses:** fix the changed files and sync again, or drop them with ``sync --discard``.

Related
-------

`Use Reef <use-reef.rst>`__, `Run Reef in production <production.rst>`__, `HTTP API <../reference/http-api.rst>`__.
