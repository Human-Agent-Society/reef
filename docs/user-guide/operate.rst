Operate a deployment
====================

This runbook has one section for each task on a running deployment, with the command and the result to check.
Start with `Check health and status`_.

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
`The recipe file <recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__ gives every key and check.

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

- ``always``: each new version serves at once. Its config ``review_kinds`` lists kinds of harness file, such as
  ``[skill]``: a new harness version that changes one of them waits until you serve it. Without an ``activation``
  section, the recipe decides the rule, and ``always`` is its default
  (`The activation section <recipes/recipe-file.rst#the-activation-section>`__).
- ``never``: you `set what the scenario serves <#set-what-a-scenario-serves>`__.
- ``evaluated``: a version serves when its evaluation mean score reaches ``min_mean_score``. It needs the
  evaluation of the next section. A mean score can come from few rollouts when most of them failed. To require a
  share of scored rollouts, also set ``min_scored_share``, from 0 to 1; the default 0 sets no limit.

See `The activation section <recipes/recipe-file.rst#the-activation-section>`__ for each rule's
config.

Serve only evaluated versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``evaluated``, Reef evaluates each new version before it serves. The evaluation runs the Harbor tasks of the
scenario's ``eval`` split.

Reef evaluates model versions only, and only on a runtime that answers from any version, such as Tinker
(`HTTP API: evaluation <../reference/http-api-evaluation.rst>`__). On other runtimes, such as Slime with SGLang,
Reef refuses ``artifact_evaluation``: use ``never`` there.

Two steps make it work:

#. **The tasks.** Pack Harbor task directories (each with its ``task.toml``) into one archive, and upload it with
   `POST /reef/namespaces/{owner}/data/tasks <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__.
   The ``metadata`` assigns each task to the ``eval`` split of ``demo``; the owner is the scenario's name. An
   ``eval`` assignment works with any recipe:

   .. code:: bash

      COPYFILE_DISABLE=1 tar czf eval-tasks.tar.gz task-a task-b   # COPYFILE_DISABLE: no macOS ._ files
      curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/gzip" \
        --data-binary @eval-tasks.tar.gz \
        --url-query 'metadata={"kind": "task", "scenarios": {"demo": "eval"}}' \
        "$REEF_URL/reef/namespaces/demo/data/tasks"

   ``GET /reef/scenarios/demo/tasks`` then lists each task with ``"split": "eval"``.

#. **How to run them.** Set ``artifact_evaluation`` with
   `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. It takes the keys
   of an `evaluation request <../reference/http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__
   without ``artifact_id``. ``harness`` is the agent that runs each task with the new version, such as the Harbor
   agent ``terminus-2``:

   .. code:: bash

      curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"artifact_evaluation": {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2},
             "activation": {"module": "evaluated", "config": {"min_mean_score": 0.8}}}' \
        "$REEF_URL/reef/scenarios/demo/update"

Result: after the next job, ``GET /reef/scenarios/demo/evaluations`` lists the evaluation of the new version. The
version serves when its ``mean_score`` reaches ``min_mean_score``.

.. warning::

   Without ``artifact_evaluation``, no new version serves. ``POST .../update`` refuses ``evaluated`` without it, with
   400. A mounted recipe file with ``activation: {module: evaluated}`` is not refused: Reef only logs a warning, and
   each new version stays inactive.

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

- How many versions a scenario serves at once: any number on Tinker's sampler. On engines of your GPUs, one with
  adapters, and with full weights as many as the engine groups that the GPUs hold.
- Each version of full weights needs its own engine group, on GPUs of its own. The deployment's GPUs hold as many
  groups as `Share the GPUs among scenarios
  <../reference/configuration-inference.rst#share-the-gpus-among-scenarios>`__ describes, for all scenarios together.
- A removed artifact's route stops ``inference.timeout-s`` plus 5 seconds (305 by default) after the new routes
  publish, or later if serving work or a release fails.
- A replacement that finds no free group fails. Wait until the removed route stops, and send it again.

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
mount it again. Note the spelling of the keys:

.. list-table::
   :header-rows: 1

   * - Keys
     - Spelling
     - Example
   * - The keys of the recipe file
     - Hyphens
     - ``job-samples``, ``training-mode``, ``job-parameters``
   * - The keys inside ``recipe.config.job-parameters``
     - Underscores
     - ``save_interval``
   * - The keys inside ``activation.config``
     - Underscores
     - ``min_mean_score``

This part of ``recipe.yaml`` sets it to 2:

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

Reuse a base model in CPU memory
--------------------------------

When repeated jobs load the same Hugging Face base model, Reef can keep its weights in CPU memory
after the workers exit. Workers must run as the same user in a private deployment on Linux and share
the same ``/dev/shm`` mount. Each VM has its own cache. Leave this option off if the operating system
already keeps checkpoint reads fast enough.

Set ``REEF_CPU_MODEL_CACHE_BYTES`` in the deployment environment before starting the workers.
The default is zero (off). For example, to allow up to 18 GiB of model data, set
``REEF_CPU_MODEL_CACHE_BYTES=19327352832``. Budget separately for Ray, the workers and the operating
system's file cache. Before copying, Reef checks free space on the memory-backed filesystem (tmpfs)
and reserves 25% headroom against host memory and visible cgroup v2 memory limits.

Use a trusted Hugging Face snapshot where each safetensors file links to an immutable blob named
by its SHA-256 digest. Each job still resolves the source and may read file headers.

- **Slime training.** Each model-parallel rank saves its share of the base weights after Slime
  converts them to Megatron's layout. A later job with the same source and layout can restore those
  weights into its own model buffers. Separate Hugging Face directories must point to the same
  underlying blobs for a shard hit. Data-parallel replicas can share a shard on the same host.
  Allow space for each distinct local shard, including any layers replicated across ranks.
  Slime's private training backups still need their own memory.
- **SGLang serving.** The Reef plugin needs the original checkpoint format. If the entire checkpoint
  fits, the plugin can replace the training shards with a copy of the files after readers finish.
  Reef verifies each file against its SHA-256 digest as it copies it. Both loaders can then use those
  files. Slime still converts them to Megatron's layout.

Slime skips shard caching for critics, scalar output heads and models with a router expert bias.
Ordinary files, busy entries and loads that exceed the budget use the original loader.
Look for ``CPU model cache`` in worker logs to see which loads filled, reused or bypassed the cache.

One entry survives worker exit. Another eligible model replaces it when readers finish. Lowering
the limit or turning the option off affects future loads and leaves the previous files allocated
until replacement or teardown of the shared memory mount. The kernel can swap out pages. GPU
allocations, optimizer state and Megatron resume checkpoints stay private to each job.

Restart and recovery
--------------------

Keep the `stores and checkpoints <production.rst#back-up-a-deployment>`__ on persistent storage. After a restart,
training resumes from the last save, and unsaved work runs again. Read ``/reef/status`` to check recovery.

In ``/reef/status``, each scenario's ``artifact_head_sync`` says whether the artifact repository holds the latest
commit: ``synchronized``, ``pending`` (the next commit tries again), or ``conflict`` (the repository head moved, for
example because another process wrote to it).
With ``conflict``, later commits wait and the earlier commit stays; ``error`` gives the cause. See also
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
- **No job:** check ``training_mode`` in the status first. In ``manual`` no automatic job starts and
  ``ready_samples`` is 0, however many samples wait: only a training request starts a job. In ``auto``, check
  ``job_data_ready`` and ``pipeline``: a job starts when ``ready_samples`` reaches ``job_samples``. Consumed or stale
  samples do not train again.
- **400:** the body names the failed check. **409:** send the same content again, or use another
  ``agent_record_id``.
- **Failed job:** read its traceback, and check the loss flags in ``recipe.config.job-parameters`` of the recipe file.
- **Disk full:** see `the checkpoint limits <#set-the-checkpoint-cadence>`__. Move files that Reef does not own out
  of the checkpoint directory.
- **Work repeats after a restart:** only saved checkpoints keep progress.
- **Slime job fails after train-from:** the artifact is from another deployment, or retention deleted its
  checkpoint. Start a `new deployment <#train-from-an-artifact>`__ from the checkpoint.

A harness does not change
~~~~~~~~~~~~~~~~~~~~~~~~~

- A tie or an unchanged tree publishes nothing. Read the step's page: an HTML page with the step's request, patch,
  metrics and result (`GET /reef/harness/artifacts/{step}/page
  <../reference/http-api-harness.rst#get-reef-harness-artifacts-step-page>`__). Check the model's tool-call support
  and the evaluation timeouts.
- **No receipts:** a receipt is the record ID of a model call, which a report names
  (`A coding agent <connect-an-agent.rst#a-coding-agent>`__ finds the last one). When the agent's calls give none,
  upgrade ``reef-client``.
- **No endpoint binding:** the agent's harness does not send its model calls to Reef. Install with
  ``reef-client harness connect``.
- **Sync refuses:** fix the changed files and sync again, or drop them with ``sync --discard``.

Related
-------

`Use Reef <use-reef.rst>`__, `Run Reef in production <production.rst>`__, `HTTP API <../reference/http-api.rst>`__.
