Operate a deployment
====================

This runbook has one section for each task on a running deployment, with the command and the result to check.
Start with `Check health and status`_.

- **You will:** check a deployment, change what a scenario trains and serves, and recover after a restart.
- **You need:** a running deployment (`Use Reef <use-reef.rst>`__), and a terminal with ``REEF_URL`` and
  ``REEF_TOKEN`` (the service token) set. The examples use the scenario ``demo`` of Use Reef.

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   export REEF_TOKEN=$(cat ~/.reef-token)    # the token that Use Reef made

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

A scenario learns from a recipe directory (``recipe.yml``) that runs on it, or from a recipe file (``recipe.yaml``)
that it mounts. The files of the recipe show which form it has.

Run a recipe directory
~~~~~~~~~~~~~~~~~~~~~~

Start a run. The command creates the scenario with the model of ``--model`` when it does not exist:

.. code:: bash

   reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B --url "$REEF_URL"

Result: the command prints the run, with its ``run_id`` and ``"state": "running"``. The deployment must set
``reef.recipe-sources`` and ``reef.recipe-api-url``
(`Run recipe directories <production.rst#run-recipe-directories>`__).

Read the runs, or one run with its newest 20 rounds:

.. code:: bash

   reef recipe status demo --url "$REEF_URL"
   reef recipe status demo RUN_ID --url "$REEF_URL"

.. list-table::
   :header-rows: 1

   * - ``state``
     - Meaning
   * - ``running``
     - The rounds go on. They also go on after a restart of control
   * - ``finished``
     - A script of the recipe finished the run, or the deadline of its budget passed. ``reason`` says which
   * - ``stopped``
     - A person stopped the run
   * - ``failed``
     - A round failed three times. ``reason`` says why

A scenario runs one recipe at a time: a second start answers 409 ``run_conflict``. To replace the recipe or its
config, stop the run and start another one:

.. code:: bash

   reef recipe stop demo RUN_ID --url "$REEF_URL"

A training or an evaluation that the run started goes on. The new run starts with an empty state.
`HTTP API: recipe runs <../reference/http-api-recipe-runs.rst>`__ gives the routes, and
`reef recipe <../reference/cli.rst#reef-recipe>`__ every option.

Mount a recipe file
~~~~~~~~~~~~~~~~~~~

The command creates the scenario if it does not exist:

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
     -d '{"recipe": {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "jobs": {"job-samples": 4}}}' \
     "$REEF_URL/reef/scenarios/demo/update"

``{"recipe": null}`` unmounts the recipe: the scenario keeps its records and trains nothing.
`The recipe file <recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__ gives every key and check.

Hold new versions back
----------------------

Keep new versions from serving at once. How depends on what makes the version:

- **A recipe directory.** Its round decides what serves, and not the activation rule of the scenario. Give the directory
  `tests <recipes/recipe-directory.rst#tests>`__: a script that chooses the candidate that serves, or none. The rule has
  one effect: when it is ``always`` with ``review_kinds``, Reef refuses a proposal that changes one of these kinds.
  Under every rule, it also refuses a proposal that changes a part with ``review: true`` in the harness adapter.
- **A mounted recipe file, or** `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__. The
  activation rule decides. The rest of this section sets it.

This ``activation`` section of ``recipe.yaml`` keeps each new version inactive until you choose it:

.. code:: yaml

   activation:
     module: never

Mount the file again. Or set the rule of one scenario with ``POST .../update``:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" \
     -H "Content-Type: application/json" -d '{"activation": {"module": "never"}}' \
     "$REEF_URL/reef/scenarios/demo/update"

Result: after the next job, the new artifact has ``active: false`` in the artifact list.

.. list-table::
   :header-rows: 1

   * - Rule
     - When a new version serves
     - Config
   * - ``always``
     - At once. Without an ``activation`` section, the recipe decides the rule, and ``always`` is its default
     - ``review_kinds``: kinds of harness file, such as ``[skill]``. A harness version that changes one of them waits
       until you serve it
   * - ``never``
     - When you `set what the scenario serves <#set-what-a-scenario-serves>`__
     - None
   * - ``evaluated``
     - When the mean score of its evaluation reaches ``min_mean_score``. It needs the evaluation of the next section
     - ``min_mean_score``. ``min_scored_share``: the share of rollouts that must have a score, from 0 to 1. The default
       0 sets no limit, so a mean score can come from few rollouts when most of them failed

See `The activation section <recipes/recipe-file.rst#the-activation-section>`__ for the full config of each rule.

Serve only evaluated versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``evaluated``, Reef evaluates each new version before it serves. The evaluation runs the Harbor tasks of the
scenario's ``eval`` split.

What Reef can evaluate depends on what the scenario trains
(`HTTP API: evaluation <../reference/http-api-evaluation.rst>`__):

.. list-table::
   :header-rows: 1

   * - The new version is
     - Runtime
     - The agent, in ``artifact_evaluation``
   * - A model
     - Only one that answers from any version, such as Tinker's sampler. On others, such as Slime with SGLang, Reef
       refuses ``artifact_evaluation``: use ``never`` there
     - ``harness``: a Harbor agent, such as ``{"name": "terminus-2"}``
   * - A harness
     - Any one that serves the scenario's model
     - ``"model": "active"`` in place of ``harness``: the harness runs on the model that serves now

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
   without ``artifact_id``. This one is for a model:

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

Choose how often a job saves: set the job parameter ``save_interval``. Every job also saves at its end.

**A recipe directory.** ``minimal`` takes job parameters in ``job_parameters`` of its ``config``. Stop the run, and
start it again with the interval. ``--config`` merges into the ``config`` of ``recipe.yml``, not into that of the
stopped run. So repeat the other values that you gave to the stopped run, such as Slime's options:

.. code:: bash

   reef recipe run demo recipes/minimal/recipe --config '{"job_parameters": {"save_interval": 2}}' --url "$REEF_URL"

**A recipe file.** Set it in ``recipe.config.job-parameters``, and mount the file again:

.. code:: yaml

   recipe:
     config:
       job-parameters:
         save_interval: 2

Note the spelling of the keys in a recipe file:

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

``save_interval`` counts the optimizer steps of a job. Only a task job or a dataset job on Slime counts rollout
iterations (`Training settings <../reference/configuration-training.rst>`__). On Slime with ``save`` set, Megatron also
needs ``save-interval`` in ``training.options`` of the deployment file.

Result: ``GET /reef/scenarios/demo/jobs`` lists each job's ``checkpoints`` by ``step``.

Slime retention keeps the checkpoint that the next job starts from. A job fails when its checkpoint does not fit:

- ``training.options.reef-checkpoint-max-storage`` and ``reef-checkpoint-min-free-space`` set absolute limits.
- Retention plans for about 8 times the HF export per saved rollout, 1.2 times with LoRA.
- With ``--no-save-optim``, allow about twice the HF export size. These checkpoints omit optimizer state,
  so Adam restarts when new workers load one.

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

With any recipe:

- **No recipe:** the scenario trains nothing. `Run or mount a recipe <#mount-or-replace-a-recipe>`__.
- **400:** the body names the failed check. **409:** send the same content again, or use another
  ``agent_record_id``.
- **Disk full:** see `the checkpoint limits <#set-the-checkpoint-cadence>`__. Move files that Reef does not own out
  of the checkpoint directory.
- **Work repeats after a restart:** only saved checkpoints keep progress.
- **Slime job fails after train-from:** the artifact is from another deployment, or retention deleted its
  checkpoint. Start a `new deployment <#train-from-an-artifact>`__ from the checkpoint.
- **Slime cannot confirm that workers stopped.** The component blocks new jobs and archiving because workers
  may still hold GPUs or write checkpoints. Verify in Ray that they stopped and that the placement group of the
  job's driver, if it had one, is ``REMOVED``. Leave the placement groups of the serving and rollout
  engines. Then `restart the training service <production.rst#restart-a-service>`__.

With a recipe directory, read ``reef recipe status demo`` and ``reef recipe status demo RUN_ID``:

.. list-table::
   :header-rows: 1

   * - You see
     - Do this
   * - ``running``, and no round trains
     - Compare the reports with what the recipe trains on. ``minimal`` trains when ``job_samples`` runs have a ``score``
       of ``min_score`` or more
   * - ``error`` in the ``training`` of a round
     - The training job failed, and the run goes on. Correct the job parameters, and start the run again
   * - ``(501)`` with ``set reef.recipe-sources`` or ``set reef.recipe-api-url``
     - Set it in the deployment file, and restart Reef
       (`Run recipe directories <production.rst#run-recipe-directories>`__)
   * - ``round tokens need the deployment's service tokens``
     - Set ``reef.tokens``
   * - ``the evaluation service has no value of the secrets``
     - Set each named variable in the environment of the evaluation service, and restart it
   * - ``src failed``, with a connection error
     - The sandbox does not reach ``reef.recipe-api-url``. On Linux, Docker gives a container no
       ``host.docker.internal``
   * - An error of Harbor or of Docker
     - Check that the evaluation host runs Docker, or has the credentials of ``sandbox.tasks.provider``

With a mounted recipe file:

- **The scenario does not load after a change of the deployment file:** its recipe no longer fits.
  `Mount a recipe <#mount-a-recipe-file>`__ that fits; the mount loads the scenario again.
- **No job:** check ``training_mode`` in the status first. In ``manual`` no automatic job starts and
  ``ready_samples`` is 0, however many samples wait: only a training request starts a job. In ``auto``, check
  ``job_data_ready`` and ``pipeline``: a job starts when ``ready_samples`` reaches ``job_samples``. Consumed or stale
  samples do not train again.
- **Failed job:** read its traceback, and check the loss flags in ``recipe.config.job-parameters`` of the recipe file.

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
