Run Reef in production
======================

This page takes a deployment that runs on one host to production. Each section is one choice: the options and when
to pick each, the ``serve.yaml`` block of the common choice, and then the details.

- **You will:** run Reef on several hosts, with shared state, tokens, and the training, serving and sandboxes that
  you choose.
- **You need:** a loop that runs on one host (`Use Reef <use-reef.rst>`__); a PostgreSQL database and a disk that
  every host mounts; the credentials of each hosted service that you choose.

.. figure:: ../assets/production-choices-light.svg
   :alt: What you choose for production. Agents, apps and coding agents call Reef. Reef's six services run in one process or one process each. Serving runs on SGLang or vLLM on your GPUs, on an upstream provider or on Tinker's sampler. Training runs on Slime on your GPUs, on Tinker, on Spindle on Modal or on your own backend. Task sandboxes run on Docker, E2B or Modal. Every service reads and writes the state: records and work queues in SQLite or PostgreSQL, versions in a Git LFS repository, and files on a disk that the hosts share.

Each choice is one section of this page:

.. list-table::
   :header-rows: 1

   * - You choose
     - Options
     - Set with
   * - `The processes <#split-the-services>`__
     - One process, or one process for each service
     - ``reef serve --service NAME``
   * - `The state <#keep-the-state>`__
     - SQLite on one host, or PostgreSQL; a Git LFS repository, local or on Hugging Face
     - ``storage``
   * - `The training <#train>`__
     - Slime on your GPUs, Tinker, Spindle on Modal, or your own backend
     - ``training.backend``
   * - `The serving <#serve>`__
     - SGLang or vLLM on your GPUs, a remote GPU host, Tinker's sampler, or an upstream provider
     - ``inference``
   * - `The task sandboxes <#run-tasks-in-sandboxes>`__
     - Docker, E2B or Modal
     - ``environment`` of an evaluation, ``harness.executor``
   * - `The agents <connect-an-agent.rst>`__
     - Any OpenAI-compatible client, ``reef-client``, or a coding agent
     - The client's base URL
   * - `Access and monitoring <#secure-and-observe>`__
     - Tokens, a proxy for TLS, logs, Weights & Biases, OpenTelemetry
     - ``reef.tokens``, ``observability``

Each setting is a key of the deployment file, ``serve.yaml`` (`The deployment file <../reference/configuration.rst>`__),
except the ``environment`` of an evaluation request.
`On AWS and Google Cloud <#on-aws-and-google-cloud>`__ says which cloud service fills each part.
`Production interfaces <../developer-guide/production-interfaces.rst>`__ gives the contract of each part, for a class
of your own.

.. warning::

   Choose the state before the first training job. A change of storage backend later does not move the data.

From one host to production
---------------------------

Start from a deployment file that runs on one host, such as the ``minimal`` recipe's
`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__. Keep its ``inference`` and ``training`` sections.

.. container:: steps

   #. Change two sections of ``serve.yaml``: listen for other hosts, and share the state.

      .. code:: yaml

         reef:
           # Listen for other hosts. Reef refuses a public address without a token.
           host: 0.0.0.0
           tokens:
             - ${REEF_TOKEN}
         storage:
           # The records and the work queues, for every service.
           record-backend: postgres
           record-database-url: ${REEF_RECORD_DATABASE_URL}
           # The versions and the files, on a disk that every host mounts.
           artifact-repository: /mnt/reef/artifacts.git
           agent-record-dir: /mnt/reef/agent-record

   #. Optional: to hold each new version back until you choose it, add this section to the recipe file
      (``recipe.yaml``, `The activation section <../reference/configuration-recipe.rst#the-activation-section>`__),
      and mount the file again:

      .. code:: yaml

         activation:
           module: never

   #. Start one process for each service, with the same deployment file:

      .. code:: bash

         reef serve -c serve.yaml --service control --reef.port 8900
         reef serve -c serve.yaml --service inference --reef.port 8902
         reef serve -c serve.yaml --service training --reef.port 8904

   #. Check each process with ``curl -f http://<host>:<port>/healthz``. Send model calls to the inference process,
      and scenarios and reports to control (`Route the requests <#route-the-requests>`__).

.. note::

   This page was not run on several hosts. A test checks that its settings are settings of Reef, and the loop of
   `Use Reef <use-reef.rst>`__ ran on one host with two GPUs, SQLite and a local repository.

Split the services
------------------

``reef serve`` runs the six `services <../reference/services.rst>`__ in one process. Choose how many processes:

.. list-table::
   :header-rows: 1

   * - Choose
     - When
   * - One process (the default)
     - One host, and a restart of everything is acceptable
   * - One process for each service, ``reef serve --service NAME``
     - To scale one service, or to keep inference up while control restarts

Start each process as in step 3 above. Each process needs:

- the same Reef version, deployment file and ``REEF_TOKEN`` as the others;
- the shared state (`Keep the state <#keep-the-state>`__);
- its own port, ``storage.artifact-work-dir`` and ``storage.artifact-cache-dir``.

.. list-table::
   :header-rows: 1

   * - Service
     - How many
     - Needs
   * - control
     - One active, and standbys that take over
     - The state
   * - inference
     - Any number; one of them starts the engines
     - The GPUs, or the address of the engines
   * - training
     - ``training.max-jobs`` jobs for each process
     - The training backend's credentials, and write access to the checkpoints
   * - evaluation
     - ``evaluation.max-sandboxes`` sandboxes for each process
     - The sandbox provider's credentials
   * - data, harness
     - Any number
     - The state

The control, training and inference processes also need the recipe's package. To check the processes, ``curl -f``
the ``/healthz`` of each, and read ``GET /reef/status`` on control.

Route the requests
~~~~~~~~~~~~~~~~~~

Send each request to the service that lists its route (`Services <../reference/services.rst#the-services>`__). Only
inference answers model requests:

- Set ``harness.inference-url`` to an inference address that harness clients reach.
- For a composite recipe, set ``reef.served-url`` to an inference address that the other services reach.
- Point ``reef-client harness connect`` at control: it also lists and creates scenarios. Other harness clients can
  call the harness service.
- Keep engine addresses private.

After 30 seconds without control, a data write returns ``synced: false`` and a harness import returns 503. Both stay
queued. Sending the same files again waits for the first import.

Restart a service
~~~~~~~~~~~~~~~~~

- **Control:** inference and queued work continue; new work and data sync wait. A standby takes over. Send control
  traffic to the instance that answers ``/healthz``. To upgrade, start the new standby before you stop the active one.
- **Inference:** when another replica takes over the engines, it starts them again, local and remote, and requests in
  flight end. Poll `startup status <../reference/http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__
  before you send traffic. Restart inference after a reset of the coordination store.
- **Training:** jobs wait and consume no samples. Tinker and Spindle imports return 503 after 60 seconds.
- **Evaluation:** with ``evaluation.on-stop: finish``, set ``evaluation.finish-timeout-s`` below the supervisor's kill
  deadline. A forced kill uses up an attempt, and the retry waits for the lease to expire.

To check a restart, read ``GET /reef/status`` on control. `Restart and recovery <operate.rst#restart-and-recovery>`__
says what training does after a restart.

Keep the state
--------------

Choose where each of the three parts of the state lives:

.. list-table::
   :header-rows: 1

   * - Part
     - One host (the default)
     - Several hosts
     - Other storage
   * - Records and work queues
     - SQLite under ``.reef/``
     - PostgreSQL that every host reaches
     - A ``storage.record-backend`` class
       (`Storage <../developer-guide/production-interfaces.rst#storage>`__)
   * - Versions
     - A local Git LFS repository under ``.reef/``
     - The same repository on a shared disk where file locks work, such as NFS; or a Hugging Face repository
     - A ``storage.artifact-backend`` class
   * - Files: task files, job directories, checkpoints
     - Local directories
     - A disk that every host mounts
     - ``storage.segment-backend`` and ``storage.task-file-backend`` classes, such as for an object store

The common choice for several hosts is PostgreSQL and a shared disk. Install the extra:

.. code:: bash

   uv pip install 'reef-infra[postgres]'

Then set these keys in ``serve.yaml``:

.. code:: yaml

   storage:
     record-backend: postgres
     record-database-url: ${REEF_RECORD_DATABASE_URL}

- **PostgreSQL:** the role must create schemas. To check it, start Reef: it creates the schemas ``reef_records``,
  ``reef_records_coordination`` and ``reef_data``.
- **Files:** every service must reach the task files and the job directories under ``storage.agent-record-dir``. The
  training host must reach the checkpoints.

To keep the versions in a Hugging Face repository, set this in ``serve.yaml``:

.. code:: yaml

   storage:
     artifact-backend:
       module: reef.artifact.git_lfs:GitLFSRepositoryBackendFactory
       config:
         repository: https://huggingface.co/org/my-versions
         refs: branches-and-tags
         token_env: HF_TOKEN

Isolate the data store
~~~~~~~~~~~~~~~~~~~~~~

The data store holds the data items: records, trajectories, tasks and artifacts. Deployments with different record
schemas still share the schema ``reef_data``. To give one deployment its own, set this in ``serve.yaml``:

.. code:: yaml

   storage:
     data-store:
       module: reef.storage.sql.data.store:PostgresDataStore
       config:
         database_url: ${REEF_DATA_DATABASE_URL}
         schema: reef_data_acme

Every service must also reach the task files, and either the segment files or ``<agent-record-dir>/job-directories``.
Across hosts, use shared-store plugins. Once content is in segments, keep ``storage.segment-backend`` set, or Reef
cannot read it. To check it, read an uploaded item through a service on another host.

Record retention
~~~~~~~~~~~~~~~~

``storage.agent-record-retention-max-bytes`` caps record bodies, not disk use. Indexes and delayed cleanup take more,
and SQLite does not shrink its file. Reef skips a pending report whose records were removed, and logs a warning. For
longer retention, keep backups. To check it, the ``pipeline`` object of ``/reef/status`` counts evicted records.

Back up a deployment
~~~~~~~~~~~~~~~~~~~~

Stop all writers, then copy:

- the scenario, data and coordination databases, custom schemas included;
- the artifact repository with its Git LFS objects, or the plugin's storage;
- the task files, segment files and job directories;
- the training checkpoints, the backend ``state-dir`` and the harness ``harness.state_dir``.

Working copies and caches can be rebuilt. Tinker artifacts also need their remote checkpoints and service.

Upgrade from a Reef that wrote older formats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Back up first. The data store upgrades in one transaction, and older Reef versions then refuse it. A data store or
PostgreSQL record schema newer than this version fails without changes.

This version reads only ``reef-commit/9`` and ``reef-scenario/8`` commits and scenario metadata, with no migration.
For older formats, use a new deployment directory or schema, and create the scenarios again. Reef leaves the old data.
To check it, read ``/reef/status``.

Train
-----

``training.backend`` selects where the jobs of a weight recipe train. The recipe file stays the same. There is no
default backend: without ``training.backend`` the deployment trains no weights, and Reef refuses to mount a weight
recipe.

.. list-table::
   :header-rows: 1

   * - Backend
     - Pick it when
     - Install
     - Credentials
   * - ``slime``
     - You have GPUs. Trains all parameters or LoRA, and every weight recipe that ships.
     - The `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__
     - None
   * - ``tinker``
     - You have no GPU. Trains LoRA on the Tinker service, with ``sft`` or TTT-Discover only.
     - ``reef-infra[tinker]``
     - ``TINKER_API_KEY``
   * - ``spindle_full``
     - You want all parameters without your own GPUs, on a Spindle engine that you deploy on Modal
     - ``reef-infra[tinker]`` and ``reef-infra[modal]``
     - The Spindle key in ``TINKER_API_KEY``, ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``, ``HF_TOKEN``
   * - ``package.module:ClassName``
     - None of the above fits
     - Your package
     - Your backend's
       (`Training backend <../developer-guide/production-interfaces.rst#training-backend>`__)

The common choice is Slime on your GPUs. The training GPUs and the serving GPUs are separate. Set this in
``serve.yaml``:

.. code:: yaml

   inference:
     num-gpus: 4
   training:
     backend: slime
     options:
       actor-num-gpus-per-node: 4
       num-gpus-per-node: 8
       global-batch-size: 32

Slime trains on a Ray cluster: the one that Reef starts on this host, or yours at ``training.ray-address``. Slime
trains one scenario for each deployment. `Train model weights <evolve-your-model.rst>`__ has the GPU image and the
checkpoint settings.

Train with Tinker
~~~~~~~~~~~~~~~~~

Tinker trains a LoRA adapter on its own service, so the Reef host needs no GPU. Set this in ``serve.yaml``, with a
``state-dir`` that this deployment alone uses and keeps:

.. code:: yaml

   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker
       lora-rank: 32

The `training settings <../reference/configuration-settings.rst#training>`__ describe each option. To check it,
``GET /reef/scenarios/{scenario}/artifacts`` lists a new artifact after a job.

**Run the smoke test first.** It trains one step on synthetic rewards and costs Tinker credits. Run it once per new
state directory (`example <../../tutorials/tinker/README.md>`__):

.. code:: bash

   uv pip install -e '.[tinker]'
   export TINKER_API_KEY="..."
   export REEF_TOKEN=reef-local
   export REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
   reef serve -c tutorials/tinker/serve.yaml
   # when /healthz answers, in another terminal with the same environment:
   python tutorials/tinker/smoke.py

It prints ``Committed one Tinker update`` on success.

**Limits.** By default Tinker's sampler serves the model, and Tinker serves one training scenario:

- The sampler takes text messages on ``/v1/chat/completions`` only. Tools, multimodal content, other routes,
  several outputs and unknown options return 400.
- A stream arrives as one SSE reply when the answer is complete.
- With no token limit, the answer can fill the context window (1024 tokens when the service states none). A prompt
  that fills the window returns 400 ``context_length_exceeded``.
- Use one chat template for training and serving. A sample that does not render or fit does not train.
- Tinker trains ``sft`` and `TTT-Discover <../../recipes/tttd/README.md>`__. SAO, SDFT, SDPO, OPD and OpenClaw-RL
  need Slime.

**Jobs and checkpoints.** A new scenario serves the base model. A job restores weights and optimizer state, and saves
at its end. When the recipe file sets ``recipe.config.job_parameters.save_interval``
(`The recipe file <../reference/configuration-recipe.rst>`__), the job also saves at that interval of optimizer steps.
The next job, and a restart, continue from the last save, served or not
(`train-from <operate.rst#train-from-an-artifact>`__ changes this).

An artifact references a remote checkpoint, so keep the account, project, service and checkpoints. Reef never deletes
them, and rejects checkpoints of another service. An API call with an unknown result can cost credits, or leave a
checkpoint that no artifact names.

**Serve the adapters on SGLang.** To serve more than one scenario, serve the adapters on your GPUs. Set this in
``serve.yaml``:

.. code:: yaml

   inference:
     model-path: Qwen/Qwen3-8B
     backend: sglang
     num-gpus: 2
     max-loaded-adapters: 2
   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker
       lora-rank: 32

Reef converts each checkpoint to a PEFT adapter. Give one adapter slot per scenario, plus one for an update. Match the
base model, tokenizer and chat template. SGLang must support ``lm_head`` adapters. Spindle checkpoints cannot serve
this way, and only stub-engine tests cover this setup. To check it, poll ``inference/status`` until ``state`` is
``ready``.

To serve on a GPU host other than the Reef host, see `Serve from a remote GPU host <#serve-from-a-remote-gpu-host>`__.

Train all parameters on Spindle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deploy a `Spindle <https://github.com/modal-projects/spindle>`__ full-parameter engine for the exact base revision.
Install ``reef-infra[modal]``. Supply Modal credentials, the Spindle key in ``TINKER_API_KEY``, and an ``HF_TOKEN``
that reads the base. Then set this in ``serve.yaml``:

.. code:: yaml

   inference:
     model-path: org/model
   training:
     backend: spindle_full
     options:
       state-dir: /var/lib/reef/spindle-full
       base-url: https://<workspace>--spindle-server.modal.run
       base: hf://org/model@0123456789abcdef0123456789abcdef01234567
       release-repo: org/model-releases
       modal-environment: spindle
       learning-rate: 1.0e-6

- Each checkpoint exports weights, tokenizer and templates to a new release commit. Spindle serves it by default, and
  Reef's engines can load it.
- An import must match the base, or hold a full-parameter manifest of the same service. Other weights return 400.
- Use one engine and scenario per base. Each job pays for GPU startup and export.

The `training settings <../reference/configuration-settings.rst#training>`__ describe each key, ``score-centering``
included.

Serve
-----

Choose where the model serves:

.. list-table::
   :header-rows: 1

   * - The model serves on
     - Pick it when
     - Set
   * - SGLang or vLLM on this host's GPUs (default: SGLang)
     - The Reef host has the GPUs. vLLM serves full weights only.
     - ``inference.backend: sglang`` or ``vllm``, ``inference.num-gpus``
   * - A GPU host that you run
     - The GPUs are on another host
     - ``inference.remote.url``
   * - Tinker's sampler
     - You train on Tinker, and text chat is enough. It is the default with Tinker.
     - ``training.backend: tinker``
   * - An upstream provider
     - The deployment has no ``training.backend``: Reef records the calls, or evolves a harness
     - ``inference.upstream-url``, ``inference.upstream-model``
   * - Your own runtime
     - None of the above fits
     - ``inference.serving: package.module:Factory``
       (`Serving runtime <../developer-guide/production-interfaces.rst#serving-runtime>`__)

The common choice is SGLang on this host's GPUs. Set this in ``serve.yaml``:

.. code:: yaml

   inference:
     model-path: Qwen/Qwen3-8B
     backend: sglang
     num-gpus: 2

A new version loads into the running engine. After a restart, poll
``GET /reef/scenarios/{scenario}/inference/status`` until ``state`` is ``ready`` before you send traffic.
`Inference settings <../reference/configuration-inference.rst>`__ has the keys of each row.

Serve from a remote GPU host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. On a GPU host with Reef and SGLang, set ``REEF_REMOTE_CONTROL_TOKEN`` and ``REEF_REMOTE_INFERENCE_TOKEN`` to two
   different values, and run ``python -m reef.inference.remote --port 8000``.
#. On the Reef host, set the same two variables, and ``inference.remote.url`` in ``serve.yaml``. Prefer HTTPS.

- The control token can start model code and replace weights: keep it secret.
- One runtime controls the component, and stopping it stops the engines.
- Reef checks the component every 30 seconds, and reloads adapters after a restart.
- When the GPU host sees Reef's files at the same paths, as on one host or on a shared filesystem, add
  ``--shared-filesystem`` to the command and set ``inference.remote.shared-filesystem: true``. A new full-weight
  version then loads from Reef's files in place, without an upload.

Run tasks in sandboxes
----------------------

Reef runs a task in a sandbox in two places: an evaluation of a version, and the evaluation runs of a harness recipe.
Choose the provider:

.. list-table::
   :header-rows: 1

   * - Provider
     - Pick it when
     - Install
     - Credentials
   * - Docker (the default of an evaluation)
     - The hosts of the evaluation service can run the task containers
     - A running Docker daemon
     - None
   * - E2B
     - You want hosted sandboxes that start the task's own image. A task with several Compose services needs an
       AgentENV deployment.
     - ``reef-infra[e2b]``
     - ``E2B_API_KEY``
   * - Modal
     - You want hosted sandboxes, and a task ends within 24 hours
     - ``reef-infra[modal]``
     - ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``

**An evaluation** names its provider in the request:

.. code:: bash

   curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
     "$REEF_URL/reef/scenarios/demo/evaluations" \
     -d '{"artifact_id": "<artifact_id>", "harness": {"name": "terminus-2"}, "environment": "e2b"}'

One evaluation process runs ``evaluation.max-sandboxes`` sandboxes at once (4 by default). Set it to the provider's
quota divided by the number of evaluation processes. With the activation rule ``evaluated`` in the recipe file
(`The activation section <../reference/configuration-recipe.rst#the-activation-section>`__), a version serves when its
evaluation reaches ``min_mean_score`` (`Evaluation <../reference/http-api-evaluation.rst>`__).

**The runs of a harness recipe** use the executor that ``harness.executor`` names: ``local``, ``sandbox``, ``e2b`` or
``modal``. E2B and Modal refuse ``egress_hosts`` and ``limits``
(`Harness settings <../reference/configuration-harness.rst>`__). This ``serve.yaml`` block runs them on E2B, with
eight sandboxes for each evaluation process:

.. code:: yaml

   evaluation:
     max-sandboxes: 8
   harness:
     adapter: pi
     executor: e2b

For another provider, write a ``RemoteExecutor`` (`Sandbox <../developer-guide/production-interfaces.rst#sandbox>`__).

Connect an agent
----------------

An agent uses Reef as its model endpoint: any OpenAI-compatible client, the Python ``reef-client``, or a coding agent
such as Claude Code, Codex, OpenCode or pi. `Connect an agent <connect-an-agent.rst>`__ gives each way and its
adapters.

Secure and observe
------------------

.. list-table::
   :header-rows: 1

   * - You need
     - Set
   * - Access control
     - ``reef.tokens``. Every token opens every route. Several tokens let you change one without downtime. For
       per-user permissions, put a gateway in front of Reef.
   * - TLS
     - Reef serves HTTP. Put a proxy that ends TLS in front of it.
   * - Browser consoles
     - ``reef.console-origins``: the origins that may call Reef.
   * - Metrics
     - ``observability.wandb``: Weights & Biases (``reef-infra[wandb]``).
   * - Traces
     - ``observability.tracing``: the records as OpenTelemetry traces, message content included
       (``reef-infra[opentelemetry]``).

Reef refuses to listen on a public address without a token. This ``serve.yaml`` block sets two tokens, for a change of
token, and sends metrics to Weights & Biases:

.. code:: yaml

   reef:
     host: 0.0.0.0
     tokens:
       - ${REEF_TOKEN}
       - ${REEF_NEXT_TOKEN}
   observability:
     wandb:
       enabled: true
       project: reef

`Observability <../reference/configuration-observability.rst>`__ has the keys. For status and logs, see
`Check health and status <operate.rst#check-health-and-status>`__.

On AWS and Google Cloud
-----------------------

Reef uses standard parts, so it runs on either cloud. Reef's own cloud code is the S3 reader and writer only.

.. list-table::
   :header-rows: 1

   * - Reef needs
     - On AWS
     - On Google Cloud
     - In Reef
   * - Hosts with GPUs, for Slime and the engines
     - EC2 GPU instances
     - Compute Engine GPU instances
     - The Reef GPU image runs on any host with NVIDIA GPUs
   * - PostgreSQL
     - RDS for PostgreSQL
     - Cloud SQL for PostgreSQL
     - ``storage.record-database-url``
   * - A disk that the hosts share
     - EFS
     - Filestore
     - An NFS mount. A FUSE mount of an object store does not work for the Git repository.
   * - A place for the versions
     - The shared disk, or Hugging Face
     - The shared disk, or Hugging Face
     - ``storage.artifact-backend``. An S3 or GCS backend is a plugin that you write.
   * - Imports and exports of data
     - ``s3://`` URIs, with ``reef-infra[s3]``
     - Not built in
     - `Data upload <../reference/http-api-data-upload.rst>`__
   * - Task sandboxes
     - Docker on the hosts, or E2B or Modal
     - Docker on the hosts, or E2B or Modal
     - `Run tasks in sandboxes <#run-tasks-in-sandboxes>`__

Reef ships no Kubernetes chart. Each service is one ``reef serve --service NAME`` process with ``/healthz``, so a
process manager or an orchestrator of your choice runs them.

Before you go live
------------------

#. The state is on PostgreSQL and a repository that every host reaches.
#. ``reef.tokens`` is set, and a proxy ends TLS.
#. Each process answers ``/healthz``, and ``GET /reef/status`` shows no ``error``.
#. A test scenario went through the whole loop: `Use Reef <use-reef.rst>`__, steps 2 to 5.
#. You stopped the writers and copied the state once (`backup <#back-up-a-deployment>`__).

Next steps
----------

- `Operate a deployment <operate.rst>`__: mount a recipe, choose what serves, train from a version, recover after a
  restart, and troubleshoot.
- `Services <../reference/services.rst>`__: each service's routes and work queues.
