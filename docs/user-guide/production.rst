Run Reef in production
======================

The deployment file that runs on one host also runs in production. For production you choose where each part runs.
Each choice is one section of this page:

.. figure:: ../assets/production-choices-light.svg
   :alt: What you choose for production. Agents, apps and coding agents call Reef. Reef's seven services run in one process or one process each. Serving runs on SGLang or vLLM on your GPUs, on an upstream provider or on Tinker's sampler. Training runs on Slime on your GPUs, on Tinker, on Spindle on Modal or on your own backend. Task sandboxes run on Docker, E2B or Modal. Every service reads and writes the state: records and work queues in SQLite or PostgreSQL, versions in a Git LFS repository, and files on a disk that the hosts share.

.. list-table::
   :header-rows: 1

   * - You choose
     - Options
     - Set with
   * - `The processes <#split-the-services>`__
     - One process, or one process for each service
     - ``reef serve --service NAME``
   * - `The state <#keep-the-state>`__
     - SQLite on one host, or PostgreSQL. A Git LFS repository, local or on Hugging Face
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
   * - `Access and monitoring <#secure-and-observe>`__
     - Tokens, a proxy for TLS, logs, Weights & Biases, OpenTelemetry
     - ``reef.tokens``, ``observability``

Agents connect as they do on one host (`Connect an agent <connect-an-agent.rst>`__).
`Production interfaces <../developer-guide/production-interfaces.rst>`__ gives the base class of each part that you
can replace.

From one host to production
---------------------------

First run the loop once on one host (`Use Reef <use-reef.rst>`__). Then choose the state, before the first training
job: a later change of backend does not move the data.

Start from the deployment file of one host, such as
`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__ of the ``minimal`` recipe. The ``inference`` and
``training`` sections stay. Add a token and the shared state:

.. code:: yaml

   reef:
     host: 0.0.0.0                 # Reef refuses a public address without a token
     tokens:
       - ${REEF_TOKEN}
   storage:
     record-backend: postgres      # the records and the work queues
     record-database-url: ${REEF_RECORD_DATABASE_URL}
     artifact-repository: /mnt/reef/artifacts.git   # the versions, on a disk that every host mounts
     agent-record-dir: /mnt/reef/agent-record

The recipe file stays a separate file. To hold each new version back until a person selects it, add
``activation: {module: never}`` to the recipe file.

Then start one process for each service (next section). A test checks that the settings of this section are
settings of Reef. A deployment on several hosts was not run for this page.

Split the services
------------------

``reef serve`` runs the seven `services <../reference/services.rst>`__ in one process. To scale a service, or to keep
inference up while control restarts, run one process for each service:

.. code:: bash

   reef serve -c serve.yaml --service control    --reef.port 8900
   reef serve -c serve.yaml --service inference  --reef.port 8902
   reef serve -c serve.yaml --service samples    --reef.port 8903
   reef serve -c serve.yaml --service training   --reef.port 8904
   reef serve -c serve.yaml --service evaluation --reef.port 8905

.. list-table::
   :header-rows: 1

   * - Service
     - Copies
     - Needs
   * - control
     - One active, and standbys that take over
     - The state, and the recipe's package
   * - inference
     - Any number. One of them starts the engines
     - The GPUs, or the address of the engines
   * - samples
     - Any number. Each trainer has one selection at a time
     - The state, and the recipe's package
   * - training
     - ``training.max-jobs`` jobs for each process
     - The training backend's credentials, write access to the checkpoints, and the recipe's package
   * - evaluation
     - ``evaluation.max-sandboxes`` sandboxes for each process
     - The sandbox provider's credentials
   * - data, harness
     - Any number
     - The state

**Rules**

- Every process uses the same Reef version, the same deployment file, the same ``REEF_TOKEN`` and the shared state.
- Each process has its own port, ``storage.artifact-work-dir`` and ``storage.artifact-cache-dir``.
- Only control holds the control lease. The other services take their work from the queues of the shared store.

**Notes**

- Check each process with ``curl -f http://<host>:<port>/healthz``, and read ``GET /reef/status`` on control.
- `Services <../reference/services.rst>`__ lists the routes, the stores and the queues of each service.

Route the requests
~~~~~~~~~~~~~~~~~~

- Send each request to the service that lists its route
  (`Services <../reference/services.rst#the-services>`__). Model calls go to inference. Scenarios and reports go to
  control.
- Set ``harness.inference-url`` to an inference address that harness clients reach.
- For a composite recipe, set ``reef.served-url`` to an inference address that the other services reach.
- Point ``reef-client harness connect`` at control: it also lists and creates scenarios.
- Keep the engine addresses private.

Restart a service
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Service
     - While it is down
     - Notes
   * - control
     - Inference and queued work go on. New work and data sync wait. A standby takes over
     - To upgrade, start the new standby before you stop the active one. After 30 seconds without control, a data
       write returns ``synced: false`` and a harness import returns 503. Both stay queued
   * - inference
     - Requests in flight end. Another replica starts the engines again, local and remote
     - Poll `the startup status <../reference/http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__
       before you send traffic. Restart inference after a reset of the coordination store
   * - samples
     - The record selections wait in the samples queue, so no new sample and no new job
     - A restarted process loads each scenario on demand and takes the waiting selections
   * - training
     - Jobs wait and use no samples
     - Tinker and Spindle imports return 503 after 60 seconds
   * - evaluation
     - Rollouts wait in the queue
     - With ``evaluation.on-stop: finish``, set ``evaluation.finish-timeout-s`` below the kill deadline of your process
       manager. A forced kill uses up an attempt, and the retry waits until the lease expires

Keep the state
--------------

On one host the defaults work: SQLite and a local Git repository under ``.reef/``. Several hosts share three things:

.. list-table::
   :header-rows: 1

   * - State
     - Holds
     - For several hosts
   * - Records and work queues
     - Records, reports, settings, samples and the queues between services
     - PostgreSQL: ``storage.record-backend: postgres``
   * - Versions
     - Each version of each scenario
     - A Git LFS repository on a shared disk, or on Hugging Face: ``storage.artifact-backend``
   * - Files
     - Task files, job directories and checkpoints
     - A shared disk under ``storage.agent-record-dir``

**PostgreSQL.** Install ``reef-infra[postgres]``. The database role must be able to create schemas. At the start,
Reef creates ``reef_records``, ``reef_records_coordination`` and ``reef_data``.

**A repository on Hugging Face:**

.. code:: yaml

   storage:
     artifact-backend:
       module: reef.artifact.git_lfs:GitLFSRepositoryBackendFactory
       config:
         repository: https://huggingface.co/org/my-versions
         refs: branches-and-tags
         token_env: HF_TOKEN

**Rules**

- A shared disk for the repository must support file locks, as NFS does. A FUSE mount of an object store does not.
- Every service reaches the task files and the job directories. The training host reaches the checkpoints.

**Notes**

- For another kind of storage, such as an object store, write a plugin. ``storage.artifact-backend``,
  ``storage.segment-backend`` and ``storage.task-file-backend`` each take a ``package.module:ClassName``.
- `Storage settings <../reference/configuration-settings.rst>`__ lists every key.

Isolate the data store
~~~~~~~~~~~~~~~~~~~~~~

The data store holds the data items: records, trajectories, tasks and artifacts. Deployments share ``reef_data`` by
default. To give one deployment its own schema:

.. code:: yaml

   storage:
     data-store:
       module: reef.storage.sql.data.store:PostgresDataStore
       config:
         database_url: ${REEF_DATA_DATABASE_URL}
         schema: reef_data_acme

Once content is in segments, keep ``storage.segment-backend`` set, or Reef cannot read it.

Record retention
~~~~~~~~~~~~~~~~

``storage.agent-record-retention-max-bytes`` limits the bytes of the record bodies, not the disk use: indexes and
delayed cleanup take more, and SQLite does not shrink its file. Reef skips a waiting report whose records were removed,
and logs a warning. The ``pipeline`` object of ``/reef/status`` counts the removed records.

Back up a deployment
~~~~~~~~~~~~~~~~~~~~

Stop all writers, then copy:

- the scenario, data and coordination databases, with any custom schemas;
- the artifact repository with its Git LFS objects, or the storage of your plugin;
- the task files, the segment files and the job directories;
- the training checkpoints, the backend's ``state-dir`` and the harness ``harness.state_dir``.

Working copies and caches can be built again. A Tinker artifact also needs its remote checkpoint and service.

Upgrade from a Reef that wrote older formats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Back up first. The data store upgrades in one transaction, and older Reef versions then refuse it.
- A data store or record schema that is newer than this version fails, and Reef changes nothing.
- This version reads only ``reef-commit/9`` commits and ``reef-scenario/8`` scenario metadata, with no migration. For
  older formats, use a new deployment directory or schema, and create the scenarios again. Reef leaves the old data.

Train
-----

``training.backend`` selects where the jobs of a weight recipe train. There is no default: without it, Reef refuses
to mount a weight recipe. The recipe file does not change with the backend.

.. list-table::
   :header-rows: 1

   * - ``training.backend``
     - Trains
     - Install
     - Credentials
   * - ``slime``
     - All parameters or LoRA, on your GPUs
     - The `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__
     - None
   * - ``tinker``
     - LoRA, on the Tinker service. The Reef host needs no GPU
     - ``reef-infra[tinker]``
     - ``TINKER_API_KEY``
   * - ``spindle_full``
     - All parameters, on a Spindle engine that you deploy on Modal
     - ``reef-infra[tinker]`` and ``reef-infra[modal]``
     - The Spindle key in ``TINKER_API_KEY``, ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``, ``HF_TOKEN``
   * - ``package.module:ClassName``
     - Your own ``TrainingDeployment``
     - Yours
     - Yours

**Slime:**

.. code:: yaml

   inference:
     num-gpus: 4                   # the serving GPUs
   training:
     backend: slime
     options:
       actor-num-gpus-per-node: 4  # the training GPUs, apart from the serving GPUs
       num-gpus-per-node: 8
       global-batch-size: 32

**Rules**

- Slime trains on a Ray cluster: the one that Reef starts on this host, or yours at ``training.ray-address``.
- Slime trains one scenario for each deployment. Every weight recipe that ships trains on it.
- Tinker trains ``sft`` and `TTT-Discover <../../recipes/tttd/README.md>`__. SAO, SDFT, SDPO, OPD and OpenClaw-RL need
  Slime.

**Notes**

- `Evolve a model <evolve-your-model.rst>`__ has the GPU image and the checkpoint settings.
- `Training backends <../developer-guide/production-interfaces.rst#training-backend>`__ gives the base class of your
  own backend.
- `Training settings <../reference/configuration-settings.rst#training>`__ lists every key.

Train with Tinker
~~~~~~~~~~~~~~~~~

.. code:: yaml

   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker   # keep it, and use it for this deployment only
       lora-rank: 32

Run the paid smoke test once for each new state directory. It trains one step on synthetic rewards and prints
``Committed one Tinker update`` (`the example <../../tutorials/tinker/README.md>`__):

.. code:: bash

   uv pip install -e '.[tinker]'
   export TINKER_API_KEY="..." REEF_TOKEN=reef-local REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
   reef serve -c tutorials/tinker/serve.yaml
   python tutorials/tinker/smoke.py      # in another terminal, when /healthz answers

**Rules**

- Tinker's sampler serves one training scenario. To serve more, serve the adapters on SGLang (below).
- The sampler takes text messages on ``/v1/chat/completions`` only. Tools, multimodal content, other routes, several
  outputs and unknown options get 400.
- A stream arrives as one SSE reply when the answer is complete.
- Without a token limit, the answer can fill the context window (1024 tokens when the service states none). A prompt
  that fills the window gets 400 ``context_length_exceeded``.
- Use one chat template for training and serving. A sample that does not render or fit does not train.

**Jobs and checkpoints**

- A new scenario serves the base model. A job restores the weights and the optimizer state, and saves at its end.
- ``recipe.config.job_parameters.save_interval`` of the recipe file also saves at that interval of optimizer steps.
- The next job, and a restart, continue from the last save, served or not
  (`train-from <operate.rst#train-from-an-artifact>`__ changes this).
- An artifact references a remote checkpoint. Keep the account, the project, the service and the checkpoints. Reef
  never deletes them, and refuses the checkpoints of another service.
- An API call with an unknown result can cost credits, or leave a checkpoint that no artifact names.

**Serve the adapters on SGLang**

.. code:: yaml

   inference:
     model-path: Qwen/Qwen3-8B
     backend: sglang
     num-gpus: 2
     max-loaded-adapters: 2        # one for each scenario, plus one for an update
   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker
       lora-rank: 32

Reef converts each checkpoint to a PEFT adapter. Use the same base model, tokenizer and chat template. SGLang must
support ``lm_head`` adapters. Spindle checkpoints cannot serve this way. Only tests with a stub engine cover this
setup.

**Train all parameters on Spindle**

Deploy a `Spindle <https://github.com/modal-projects/spindle>`__ full-parameter engine for the exact base revision:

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

- Each checkpoint exports the weights, the tokenizer and the templates to a new release commit. Spindle serves it by
  default, and Reef's engines can load it.
- An import must match the base, or hold a full-parameter manifest of the same service. Other weights get 400.
- Use one engine and one scenario for each base. Each job pays for the GPU start and the export.

Serve
-----

.. list-table::
   :header-rows: 1

   * - The model serves on
     - Set
     - Notes
   * - SGLang or vLLM on this host's GPUs
     - ``inference.backend: sglang`` or ``vllm``, ``inference.num-gpus``
     - The default is SGLang. vLLM serves full weights only
   * - A GPU host that you run
     - ``inference.remote.url``
     - See below
   * - Tinker's sampler
     - ``training.backend: tinker``
     - The default with Tinker (`Train with Tinker`_)
   * - An upstream provider
     - ``inference.upstream-url``, ``inference.upstream-model``
     - For a deployment without ``training.backend``: Reef records the calls, or evolves a harness
   * - Your own runtime
     - ``inference.serving: package.module:Factory``
     - `Serving runtimes <../developer-guide/production-interfaces.rst#serving-runtime>`__

**A remote GPU host.** On the GPU host, with Reef and SGLang installed, run:

.. code:: bash

   python -m reef.inference.remote --port 8000

**Rules**

- Set ``REEF_REMOTE_CONTROL_TOKEN`` and ``REEF_REMOTE_INFERENCE_TOKEN`` to two different values, on both hosts. The
  control token can start model code and replace weights.
- Prefer HTTPS for ``inference.remote.url``.
- One runtime controls the host. Stopping the runtime stops the engines.
- When the GPU host sees Reef's files at the same paths, add ``--shared-filesystem`` and set
  ``inference.remote.shared-filesystem: true``. A new full-weight version then loads in place, without an upload.

**Notes**

- A new version loads into the running engine. After a restart, poll
  ``GET /reef/scenarios/{scenario}/inference/status`` until ``state`` is ``ready``.
- `Inference settings <../reference/configuration-inference.rst>`__ lists the keys of each row.

Run tasks in sandboxes
----------------------

Reef runs tasks in sandboxes in two places: the evaluation of a version, and the evaluation runs of a harness recipe.

.. list-table::
   :header-rows: 1

   * - Provider
     - Install
     - Credentials
     - Notes
   * - Docker
     - A running Docker daemon
     - None
     - The default of an evaluation
   * - E2B
     - ``reef-infra[e2b]``
     - ``E2B_API_KEY``
     - Starts the task's own image. A task with several Compose services needs an AgentENV deployment
   * - Modal
     - ``reef-infra[modal]``
     - ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``
     - A sandbox lives 24 hours at most

**An evaluation** names its provider in ``environment``:

.. code:: bash

   curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
     "$REEF_URL/reef/scenarios/demo/evaluations" \
     -d '{"artifact_id": "<artifact_id>", "harness": {"name": "terminus-2"}, "environment": "e2b"}'

**A harness recipe** uses ``harness.executor`` of the deployment file: ``local``, ``sandbox``, ``e2b`` or ``modal``.

**Rules**

- One evaluation process runs ``evaluation.max-sandboxes`` sandboxes at once, 4 by default. Set it to the provider's
  quota divided by the number of evaluation processes.
- E2B and Modal refuse ``egress_hosts`` and ``limits`` of the harness section.

**Notes**

- `Evaluation <../reference/http-api-evaluation.rst>`__ gives the request in full.
- `Harness settings <../reference/configuration-harness.rst>`__ lists the executor keys.
- For another provider, write a ``RemoteExecutor`` (`Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__).

Secure and observe
------------------

- **Tokens.** Set ``reef.tokens``. Every token opens every route. Several tokens let you change one without downtime.
  For permissions per user, put a gateway in front of Reef.
- **TLS.** Reef serves HTTP. Put a proxy that ends TLS in front of it.
- **Browser consoles.** ``reef.console-origins`` lists the origins that may call Reef.
- **Status and logs.** ``GET /reef/status`` on control gives the state of each scenario. Each process writes
  ``<reef.run-dir>/<process>.log``.
- **Metrics and traces.** ``observability.wandb`` sends metrics to Weights & Biases (``reef-infra[wandb]``).
  ``observability.tracing`` sends the records as OpenTelemetry traces, message content included
  (``reef-infra[opentelemetry]``). See `Observability <../reference/configuration-observability.rst>`__.

On AWS and Google Cloud
-----------------------

Reef uses standard parts. Its only code for a cloud is the S3 reader and writer.

.. list-table::
   :header-rows: 1

   * - Reef needs
     - On AWS
     - On Google Cloud
     - In Reef
   * - Hosts with GPUs
     - EC2 GPU instances
     - Compute Engine GPU instances
     - The Reef GPU image
   * - PostgreSQL
     - RDS for PostgreSQL
     - Cloud SQL for PostgreSQL
     - ``storage.record-database-url``
   * - A shared disk
     - EFS
     - Filestore
     - An NFS mount
   * - The versions
     - The shared disk, or Hugging Face
     - The shared disk, or Hugging Face
     - ``storage.artifact-backend``. An S3 or GCS backend is a plugin that you write
   * - Data imports and exports
     - ``s3://`` URIs, with ``reef-infra[s3]``
     - Not built in
     - `Data upload <../reference/http-api-data-upload.rst>`__
   * - Task sandboxes
     - Docker on the hosts, E2B or Modal
     - Docker on the hosts, E2B or Modal
     - `Run tasks in sandboxes`_

Reef ships no Kubernetes chart. Each service is one ``reef serve --service NAME`` process with ``/healthz``, so any
process manager or orchestrator runs them.

Before you go live
------------------

#. The state is on PostgreSQL, and a repository that every host reaches.
#. ``reef.tokens`` is set, and a proxy ends TLS.
#. Each process answers ``/healthz``, and ``GET /reef/status`` shows no ``error``.
#. A test scenario went through the whole loop (`Use Reef <use-reef.rst>`__, steps 2 to 5).
#. You stopped the writers and copied the state once (`Back up a deployment`_).

`Operate a deployment <operate.rst>`__ says how to choose what serves, train from a version, recover after a restart
and troubleshoot.
