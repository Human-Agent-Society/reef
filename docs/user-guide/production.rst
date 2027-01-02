Run Reef in production
======================

A Reef deployment is six `services <../reference/services.rst>`__ that share one state. The services are
control, inference, training, evaluation, data and harness. The state is the records and work queues, the
versions, and the files. On one host, ``reef serve`` runs all six services in one process, and the state lives
under ``.reef/``. In production, the same deployment file runs. You only choose where each part runs:

.. figure:: ../assets/production-choices-light.svg
   :alt: What you choose for production. Agents, apps and coding agents call Reef. Reef's six services run in one process or one process each. Serving runs on SGLang or vLLM on your GPUs, on an upstream provider or on Tinker's sampler. Training runs on Slime on your GPUs, on Tinker, on Spindle on Modal or on your own backend. Task sandboxes run on Docker, E2B or Modal. Every service reads and writes the state: records and work queues in SQLite or PostgreSQL, versions in a Git LFS repository, and files on a disk that the hosts share.

.. list-table::
   :header-rows: 1

   * - You choose
     - Options
     - Set in
   * - `The processes <#split-the-services>`__
     - One process, or one process for each service
     - ``--service``
   * - `The state <#keep-the-state>`__
     - SQLite on one host, or PostgreSQL. A Git LFS repository, local or on Hugging Face
     - ``storage``
   * - `The training <#train>`__
     - Slime on your GPUs, Tinker, Spindle on Modal, or your own backend
     - ``training``
   * - `The serving <#serve>`__
     - SGLang or vLLM on your GPUs, a remote GPU host, Tinker's sampler, or an upstream provider
     - ``inference``
   * - `The task sandboxes <#run-tasks-in-sandboxes>`__
     - Docker, E2B or Modal
     - ``sandbox``
   * - `Access and monitoring <#secure-and-observe>`__
     - Tokens, a proxy for TLS, logs, Weights & Biases, OpenTelemetry
     - ``reef``, ``observability``

Each name in the last column is a top-level section of the deployment file, except ``--service``: an option of
``reef serve``. An evaluation can also name its sandbox provider, in the ``sandbox`` field of its request.

Each section below is one of these choices. Each section says when you need it, what to set, what you get, and what
to watch for. Agents connect as they do on one host (`Connect an agent <connect-an-agent.rst>`__), and
`Production interfaces <../developer-guide/production-interfaces.rst>`__ gives the base class of each part that you
can replace.

From one host to production
---------------------------

Run the loop once on one host first (`Use Reef <use-reef.rst>`__). Then choose the state before the first training
job, because a later change of backend does not move the data.

Start from the deployment file of one host, such as
`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__ of the ``minimal`` recipe. Its ``inference`` and
``training`` sections stay as they are. Add a token and the shared state:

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

``${REEF_TOKEN}`` comes from the environment. When it is unset, the list is empty, and Reef refuses to start on a
public address.

The recipes do not change. To let a person approve each new version before it serves, see
`Hold new versions back <operate.rst#hold-new-versions-back>`__. Then start one process for each service, as the next
section shows. A deployment on several hosts was not run for this page.

Split the services
------------------

One process is enough until you need to scale a service, or to keep inference up while control restarts. Then run
each service in its own process, with the same deployment file:

.. code:: bash

   reef serve -c serve.yaml --service control    --reef.port 8900
   reef serve -c serve.yaml --service inference  --reef.port 8902
   reef serve -c serve.yaml --service training   --reef.port 8903
   reef serve -c serve.yaml --service evaluation --reef.port 8904
   reef serve -c serve.yaml --service data       --reef.port 8905
   reef serve -c serve.yaml --service harness    --reef.port 8906

Leave out a service that the deployment does not use. The harness service starts only with a ``harness`` section, and
the training service only with ``training.backend`` or a ``harness`` section.

Control holds the control lease and puts work in shared queues. By default each service opens those queues
directly. For an isolated trial, split services can use the
`Data Service domain APIs <../reference/data-service-rest/overview.rst#running-the-domain-apis>`__.
The other services take work from their queues, so you can run several copies of them:

.. list-table::
   :header-rows: 1

   * - Service
     - Copies
     - Needs
   * - control
     - One active, and standbys that take over
     - The state, with the directory of ``reef.recipe-sources``
   * - inference
     - Any number. One of them starts the engines
     - The GPUs, or the address of the engines
   * - training
     - ``training.max-jobs`` jobs for each process
     - The training backend's credentials, and write access to the checkpoints
   * - evaluation
     - ``evaluation.max-sandboxes`` sandboxes for each process
     - The sandbox provider's credentials. For the rounds of recipes, also Harbor, the directory of
       ``reef.recipe-sources`` and the secrets that the recipes name. With ``sandbox.recipe-rounds``, no Harbor and no
       secrets of recipes
   * - data, harness
     - Any number
     - The state

Every process must use the same Reef version, the same deployment file, the same ``REEF_TOKEN`` and the shared state.
During an upgrade, processes of two versions can run side by side for a while. Upgrade the workers of a queue before
the services that add items to it: inference first, then training, evaluation, data and harness, then control. From
this release on, a worker does not run an item that has a key which its version does not know. It hands the item back,
and the item waits for an upgraded worker without using up an attempt. Until then the item's ``error`` and the
worker's log name the key. Workers of earlier releases have no such check.
Each process needs its own port, ``storage.artifact-work-dir`` and ``storage.artifact-cache-dir``. To check a
process, call ``curl -f http://<host>:<port>/healthz``. ``GET /reef/status`` on control shows the state of each
scenario.

Embed Reef in a Python service
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you run your own aiohttp server, use the same settings for both layouts.
Call ``reef.assembly.build_app(settings)`` for one process. For a split deployment,
pass the name you would give to ``reef serve --service``.

.. code-block:: python

   from aiohttp import web
   from reef.assembly import ServiceSettings, build_app


   def data_service(settings: ServiceSettings) -> web.Application:
       return build_app(settings, service="data")

Add routes and middleware before you start the app. Use ``app.cleanup_ctx`` for
background tasks that need Reef. They stop before Reef closes its stores.
If you manage an ``AppRunner``, call ``await runner.cleanup()`` in a ``finally`` block
even if ``await runner.setup()`` fails. You own any inference handler you pass
to the combined app.

To let running work end before you stop the app, drain its service workers first. The app still answers requests
during the drain, but new work waits in the queues. Keep the app reachable, because its running work can call it. If
another instance already serves the same routes, send new client requests there first. A standby control does not
serve yet: it starts only after this one stops and releases the control lease.


.. code-block:: python

   import asyncio

   from reef.assembly import get_dispatcher

   drained = await asyncio.to_thread(get_dispatcher(app).workers.drain, 60.0)
   await runner.cleanup()

Reef's workers take no new work, and the call waits at most 60 seconds for the work that they run. ``drained`` is
``True`` when none of it is left. It does not cover other work in the process, such as a local training cycle, which
``runner.cleanup()`` stops. A worker class of your own must implement ``begin_stop`` and ``drain``. A drain is the
first part of a stop: the workers do not take work again.
``get_dispatcher`` works with the combined app and with the control app.

Authorize requests with your own users
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default a request needs a token of ``reef.tokens``. To let your own users in, pass a ``RequestAuthorizer`` to
``build_app``. Reef calls ``authorize`` with the request, its route and the scenario or owner that it acts on. Return
a ``Caller`` to accept the request. Raise ``RequestStatusError`` with status 401, 403 or 503 to refuse it.

Reef checks the credentials that it signs itself, such as `client tokens <../reference/http-api.rst#client-tokens>`__
and page links, before it calls ``authorize``. A valid one opens its own routes without your authorizer. So a user whom
your authorizer refuses can still use a client token until the token ends.

.. code-block:: python

   from aiohttp import web
   from reef.assembly import (
       BearerTokenAuthorizer,
       Caller,
       PublicRoute,
       RequestAuthorizer,
       RouteTarget,
       ServiceSettings,
       build_app,
   )


   class UserAuthorizer(RequestAuthorizer):
       def __init__(self, user_scenarios: dict[str, str], service_tokens: tuple[str, ...]) -> None:
           self.user_scenarios = user_scenarios  # The scenario that each user key may read.
           self.services = BearerTokenAuthorizer(service_tokens)

       async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
           user_key = request.headers.get("x-user-key")
           # Without this check, an empty key in user_scenarios would accept an empty header.
           scenario = self.user_scenarios.get(user_key) if user_key else None
           if scenario is not None and route is not None and route.access == "read" and target.scenario == scenario:
               return Caller(principal=f"user:{scenario}")
           return await self.services.authorize(request, route, target)


   def data_service(settings: ServiceSettings, user_scenarios: dict[str, str]) -> web.Application:
       if not any(settings.tokens):
           raise ValueError("Set reef.tokens: without tokens, BearerTokenAuthorizer accepts every request.")
       authorizer = UserAuthorizer(user_scenarios, settings.tokens)
       return build_app(settings, service="data", authorizer=authorizer)

Your authorizer also decides about the tokens of ``reef.tokens``. The example accepts them with
``BearerTokenAuthorizer``, which accepts every request when it has no token. So the example refuses to start without
one. Reef also needs ``reef.tokens`` to sign page links and download URLs.

Route the requests
~~~~~~~~~~~~~~~~~~

Each request goes to the service that answers its route (`Services <../reference/services.rst#the-services>`__):

.. list-table::
   :header-rows: 1

   * - Request
     - Service
   * - Model calls (``/v1/*``, ``/reef/scenarios/{scenario}/v1/*``) and the inference status
     - inference
   * - Scenarios, reports, training requests, evaluations and recipe runs
     - control
   * - Uploads and data items (``/reef/namespaces/{owner}/*``)
     - data
   * - ``/reef/harness*``
     - harness, or control. Point ``reef-client harness connect --reef`` at control, because it also lists and creates
       scenarios

Tell Reef the addresses that others use, and keep the engine addresses private:

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Set it to
   * - ``harness.inference-url``
     - Unset
     - An inference address that harness clients reach
   * - ``reef.served-url``
     - For the rounds of a recipe, ``reef.recipe-api-url``
     - An inference address that the other services and the sandboxes of the rounds reach. Their requests carry a
       token, so use HTTPS where the network between them is not private
   * - ``reef.recipe-api-url``
     - Unset: Reef refuses the start of a run
     - A control address that the sandboxes of the rounds reach

Restart a service
~~~~~~~~~~~~~~~~~

A service that stops loses no work: its work waits in the queues until a process takes it again. Its open requests
have 20 seconds to end. Then Reef cuts them and stores the record of each cut stream. Give a process 30 seconds between
the stop signal and a kill, for example ``docker stop --time 30``. While it is down:

.. list-table::
   :header-rows: 1

   * - Service
     - While it is down
     - When it comes back
   * - control
     - Inference and queued work go on. New work and data sync wait. After 30 seconds, a data write returns
       ``synced: false`` and a harness import returns 503; both stay queued
     - A standby takes over. A control that starts after a crash, or beside an active one, is a standby: ``reef serve``
       waits for it without a deadline, and reports it. To upgrade, start the new standby before you stop the active one, except for
       `this upgrade <../reference/data-service-rest/overview.rst#upgrade-to-a-counter-for-each-queue>`__
   * - inference
     - Requests in flight end
     - Another replica starts the engines again, local and remote. Poll
       `the startup status <../reference/http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__
       before you send traffic. Restart inference after a reset of the coordination store
   * - training
     - Jobs wait and use no samples. Tinker and Spindle imports return 503 after 60 seconds
     - The next worker continues each job from its checkpoints
   * - evaluation
     - Rollouts wait in the queue
     - With ``evaluation.on-stop: finish``, set ``evaluation.finish-timeout-s`` below the kill deadline of your
       process manager. A forced kill uses up an attempt, and the retry waits until the lease expires

Keep the state
--------------

On one host the defaults work: SQLite and a local Git repository under ``.reef/``. Several hosts must share three
things:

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
     - Task files, job directories, checkpoints and uploaded recipe directories
     - A shared disk under ``storage.agent-record-dir``. Put the path of ``reef.recipe-sources`` on it too

For PostgreSQL, install ``reef-infra[postgres]`` and give the database role the right to create schemas. At the
start, Reef creates the schemas ``reef_records``, ``reef_records_coordination`` and ``reef_data``. The role must also
own the tables in them, because a start can add a column or an index to a table that an earlier Reef made.

With PostgreSQL, an autoscaler can read the open work of each queue from the view
``reef_records_coordination.reef_queue_backlog_v1``. Give its database role the ``USAGE`` right on the schema and the
``SELECT`` right on the view only. For example, the number of evaluation slots that have work now:

.. code:: sql

   SELECT coalesce(sum(ready + held), 0)
   FROM reef_records_coordination.reef_queue_backlog_v1 WHERE queue = 'evaluations';

A queue without open work has no row. The view counts all scenarios, at the database's time:

- ``ready``: items that a worker can take now. An item that was queued again also counts while a later item with the
  same serial key is held, although it must wait for that item. The evaluation items that Reef makes have no serial key.
- ``waiting``: queued items that must wait for a later time or for an earlier item.
- ``held``: items that a worker has.
- ``oldest_ready_age_seconds``: how long the oldest ready item has been available, or null without a ready item.

`Services <../reference/services.rst>`__ lists the queues. The services and the view use the clock of the database
for these times.

The versions can live on a shared disk or on Hugging Face. A shared disk must support file locks, as NFS does; a FUSE
mount of an object store does not. A repository on Hugging Face:

.. code:: yaml

   storage:
     artifact-backend:
       module: reef.plugins.artifact_backend:GitLFSArtifactBackend
       config:
         repository: https://huggingface.co/org/my-versions
         refs: branches-and-tags
         token_env: HF_TOKEN

Every service must reach the task files and the job directories, and the training host must reach the checkpoints.
For another kind of storage, such as an object store, write a plugin: ``storage.artifact-backend``,
``storage.segment-backend`` and ``storage.task-file-backend`` each take a ``package.module:ClassName``.
`Storage settings <../reference/configuration-settings.rst>`__ lists every key.

Isolate the data store
~~~~~~~~~~~~~~~~~~~~~~

The data store holds the data items: records, trajectories, tasks and artifacts. By default, deployments that use one
database share the schema ``reef_data``. To give a deployment its own schema:

.. code:: yaml

   storage:
     data-store: postgres
     data-database-url: ${REEF_DATA_DATABASE_URL}
     data-database-schema: reef_data_acme

Once content is in segments, keep ``storage.segment-backend`` set, or Reef cannot read it.

Record retention
~~~~~~~~~~~~~~~~

``storage.agent-record-retention-max-bytes`` limits the bytes of the record bodies. It does not limit the disk use:
indexes and delayed cleanup take more, and SQLite does not shrink its file. A recipe's
script can no longer read a record that Reef removed. So set a limit that keeps the reports until a round reads them.

A service that embeds Reef can call ``data_store.record_retention.use_segment_archive()`` on every
retention writer before startup. This optional policy applies the limit to inference bodies still in SQL.
The sweep writes excess bodies and conversation nodes to the configured segment store. It verifies each
segment before it clears the inline bytes. Old calls, reports and their links stay readable. Explicit
deletion, restore and purge still apply. This policy does not limit segment or metadata growth.

Use one durable segment backend for all readers and writers. Stop old retention writers before the switch.
If storage fails or no backend is configured, the sweep reports an error and keeps the remaining bytes
until a later sweep succeeds. Reverting to the default policy allows deletion again. Keep the backend
available to read existing segments.

Back up a deployment
~~~~~~~~~~~~~~~~~~~~

Stop all writers, then copy:

- the scenario, data and coordination databases, with any custom schemas;
- the artifact repository with its Git LFS objects, or the storage of your plugin;
- the task files, the segment files and the job directories;
- the training checkpoints, the backend's ``state-dir`` and the harness ``harness.state-dir``;
- the directory of ``reef.recipe-sources``: a run reads its recipe from it in each round.

Working copies and caches can be built again. A Tinker artifact also needs its remote checkpoint and service.
On systems with file locking, the Git LFS cache keeps the two most recent snapshot checkouts and
any still in use. Reading or publishing another snapshot removes older unused checkouts.
Keep the materialized artifact or its local path while using the files, including during engine recovery.
A later read can fetch the snapshot again from the repository. Windows keeps the checkouts.

Upgrade from a Reef that wrote older formats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Back up first. The data store and each scenario database upgrade in one transaction when Reef first opens them.
The upgrade rewrites old names in stored settings and evaluations to the current names. An older Reef then refuses
the data store and a PostgreSQL record schema, so upgrade all services of the deployment together. A data store,
record schema or SQLite scenario database that is newer than this version fails, and Reef changes nothing. Reef also
refuses to start, and changes nothing, when a scenario stores a recipe: remove the recipe with the older Reef first.
To roll back, restore the backup.

The upgrade covers harness item kinds, sample set source keys and scenario settings. Keep
the segment store with the database. A payload can carry its own artifact ID in a segment
or an exported trajectory. The database upgrade leaves these copies alone. Older benchmark
metadata can describe different revisions for each scenario. Replacing it with a hold on
the entire benchmark could add training tasks. Keep those task memberships intact.

This version reads only ``reef-commit/9`` commits and ``reef-scenario/8`` scenario metadata, with no migration. For
older formats, use a new deployment directory or schema, and create the scenarios again. Reef leaves the old data.

A deployment file that named the data store by its class (``module: ...PostgresDataStore`` with ``config``) fails at
startup. Replace that mapping with ``data-store: postgres``, ``data-database-url`` (the old ``database_url``) and
``data-database-schema`` (the old ``schema``). Keep ``data-database-url``: without it, the store uses
``record-database-url``, which is not the database that holds the old items.

A file that named the SQLite store by its class (``module: ...SQLiteDataStore``) kept the items in
``<agent-record-dir>/data-store.sqlite3``; ``data-store: sqlite`` keeps them in
``<agent-record-dir>/data/data-store.sqlite3``. Stop every Reef process of the deployment, create the directory
``data/`` if it does not exist, move the file (with its ``-wal`` and ``-shm`` files, if they exist) into it, and then
start Reef with ``data-store: sqlite``.

Keep the directory of ``reef.recipe-sources``. A run whose source is missing fails, and its scenario still loads. Start
a new run with ``reef recipe run``, which uploads the directory again.

Move to one copy of each token ID
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Earlier versions stored the token IDs of the whole prompt with each recorded call. This version stores each ID of a
conversation once. It refuses a data store that holds recorded calls of an earlier version, also calls without token IDs,
until you convert them:

1. Stop every Reef service of the deployment. An earlier version that still runs can damage the calls.
2. Back up the database of the data store and its segment store together.
3. Run ``reef migrate`` with the configuration and the setting overrides of ``reef serve``, once for the deployment.
   Leave out ``--service``: the command starts no service.
4. Start the services of the new version.

The command converts the calls in small transactions and compares each call with the stored one before it commits. When it
stops early, run it again: it goes on from there, and no service starts before it is done. To roll back, restore both
backups. Training reads the same token IDs before and after.

Check the free disk space first. A converted call that was in a segment moves back into the database until Reef packs it
again, so the database can grow by the text of those calls. The segments on disk stay until the services run.

Afterwards the file or the tables keep their size, and Reef fills the free space. To give the space back, run ``VACUUM`` in SQLite or
``VACUUM FULL data_record_node`` in the schema of the data store in PostgreSQL before you start the services. Reef deletes
the old segments after it starts.

Check for older queue items before the next upgrade
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The release that upgrades the data store still reads older queue items. Before the following release,
update producers to use ``sandbox`` in place of ``environment`` in evaluation rollouts and in training
parameters under ``harbor`` or ``rollout``. Control sets ``previous_job_id`` on harness jobs. Omit
``previous_job`` from new job parameters. Leave stored payloads alone so retries keep their identities.

Each deprecated configuration name gets one release of warnings before Reef can refuse it. Replace each
plugin class reference with the one in its warning. Move ``inference.remote.url`` and ``slot-urls``
to ``inference.remote.components`` in the same order.

Let earlier work finish. A worker drain stops taking new work and the backlog view counts only open items.
Control can keep a finished job until its trainer commits it, and rollouts until the evaluation ends and
``storage.work-retention-s`` elapses (seven days by default). Check what remains after the sweep.

Run this query on the coordination database with read access to ``work_item``. It scans retained payloads
and returns only counts by queue and state. On PostgreSQL (tested on 15 through 18), qualify ``work_item``
with the coordination schema, normally ``reef_records_coordination.work_item``. On SQLite 3.38 or later
with JSON support, open ``<agent-record-dir>/coordination/coordination.sqlite3`` read-only.

.. code:: sql

   WITH retained AS (
       SELECT queue, state, json(payload_json) AS body
       FROM work_item
       WHERE queue IN ('evaluations', 'training_requests', 'jobs', 'training_checks')
   ), messages AS (
       SELECT queue, state, CASE WHEN queue = 'training_checks' THEN body -> 'job' ELSE body END AS item
       FROM retained
   )
   SELECT queue, state, count(*) AS remaining
   FROM messages
   WHERE (queue = 'evaluations' AND item -> 'environment' IS NOT NULL)
      OR (queue <> 'evaluations' AND (
          item -> 'parameters' -> 'harbor' -> 'environment' IS NOT NULL
          OR item -> 'parameters' -> 'rollout' -> 'environment' IS NOT NULL
          OR item -> 'parameters' -> 'previous_job' IS NOT NULL
      ))
   GROUP BY queue, state
   ORDER BY queue, state;

Keep the older readers while any matching rows remain. Check again with submissions paused before
upgrading. An empty result covers these queue keys only. It says nothing about configuration files,
exported data or Slime datasets saved outside the queue.

Train
-----

A recipe that trains weights needs a training backend, and ``training.backend`` selects it. There is no default: without
it, Reef refuses the start of such a recipe. The recipe names its algorithm, and the backend defines the job parameters.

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

Slime trains on your own GPUs. Give it the GPUs that inference does not use:

.. code:: yaml

   inference:
     num-gpus: 4                   # the serving GPUs
   training:
     backend: slime
     options:
       actor-num-gpus-per-node: 4  # the training GPUs, apart from the serving GPUs
       num-gpus-per-node: 8

The deployment file sets only where Slime trains. The job parameters set how a job trains: the batch size, the
optimizer and the loss. The recipe's script gives them, most often from ``config`` of its ``recipe.yml``
(`Set Slime's options <../reference/configuration-training.rst#set-slime-s-options>`__).

Slime trains on a Ray cluster: the one that Reef starts on this host, or yours at ``training.ray-address``. The
scenarios of a deployment take turns on its training GPUs, each in a save root of its own.

Each backend has its own built-in algorithms. Reef refuses a recipe that names an algorithm that the backend does not
have:

.. list-table::
   :header-rows: 1

   * - Algorithm
     - Backend
   * - ``sft``, ``tttd`` (`TTT-Discover <../../recipes/tttd/README.md>`__)
     - Slime, Tinker or Spindle
   * - ``sao``, ``sdft``, ``sdpo``, ``opd``, ``opsd``, ``openclawrl``, ``slime_dataset``
     - Slime
   * - ``group_mean_baseline``
     - Tinker or Spindle

`Evolve a model <evolve-your-model.rst>`__ has the GPU image and the checkpoint settings,
`Training backends <../developer-guide/production-interfaces.rst#training-backend>`__ the base class of your own
backend, and `Training settings <../reference/configuration-settings.rst#training>`__ every key.

Train with Tinker
~~~~~~~~~~~~~~~~~

Tinker trains LoRA adapters on its service, so the Reef host needs no GPU. Set the backend and a state directory
that this deployment alone uses. ``--model`` of ``reef recipe run`` names the model of a new
scenario. Tinker trains a LoRA
of that model:

.. code:: yaml

   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker   # keep it, and use it for this deployment only
       lora-rank: 32

Run the paid smoke test once for each new state directory (`the example <../../tutorials/tinker/README.md>`__). It runs
a recipe directory, so it needs Docker on the host of Reef. The two flags are for Linux: with Docker Desktop, leave
them out. With them, other machines can reach Reef, so the token is random:

.. code:: bash

   uv pip install -e '.[tinker]'
   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token) TINKER_API_KEY="..." REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
   reef serve -c tutorials/tinker/serve.yaml \
     --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

In another terminal, when ``/healthz`` answers:

.. code:: bash

   export REEF_TOKEN=$(cat ~/.reef-token)
   python tutorials/tinker/smoke.py

It trains one step on synthetic rewards, and prints ``Committed one Tinker update``.

A new scenario serves its base model. Each job restores the weights and the optimizer state, and saves at its end. The
job parameter ``save_interval`` also saves at that interval of optimizer steps (`Set the checkpoint cadence
<operate.rst#set-the-checkpoint-cadence>`__). The next job, and a restart, continue from the last save, served or not
(`train-from <operate.rst#train-from-an-artifact>`__ changes this). An artifact references a remote checkpoint, so
keep the account, the project, the service and the checkpoints. Reef never deletes them, and refuses the checkpoints
of another service. An API call with an unknown result can cost credits, or leave a checkpoint that no artifact names.

Tinker's sampler serves each scenario's model by default, with limits. It takes text messages on
``/v1/chat/completions`` only; tools, multimodal content, other routes, several outputs and unknown options get 400.
A stream arrives as one SSE reply when the answer is complete. Without a token limit, the answer can fill the rest
of the context window, or 1024 tokens when the service states no window. A prompt that fills the window gets 400
``context_length_exceeded``. Use one chat template for training and serving: a sample that does not render or fit does
not train.

Serve Tinker adapters on SGLang
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To serve without the sampler's limits, serve the adapters on your own SGLang engine:

.. code:: yaml

   inference:
     backend: sglang
     num-gpus: 2
     max-loaded-adapters: 2        # one for each scenario, plus one for an update
   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker
       lora-rank: 32

Each scenario names its base model, such as ``Qwen/Qwen3-8B``. Reef converts each checkpoint to
a PEFT adapter. Use the same base model, tokenizer and chat template on both sides,
and an SGLang that supports ``lm_head`` adapters. Spindle checkpoints cannot serve this way. Only tests with a stub
engine cover this setup.

Train all parameters on Spindle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To train all parameters without your own GPUs, deploy a `Spindle <https://github.com/modal-projects/spindle>`__
full-parameter engine on Modal for the exact base revision. The deployment's model is the repository of ``base``:
a scenario that names no model trains it.

.. code:: yaml

   training:
     backend: spindle_full
     options:
       state-dir: /var/lib/reef/spindle-full
       base-url: https://<workspace>--spindle-server.modal.run
       base: hf://org/model@0123456789abcdef0123456789abcdef01234567
       release-repo: org/model-releases
       modal-environment: spindle
       learning-rate: 1.0e-6

Each checkpoint exports the weights, the tokenizer and the templates to a new release commit. Spindle serves it by
default, and Reef's engines can load it. An import must match the base, or hold a full-parameter manifest of the same
service; other weights get 400. A scenario that names another model gets 400 too. Use one Spindle engine for each
base. Each job pays for the GPU start and the export.

Serve
-----

Inference serves the current version of each scenario. Choose where the model runs:

.. list-table::
   :header-rows: 1

   * - The model serves on
     - Set
     - Notes
   * - SGLang or vLLM on this host's GPUs
     - ``inference.backend: sglang`` or ``vllm``, ``inference.num-gpus``
     - The default is SGLang. vLLM serves full weights only
   * - A GPU host that you run
     - ``inference.remote.components``
     - See below
   * - Tinker's sampler
     - ``training.backend: tinker``
     - The default with Tinker (`Train with Tinker`_)
   * - An upstream provider
     - ``inference.upstream-url``; each scenario names its model
     - For a deployment without ``training.backend``: Reef records the calls, or evolves a harness
   * - Your own runtime
     - ``inference.serving: package.module:Factory``
     - `Serving runtimes <../developer-guide/production-interfaces.rst#serving-runtime>`__

Serve from a remote GPU host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To serve on a GPU host apart from Reef, install Reef and SGLang on that host and run:

.. code:: bash

   python -m reef.inference.remote --port 8000 --num-gpus 8

``--num-gpus`` is the number of the host's GPUs that Reef's engines may use. A start that needs more GPUs than are free
fails at once. Without it, a start waits until Ray can place its GPUs.

Set ``REEF_REMOTE_CONTROL_TOKEN`` and ``REEF_REMOTE_INFERENCE_TOKEN`` to two different values on both hosts: the
control token can start model code and replace weights. Prefer HTTPS for the ``url`` of each entry of
``inference.remote.components``. One runtime
controls the host, and stopping the runtime stops the engines. When the GPU host sees Reef's files at the same paths,
add ``--shared-filesystem`` and set ``inference.remote.shared-filesystem: true``; a new full-weight version then loads
in place, without an upload.

A new version loads into the running engine. After a restart, poll ``GET /reef/scenarios/{scenario}/inference/status``
until ``state`` is ``ready``. `Inference settings <../reference/configuration-inference.rst>`__ lists the keys of each
row.

Run tasks in sandboxes
----------------------

The evaluation service runs the tasks of each evaluation and the rounds of the recipes in sandboxes. ``sandbox.tasks``
of the deployment file chooses the provider: ``docker`` (the default), ``e2b`` or ``modal``. A task job names the
sandboxes of its own rollouts in its job parameters (`Tasks <recipes/recipe-data.rst#tasks>`__).

Each provider needs its install and its credentials on the evaluation host:

.. list-table::
   :header-rows: 1

   * - Provider
     - Install
     - Credentials
     - Notes
   * - Docker
     - A running Docker daemon
     - None
     - The default of ``sandbox.tasks.provider``
   * - E2B
     - ``reef-infra[e2b]``
     - ``E2B_API_KEY``
     - Starts the task's own image. A deployment on another E2B-compatible service names its subclass of
       ``E2BTrialEnvironment`` in ``REEF_E2B_TRIAL_ENVIRONMENT`` (``module:Class``).
   * - Modal
     - ``reef-infra[modal]``
     - ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``
     - A sandbox lives 24 hours at most

For example, to run the tasks on E2B:

.. code:: yaml

   sandbox:
     tasks:
       provider: e2b

An evaluation can name another provider in ``sandbox``:

.. code:: bash

   curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
     "$REEF_URL/reef/scenarios/demo/evaluations" \
     -d '{"artifact_id": "<artifact_id>", "harness": {"name": "terminus-2"}, "sandbox": "e2b"}'

One evaluation process runs at most ``evaluation.max-sandboxes`` sandboxes at once, 4 by default. Set it to the
provider's quota divided by the number of evaluation processes. When the provider refuses a sandbox for want of
capacity, the process goes on with the sandboxes that it has, or with one, and tries more after 15 seconds to 2 minutes. `Evaluation
<../reference/http-api-evaluation.rst>`__ gives the request in full, and
`Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__ the base class for another provider.

On Docker Engine 28 or later with Compose 2.35, Reef prepares the npm or git agent of a harness once for the Docker host, as an
image named ``reef-shared-agent``, and mounts it read-only into each trial's container. The first trial of an agent
version waits for the build, which pulls a Debian image from Docker Hub and needs about three times the agent's size on
disk. If the build fails, each trial installs the agent itself. An image that you remove is built again.

Run recipe directories
~~~~~~~~~~~~~~~~~~~~~~

``reef recipe run`` uploads a recipe directory to control. For each round, the evaluation service takes the directory
from the store, and runs its scripts with Harbor in a sandbox. The scripts call control back. This needs four things:

.. code:: yaml

   reef:
     tokens:
       - ${REEF_TOKEN}
     recipe-sources:
       module: reef.plugins.recipe_host:DirectorySources
       config:
         path: /mnt/reef/recipe-sources        # on the disk that control and evaluation share
     recipe-api-url: https://reef.example.com  # control, as the sandboxes reach it
     recipe-harbor: harbor                     # the default

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - ``reef.recipe-sources``
     - Unset: Reef refuses an upload and the start of a run
     - Where control keeps the uploaded directories. The evaluation service reads them there, so on several hosts the
       path is on the shared disk
   * - ``reef.recipe-api-url``
     - Unset: Reef refuses the start of a run
     - The ``http`` or ``https`` URL at which a sandbox reaches control. For E2B and Modal, it must be reachable from
       their cloud: use HTTPS. For Docker, see the addresses below
   * - ``reef.recipe-harbor``
     - ``harbor``
     - The Harbor program of the evaluation service: a name on its ``PATH``, or a path. Harbor installs with Reef
   * - ``reef.tokens``
     - Empty: every round fails
     - Reef makes the tokens of each round from the service tokens

With Docker on the same host as Reef, the URL depends on the system:

- **Docker Desktop:** ``http://host.docker.internal:8900``.
- **Linux:** the address of the host on Docker's bridge, usually ``http://172.17.0.1:8900``, with
  ``reef.host: 0.0.0.0``. Other machines can then reach Reef too, so use a random token, for example of
  ``openssl rand -hex 32``.

Set the variables that a recipe names in ``src.secrets`` in the environment of the evaluation service. Docker does not
limit which hosts a script reaches; E2B and Modal do (`Network and secrets
<recipes/recipe-scripts.rst#network-and-secrets>`__).

Reef sets ``HARBOR_TELEMETRY=0`` in the environment of each ``harbor run`` unless that variable is already set, so
Harbor sends no telemetry. To allow Harbor's telemetry, set ``HARBOR_TELEMETRY=1`` in the environment of the
evaluation service.

Run each round in a one-time sandbox
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``sandbox.recipe-rounds``, each round gets a cloud sandbox of its own, and Reef deletes it after the round. Harbor
and Docker run in the sandbox: they build the image of the recipe and run ``src`` and the tests there. The evaluation
host then needs no Docker for the rounds.

#. Install ``reef-infra[e2b]`` on the host of the evaluation service, and set ``E2B_API_KEY`` in its environment.
#. Build the template of the sandboxes from `docker/Dockerfile.recipe-round <../../docker/Dockerfile.recipe-round>`__.
   It holds Docker and the Harbor version that Reef pins. Run this at the root of a Reef checkout of your version:

   .. code:: python

      from e2b import Template

      template = Template().from_dockerfile("docker/Dockerfile.recipe-round")
      Template.build(template, alias="reef-recipe-round", cpu_count=4, memory_mb=4096)

   The template sets the size of each sandbox. It needs at least the ``environment.cpus`` and ``environment.memory_mb``
   of your largest recipe. After an upgrade of Reef that changes the Dockerfile, build the template again.
#. Name the template in the deployment file, and restart Reef:

   .. code:: yaml

      sandbox:
        recipe-rounds:
          provider: e2b
          e2b_template: reef-recipe-round

Each round first checks its sandbox. When the provider does not answer, or the template lacks Docker or Harbor, the
round fails and the run shows the reason. The evaluation service and its other work go on. So run a small recipe after
you change the template.

Control and the evaluation service read the setting, so give both the same file. Control then queues each round for a
worker that has the setting, and no other worker takes it:

- Before you set it, update every process to a Reef version that knows it. Also stop the runs of recipes that such a
  round cannot run, for example one that names ``src.secrets``: their next round would fail with the reason. The other
  runs go on.
- After you remove it, a round that is already in the queue waits for a worker that has it. Stop its run, and start the
  run again.

.. list-table::
   :header-rows: 1

   * - Subject
     - What happens
   * - What goes in
     - The recipe directory, the files of ``carry``, the round's ``round.json``, and the two tokens of the round
   * - Calls to Reef
     - The evaluation service carries them. It takes only the round routes and the model routes of the round's
       scenario. So ``reef.recipe-api-url`` and ``reef.served-url`` can be addresses that only the evaluation service
       reaches, such as ``http://127.0.0.1:8900``. The scripts reach no other port of the sandbox
   * - Network, during the build
     - Open, so that the ``Dockerfile`` can install packages. No script runs yet, and no token is in the sandbox
   * - Network, during the scripts
     - The hosts of ``src.egress``; without them, no internet. ``src`` and the tests share the sandbox, so the tests
       reach these hosts too. E2B finds a host name on the ports 80 and 443 only: for another port, name an IPv4 address
       or range
   * - What comes back
     - Harbor's result, the output of the scripts and the files of ``carry``: at most 256 MiB and 20,000 files
   * - ``src.secrets``
     - Refused: a run of a recipe that names a secret does not start. Name a model outside Reef in
       ``inference.models``

Each round starts Docker and builds the image of the recipe again, without the layers of an earlier round. This must
fit in 15 minutes, beside the timeouts of the two scripts. The whole round, with the files that come back, ends at most
5 minutes after that time; the deletion of the sandbox can take 30 seconds more. Install large packages in a base image,
and name it in the ``FROM`` line of ``environment/Dockerfile``.

A process deletes the sandboxes that an earlier process of the same host and the same ``storage.artifact-work-dir``
left. So give each evaluation process its own directory. The provider's timeout ends every other sandbox.

Secure and observe
------------------

Set ``reef.tokens`` before Reef listens on a public address. Every service token opens every route. A holder of the
token can also run code: a recipe runs its scripts in a sandbox, and reads the secrets that it names from the
evaluation service. So give the token to nobody who must not do that. Give a client a client token (`Give a client a
token`_). For permissions per user, put a gateway in front of Reef.

Reef serves HTTP, so put a proxy that ends TLS in front of it. ``reef.console-origins`` lists the browser origins that
may call Reef.

To change a token, use two tokens for a time. Each process reads ``reef.tokens`` once, at start:

#. Add the new token to ``reef.tokens``, and restart every process.
#. Move the clients to the new token.
#. Remove the old token, and restart every process.

Reef derives the tokens of its evaluations and of recipe rounds from the first service token in sorted order. While
the processes hold different lists, one can refuse a derived token of another. A round or a rollout that runs during
the change can then fail. A client token ends when you remove the service token that signed it.

To watch a deployment, read ``GET /reef/status`` on control: it gives the state of each scenario. Each process writes
``<reef.run-dir>/<process>.log``. ``observability.wandb`` sends metrics to Weights & Biases (``reef-infra[wandb]``),
and ``observability.tracing`` sends the records as OpenTelemetry traces, message content included
(``reef-infra[opentelemetry]``). `Observability <../reference/configuration-observability.rst>`__ lists the keys.

Give a client a token
~~~~~~~~~~~~~~~~~~~~~

An agent or an application calls the model and sends reports. For that it needs one scenario, not the service token.
Make it a client token:

.. code:: bash

   export REEF_CLIENT_TOKEN=$(REEF_TOKEN="$CLIENT_SIGNING_TOKEN" reef token create demo --expires-in 30d)

The client uses it as its Reef token, for example ``ReefClient(url, token=...)``. `Client tokens
<../reference/http-api.rst#client-tokens>`__ lists what it opens. It reads every record of its scenario, so clients that
must not read each other's calls need separate scenarios.

Reef does not store client tokens, so it cannot end a single one. A token ends when it expires, or when you remove the
service token that signed it. Therefore, keep a second service token in ``reef.tokens`` that only signs client tokens,
as ``CLIENT_SIGNING_TOKEN`` in the example. To end all client tokens, replace that one and restart every process. The
service token of your own tools stays.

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
#. For recipe directories: a sandbox reaches ``reef.recipe-api-url``, and control and evaluation share the directory of
   ``reef.recipe-sources``.
#. Each process answers ``/healthz``, and ``GET /reef/status`` shows no ``error``.
#. A test scenario went through the whole loop (`Use Reef <use-reef.rst>`__, steps 2 to 5).
#. You stopped the writers and copied the state once (`Back up a deployment`_).

`Operate a deployment <operate.rst>`__ says how to choose what serves, train from a version, recover after a restart
and troubleshoot.
