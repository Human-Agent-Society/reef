Services
========

A Reef deployment runs seven services. ``reef serve`` runs all of them in one process, and ``reef serve --service NAME`` runs one (`Split the services <../user-guide/production.rst#split-the-services>`__). A service asks another for work by adding an item to a queue. The other service runs the item and stores a result. Services use SQL directly by default. Split deployments can try the `internal domain APIs <data-service-rest/overview.rst#running-the-domain-apis>`__ on the data service.

.. figure:: ../assets/services-light.svg
   :alt: The seven services around the shared store and the queues between them. Clients call inference, which forwards each call to the engine and appends its record. Control runs the trainers, commits versions and adds the work of the other services to their queues. Samples, training and evaluation take work from their queues. Data and harness answer their routes and ask control to commit.

``reef serve`` also starts processes that are not services: a local inference engine, the processes of a training backend, and the generator of a ``generator`` section. They have no contract here.

This page is generated from ``reef/deploy/server/service_contracts.py`` and ``reef/core/work/catalog.py`` (``python .github/scripts/check_service_reference.py --write``). Each queue's messages are typed in the code (``reef.core.messages``), so a producer and a reader of a queue use the same fields.

.. list-table::
   :header-rows: 1
   :widths: 14 46 20 20

   * - Service
     - What it does
     - Takes work from
     - Adds work to
   * - `control`_
     - Owns the scenarios: it accepts records and reports, runs the trainers, commits new versions, decides which version serves, and queues work for the other services. Each trainer reads the new records, groups them into record sets, and turns the samples of the sets into training jobs.
     - `samples`_, `training_requests`_, `data_sync`_, `harness_sync`_, `scenario_deletes`_
     - `serving`_, `samples`_, `training_requests`_, `jobs`_, `training_checks`_, `evaluations`_, `data`_, `recipe_rounds`_, `scenario_deletes`_
   * - `inference`_
     - Starts the engines for the versions that each scenario serves, answers model requests, and appends a record for each request.
     - `serving`_, `inference-owner`_
     - `serving`_, `inference-owner`_
   * - `samples`_
     - Makes the samples of the record sets that control formed, with the samples class that control names, and runs the task generation rounds of a generated-task trainer. It keeps nothing between items. In a process that also runs control, control makes the samples of a class that calls no model itself.
     - `samples`_
     - `samples`_
   * - `training`_
     - Runs training jobs and the checks before them on the training backend, and saves checkpoints.
     - `jobs`_, `training_checks`_
     - none
   * - `evaluation`_
     - Runs the evaluation rollouts of candidate versions in sandboxes and scores them. It asks inference to serve each candidate.
     - `evaluations`_, `recipe_rounds`_
     - `serving`_
   * - `data`_
     - Stores the data items of each user: uploads, imports and exports, sets and collections. It also answers the read routes of each scenario.
     - `data`_
     - `data`_, `data_sync`_
   * - `harness`_
     - Answers the harness client: it gives the current harness tree and queues the trees that clients send back.
     - none
     - `harness_sync`_

The services
------------

control
~~~~~~~

Owns the scenarios: it accepts records and reports, runs the trainers, commits new versions, decides which version serves, and queues work for the other services. Each trainer reads the new records, groups them into record sets, and turns the samples of the sets into training jobs.

- **HTTP:** The Reef API: scenarios, records and reports, training requests, artifacts, evaluations and status (HTTP API reference), and the harness routes. In one process with other services, it also answers their routes.
- **Takes work from:** `samples`_, `training_requests`_, `data_sync`_, `harness_sync`_, `scenario_deletes`_
- **Adds work to:** `serving`_, `samples`_, `training_requests`_, `jobs`_, `training_checks`_, `evaluations`_, `data`_, `recipe_rounds`_, `scenario_deletes`_
- **Stores:**

  - scenario storage: records, commits and settings
  - task stores: writes a generated-task trainer's results; its recipe code reads them through the data service when the deployment sets data.url
  - data store: samples and training job data
  - artifact repository: commits and activation
  - coordination store: served models, the control lease and the work queues

- **What a recipe adds:** The report type (``Recipe.report``), the samples class's choices of which records form a set (``Recipe.samples``), when a generated-task recipe runs a task generation round, and the class that makes the data of a job (``Recipe.jobs``). The scenario's activation rule, from its recipe, decides whether a new version serves.
- **Control lease:** Needs the control lease. Standbys wait for it; an instance that loses it stops.
- **Scaling:** One active instance and any number of standbys. A standby takes over within 10 seconds after a normal stop, and after a crash when the 30-second control lease runs out.

inference
~~~~~~~~~

Starts the engines for the versions that each scenario serves, answers model requests, and appends a record for each request.

- **HTTP:** The model routes: ``/v1/*``, ``/reef/scenarios/{scenario}/v1/*`` and the artifact and evaluation model routes (Inference API), and the inference status and target of each scenario.
- **Takes work from:** `serving`_, `inference-owner`_
- **Adds work to:** `serving`_, `inference-owner`_
- **Stores:**

  - coordination store: reads served models; the engine owner writes them
  - scenario storage: appends records, and reads whether the round of a recipe script's model call is open
  - artifact repository: stages snapshots in ``storage.artifact-cache-dir``

- **What a recipe adds:** The artifact components (``reef.control.scenario.live_objects.scenario_components``): what a version holds and how to load it.
- **Control lease:** No control lease. One replica holds the ``inference-owner`` item and starts the engines.
- **Scaling:** Any number of replicas answer requests. One of them owns the engines; when it stops, another replica takes the ``inference-owner`` item and starts the engines of each scenario again.

samples
~~~~~~~

Makes the samples of the record sets that control formed, with the samples class that control names, and runs the task generation rounds of a generated-task trainer. It keeps nothing between items. In a process that also runs control, control makes the samples of a class that calls no model itself.

- **HTTP:** None besides ``GET /healthz``.
- **Takes work from:** `samples`_
- **Adds work to:** `samples`_
- **Stores:**

  - scenario storage: reads the records and the task stores of each item's scenario
  - task store: a round writes the candidates and publishes the tasks that it generated
  - data store: reads the records that a scenario uses from other scenarios

- **What a recipe adds:** The samples class (``Recipe.samples``): its ``make_samples``, a judge that it calls there, and the task generator of a generated-task recipe. The class and the generator must be importable in the process.
- **Control lease:** No control lease.
- **Scaling:** Any number of replicas. They share the ``make_samples`` and ``generate_tasks`` items; the ``generate_tasks`` items of one trainer run one at a time.

training
~~~~~~~~

Runs training jobs and the checks before them on the training backend, and saves checkpoints.

- **HTTP:** None besides ``GET /healthz``.
- **Takes work from:** `jobs`_, `training_checks`_
- **Adds work to:** none
- **Stores:**

  - data store: reads the data of each job
  - task files: the tasks of task jobs
  - artifact repository: reads the start snapshot and writes checkpoint files

- **What a recipe adds:** The algorithm that trains each job (``WeightTrainingRecipe.algorithm``), or, for harness evolution, the method (``HarnessEvolutionRecipe.algorithm``), the publication policy (``HarnessEvolutionRecipe.evaluation``), the task scorer and the task collector.
- **Control lease:** No control lease.
- **Scaling:** ``training.max-jobs`` jobs at once for each training component in each process. When a worker stops, the next one continues the job from its checkpoints.

evaluation
~~~~~~~~~~

Runs the evaluation rollouts of candidate versions in sandboxes and scores them. It asks inference to serve each candidate.

- **HTTP:** None besides ``GET /healthz``.
- **Takes work from:** `evaluations`_, `recipe_rounds`_
- **Adds work to:** `serving`_
- **Stores:**

  - scenario storage: reads the scenario of each rollout
  - data store: writes evaluation calls and trajectories
  - artifact repository: reads task files

- **What a recipe adds:** Nothing. The deployment selects the trial observer and the task template builder.
- **Control lease:** No control lease.
- **Scaling:** ``evaluation.max-sandboxes`` rollouts at once in each process. ``evaluation.on-stop`` says whether a stopping worker gives its rollouts back or lets them finish.

data
~~~~

Stores the data items of each user: uploads, imports and exports, sets and collections. It also answers the read routes of each scenario.

- **HTTP:** The data routes ``/reef/namespaces/{owner}/*`` (Data API), artifact files, the scenario read routes and the recipe snapshot and command queue. Split services use the optional REST APIs under ``/internal/v1``.
- **Takes work from:** `data`_
- **Adds work to:** `data`_, `data_sync`_
- **Stores:**

  - data store: items, sets and collections
  - scenario storage: reads, and copies records
  - artifact repository: reads artifact files

- **What a recipe adds:** Nothing.
- **Control lease:** No control lease. Queuing a recipe command does not wait for Control. Data writes that sync a scenario wait up to 30 seconds for Control.
- **Scaling:** Any number of replicas.

harness
~~~~~~~

Answers the harness client: it gives the current harness tree and queues the trees that clients send back.

- **HTTP:** The harness routes ``/reef/harness*`` (Harness API).
- **Takes work from:** none
- **Adds work to:** `harness_sync`_
- **Stores:**

  - scenario storage and artifact repository: reads commits and artifacts

- **What a recipe adds:** Whether the scenario's recipe trains a harness: the service answers a scenario whose recipe trains none with 404. The deployment's ``harness`` section selects the adapter.
- **Control lease:** No control lease. An import waits up to 30 seconds for control to commit it.
- **Scaling:** Any number of replicas.

Work queues
-----------

Each queue has kinds of items. A kind written as ``name:{placeholder}`` is a family of kinds, one for each value. An item's payload is what its producer asks for, and its result is what the worker stores when it finishes.

``serving``
~~~~~~~~~~~

The serving work of the inference owner. Control adds a serve item for each new selection of a scenario, with the serial key serving:<scenario>, so that the work of one scenario runs in order. The inference owner adds a stop_serving item for each due stop, with the scenario 'serving' and the serial key 'serving', so that the stops run one at a time. When it takes over, it adds a copy of each finished serve item. Control adds one serve_artifact item per dedicated evaluation before admitting rollouts. Other rollouts request their own starts. The serial key is serve_evaluation:<scenario>:<evaluation_id> when dedicated_evaluation is true in the serving config. Shared starts use serve_artifact:<scenario>:<artifact_id>.

- **Added by:** `control`_, `inference`_, `evaluation`_
- **Run by:** `inference`_

``serve`` items
^^^^^^^^^^^^^^^

Serve a scenario's selected artifact and the artifacts beside it, and publish their routes; an empty payload withdraws the scenario's routes at once.

**Payload**

.. container:: config

   ``artifact_id`` : string
       the non-empty ID of the artifact that the scenario's model name ``active`` serves.
   ``selection`` : object
       the artifact selection that loads ``artifact_id``: each component name mapped to an artifact ID (a string).
   ``aliases`` : list of string
       more non-empty model names that serve ``artifact_id``; can be empty.
   ``beside`` : object
       each artifact that the scenario serves at its own route, under its ID as model name. It maps the artifact ID to an object with ``selection`` (component name to artifact ID) and ``component`` (string); can be empty.
   ``serving_config`` : object
       the serving fields of the served component; ``{}`` when the scenario sets none.
   ``redeploy`` : integer
       left out unless a person asked to deploy the engines again; then a number that makes the request new, so that the engines start again for the same selection.
   ``model`` : string
       the non-empty model that the scenario named when it was created. Left out for a scenario that uses the deployment's model.

**Result**

.. container:: config

   ``<model name>`` : object, a ``ServedArtifact``
       the route of one non-empty model name (``active``, an alias, or the ID of an artifact served beside): exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty strings).

**Progress entry**

.. container:: config

   ``startup`` : object
       the report. Its keys are ``artifact_id`` (string), the non-empty ID of the artifact that starts, the selected one or one served beside it; ``phase`` (string), ``"prepare"``, ``"start"`` or ``"load"`` (``PHASES``); ``detail`` (string or null), a short note of what the phase does now, such as "Quantizing to NVFP4"; ``estimate_seconds`` (number or null), a finite guess of the seconds until the engine is warm; and ``at`` (number), the finite time of the report, in seconds since the epoch. A missing ``detail`` or ``estimate_seconds`` reads as null.

``stop_serving`` items
^^^^^^^^^^^^^^^^^^^^^^

Stop serving an artifact whose scheduled stop is due, when no route uses its engine any more.

**Payload**

.. container:: config

   ``served`` : object, a ``ServedArtifact``
       the served artifact to stop, with exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty strings).
   ``stop_after`` : number
       the finite time in seconds since the epoch from which the stop is due.

**Result**: an empty object, ``{}``.

``serve_artifact`` items
^^^^^^^^^^^^^^^^^^^^^^^^

Serve one artifact with no route, such as an evaluation candidate, and give the address that reaches it.

**Payload**

.. container:: config

   ``selection`` : object
       the artifact selection that loads the artifact: each component name mapped to an artifact ID (a string).
   ``component`` : string
       the non-empty name of the component of the selection to serve.
   ``serving_config`` : object
       the serving fields at admission. An empty object selects deployment defaults. Older items omit it and use the current serving request.
   ``evaluation_id`` : string
       the non-empty ID of the evaluation. Older items omit it.
   ``rollout_seed`` : object
       the first planned ``EvaluationRollout``, only when control prepares a dedicated evaluation. Control uses it to admit the first tasks once inference finishes this item.

**Result**

.. container:: config

   ``served`` : object, a ``ServedArtifact``, or null
       the route of the started artifact, with exactly the keys ``artifact_id``, ``url`` and ``model_name`` (non-empty strings); null for a runtime with no address that another process can call. The key must be present.

Metadata keys:

- ``automatic_retries``: On a serve item that control made to retry a failed request of the same payload: the number of such retries in a row, an integer from 1; no key means 0. Control reads it to compute the next retry delay.
- ``recovery``: On a serve item that the inference owner added again after it took over: true. The startup status shows such an item as starting, not pending.

``inference-owner``
~~~~~~~~~~~~~~~~~~~

The ownership of the inference runtime. Each inference worker asks for the one item, with the scenario 'inference' and the serial key inference-owner. The worker that takes it owns the runtime while it renews the item's work lease.

- **Added by:** `inference`_
- **Run by:** `inference`_

``inference-owner`` items
^^^^^^^^^^^^^^^^^^^^^^^^^

Hold the inference runtime: only the inference worker that holds this item starts and stops engines.

**Payload**: an empty object, ``{}``.

**Result**: an empty object, ``{}``.

``samples``
~~~~~~~~~~~

The record selections of each trainer, one at a time per trainer, each of which turns new records into samples; the samples of record sets that control formed; and the jobs of a trainer's task generation rounds, one at a time per trainer.

- **Added by:** `control`_, `samples`_
- **Run by:** `control`_, `samples`_

``record_selection`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^

Make samples of the records that one trainer has not used yet, and store them as data items of the scenario.

**Payload**

.. container:: config

   ``scenario`` : string
       the non-empty name of the item's scenario. It is written but not read: readers use the item's scenario, and the key stays so that the stored JSON does not change.
   ``component`` : string
       the non-empty name of the trainer's component.

**Result**

.. container:: config

   ``changed`` : boolean
       whether the selection gave the trainer something new to build a job from: a new stored sample or a new training request. It is true when ``samples_created`` is more than 0.
   ``background`` : boolean
       whether background work of the stages still runs, so that the samples service looks again later.
   ``records_read`` : integer or null
       the records that the attempt replayed, ignored records included, from 0; null when unavailable.
   ``samples_created`` : integer or null
       the samples that the attempt inserted, from 0; null when unavailable.
   ``due_in_seconds`` : number or null
       the seconds, finite and from 0, until a set that waits for time alone is due, such as a trajectory at the end of its idle time; null when no set waits for time.
   ``record_sequences`` : list of integer or null
       ``[first, last]``, the first and last data sequence of the scenario's own records that the attempt read, with ``1 <= first <= last``; null when it read none of them.

``make_samples`` items
^^^^^^^^^^^^^^^^^^^^^^

Make the samples of record sets that control formed, with the samples class that the item names.

**Payload**

.. container:: config

   ``component`` : string
       the non-empty name of the trainer's component.
   ``trainer`` : string
       the trainer's key in its scenario: empty for a scenario with one trainer, else ``component``. The samples class reads the task stores and the samples of that trainer.
   ``samples`` : string
       the samples class, as ``package.module:ClassName``.
   ``samples_config`` : object
       the config that the class parses in ``Samples.from_config``.
   ``report_type`` : string or null
       the recipe's report type, as ``package.module:ClassName``; null for a recipe without one.
   ``sets`` : list of object
       one or more ``SetToMake`` with distinct set IDs.
   ``source`` : string or null, optional
       the digest of the recipe source that ``samples`` is a class of (``reef.control.recipe.sources``); null or absent for an installed class. Only a sample worker builds such a class (``SampleMaker``).

**Result**

.. container:: config

   ``sets`` : list of object
       one ``MadeSet`` for each set of the item's ``SampleWork``, in the same order.

``generate_tasks`` items
^^^^^^^^^^^^^^^^^^^^^^^^

Run one job of a trainer's task generation rounds: a generation, or a delivery of results to the generator.

**Payload**

.. container:: config

   ``component`` : string
       the non-empty name of the trainer's component.
   ``trainer`` : string
       the trainer's key in its scenario: empty for a scenario with one trainer, else ``component``. The job uses the trainer's task store.
   ``samples`` : string
       the samples class, a ``GeneratedTaskSamples``, as ``package.module:ClassName``.
   ``samples_config`` : object
       the config that the class parses in ``Samples.from_config``.
   ``report_type`` : string or null
       the recipe's report type, as ``package.module:ClassName``; null for a recipe without one.
   ``generation`` : integer or null
       the non-negative number of the generation to run; null for a job that only sends the generator the results that it has not received.
   ``source_record_ids`` : list of string
       the distinct IDs of the round's source records, in the order that the generator gets them; empty for a delivery, and for a generation without sources.
   ``generation_settings`` : object or null
       the settings of the recipe's generation runner (``GenerationSettings``). The service builds the runner from them and builds no samples class. Null, or no key, in an item of an older control, which the service runs with the samples class.

**Result**

.. container:: config

   ``generation`` : integer or null
       the generation of the item's ``TaskWork``; null for a delivery.
   ``is_complete`` : boolean
       whether the generation is complete in the task store; true for a delivery.
   ``error`` : string
       empty, or the failure: of the generation's last attempt for an incomplete generation, why a complete generation ended after its failed attempts, or a delivery to the generator that failed.

Metadata keys:

- ``trigger:<name>``: A number: when the trigger <name> (one of TRIGGERS) first asked for the selection, in seconds since the epoch. The sample processing pages list them, and the samples service drops a deleted scenario when the trigger delete asked.
- ``progress``: A SelectionProgress: the counts so far of the attempt that runs. The sample processing pages show the counts of the current attempt.
- ``background_poll_seconds``: A number: the seconds that the selection waited before it looked again at background work. The samples worker doubles it for the next look while nothing changes.

``training_requests``
~~~~~~~~~~~~~~~~~~~~~

The training requests that wait for a commit, in the order they came, one serial key per scenario.

- **Added by:** `control`_
- **Run by:** `control`_

``training_request:{scenario}`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Train once on what the person asked for; the item ID is the request ID, and the item waits until a training commit consumes the request.

**Payload**

.. container:: config

   ``text`` : string
       what the person asks the training to change; not blank, at most 4000 characters.
   ``session`` : string
       the session that the request came from; can be empty. With ``artifact_id`` it names the request's source; it does not select an inference batch.
   ``artifact_id`` : string
       the artifact that the person used when they asked; can be empty.
   ``requires`` : list of object
       what the change needs from the person's machine: at most ``MAX_REQUIRES`` ``{name, kind, check?, prompt?}`` items (``reef.protocol.training.requirements.parse_requires``). A missing or null list reads as an empty list.
   ``client`` : object
       the requesting client's report of its machine (``parse_client``): ``platform``, ``arch`` and ``release`` (strings) and ``commands`` (an object of booleans). Left out when empty. A reader keeps only the entries that fit this shape.
   ``parameters`` : object
       the parameters of the request's training job, merged into the recipe's; at most ``MAX_PARAMETERS_BYTES`` bytes of JSON. Left out when empty; missing reads as ``{}``.
   ``samples`` : list of string
       the distinct non-empty IDs of the samples that the request's job trains; not empty when present. Left out when empty; missing reads as none.
   ``sources`` : list of object
       control's snapshot. Each entry gives the source ``kind`` (set or benchmark), its ``name``, optional set ``scenario`` and ``repeat`` (``TrainingSource``, left out when 1) and non-empty ``positions`` (distinct zero-based indices in ``samples``). ``positions`` holds only the members that train, so a source with a ``repeat`` below 1 lists that share. Sources can overlap. Missing on old requests.
   ``extra_positions`` : list of integer
       the distinct zero-based indices in ``samples`` of the members that train one time more than the integer part of their source's ``repeat``. Left out when empty.
   ``train_from`` : string
       the non-empty ID of the artifact that the request's job starts from. Left out when null; when it is missing, the job starts from the scenario's training start.
   ``isolated`` : boolean
       true for a recipe's candidate job. Requires ``train_from``. Its checkpoints never activate automatically. Left out when false, the default.

**Result**

.. container:: config

   ``consumed`` : boolean
       always true. No code reads it; the item's state ``finished`` says the same.

Metadata keys:

- ``failure``: A string: what the failed step of the request said, or REQUEST_CANCELLED_ERROR when a client cancelled it. Control writes it; the trainers then consume the request with a skip row and no job, and a job of the request that control submits later is cancelled.

``jobs``
~~~~~~~~

The training jobs that control's trainers submit and the training service runs, one component's jobs to its worker.

- **Added by:** `control`_
- **Run by:** `training`_

``training_job:{component}`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run one training job on the named training component, and record each checkpoint that it stores.

**Payload**

.. container:: config

   ``backend`` : string
       the non-empty name of the training component that runs the job; the item's kind names it too.
   ``start`` : string
       the non-empty start of the job: a start that the component made, or the name of a snapshot of the scenario (``SnapshotStart.to_text``). The training service replaces a snapshot name by the component's own start before the component reads the job.
   ``data`` : object
       the job data directory in the data store (``JobDataRef.to_dict``), with the keys ``data_id``, ``uri`` and ``key`` (non-empty strings), ``sample_count`` (integer from 0) and ``kind`` (``"trajectory"``, ``"task"``, or null for data without samples). Each of these keys must be present.
   ``parameters`` : object
       the job's training parameters.
   ``sources`` : list of object
       the request's selectors (kind, name and scenario when applicable) with a positive ``count`` each. Absent for automatic jobs, old jobs and requests with no samples.
   ``request`` : object, a ``JobRequestSummary``, or null
       the training request that the job trains; null for a job that the training mode ``auto`` made without a request, and in a job check. Missing reads as null.
   ``component`` : string or null
       the non-empty name of the scenario component that the job trains. Missing reads as null.
   ``previous_job_id`` : string or null
       the non-empty ID of the last job whose end the trainer committed. Missing reads as null.
   ``train_from_artifact_id`` : string or null
       the non-empty ID of the artifact that the start came from. Missing reads as null.
   ``model`` : string or null
       the non-empty model that the scenario names, or null for the deployment's. Missing reads as null.

**Result**

.. container:: config

   ``state`` : string
       always ``"finished"``.
   ``metrics`` : object
       the training metrics that the component reported for the whole job. Missing or null reads as ``{}``.

**Progress entry**

.. container:: config

   ``step`` : integer
       the step of the job that saved the checkpoint, from 0.
   ``path`` : string
       the non-empty path of the checkpoint in the training service; only the component reads it.
   ``content`` : string
       the non-empty name of the stored content that holds the checkpoint's files in the artifact store of the job's scenario.
   ``metrics`` : object
       the training metrics that the component reported for the checkpoint.
   ``changed_parts`` : list of string
       the parts of the artifact that the checkpoint changed (``TrainingComponent.changed_parts``), sorted, each non-empty.

Metadata keys:

- ``stored_content``: A list of strings: the names of the content that the training worker stored, or was about to store, for the job's checkpoints. The worker and control's sweep of ended jobs read it.
- ``progress``: An object or null: what the training component reports about the running job (TrainingComponent.job_progress). The training worker writes it; control reads it as the progress of the running harness step.
- ``experiment``: An object {tracker, project, entity, run_id, url}: the experiment run that records the job. Control writes it when its tracker records a commit of the job; the job listing reads it.
- ``failed_metrics``: An object: the metrics that the training component reported for a failed job, since a failed item has no result. Control reads them with the job's status.

``training_checks``
~~~~~~~~~~~~~~~~~~~

The questions that only a training component can answer, which control asks the training service.

- **Added by:** `control`_
- **Run by:** `training`_

``training_check:{component}`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Ask the named training component whether it can train a job or read an artifact, or have it archive what it keeps for a deleted scenario.

**Payload**

.. container:: config

   ``check`` : string
       ``"job"``, ``"artifact"`` or ``"archive"``.
   ``job_id`` : string
       only when ``check`` is ``"job"``; see ``JobCheckPayload``.
   ``job`` : object, a ``JobPayload``
       only when ``check`` is ``"job"``; see ``JobCheckPayload``.
   ``names`` : object
       only when ``check`` is ``"artifact"``; see ``ArtifactCheckPayload``.

**Result**

.. container:: config

   ``refusal`` : string or null
       the message of the ``ValueError`` with which the component refused; null when it accepted. An archive always answers null. Missing reads as null.

Metadata keys:

- ``asked_at``: A number: the time in seconds when control last asked for the answer. The check worker drops a job or artifact check that control did not ask for within UNASKED_CHECK_SECONDS.
- ``answer_read``: A boolean: true once control read the answer, so that a later submit of the job asks again.

``evaluations``
~~~~~~~~~~~~~~~

The rollouts of the artifact evaluations that control accepted, and on e2b the template builds of their tasks.

- **Added by:** `control`_
- **Run by:** `evaluation`_

``evaluation_rollout`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run one rollout of an evaluation: run one task once with the candidate's model and the evaluation's harness, and store its score.

**Payload**

.. container:: config

   ``scenario`` : string
       the non-empty name of the scenario of the evaluation.
   ``evaluation_id`` : string
       the non-empty ID of the evaluation.
   ``artifact_id`` : string or null
       the non-empty ID of the candidate artifact that the rollout evaluates.
   ``component`` : string or null
       the non-empty name of the component of the scenario's artifacts that the candidate is.
   ``task_index`` : integer
       the position of the task in the evaluation's task list, from 0.
   ``task_name`` : string
       the non-empty name of the task.
   ``repeat`` : integer
       the number of this rollout among the rollouts of its task, from 0; 0 in a template item.
   ``model`` : object or null
       the model that inference serves for the candidate (``PolicyModel``): ``name`` (non-empty string) and ``adapter`` (a non-empty string, the location of a LoRA adapter, or null).
   ``agent`` : object or null
       the Harbor agent configuration; null when ``tree`` is the harness.
   ``sandbox`` : string
       the non-empty Harbor environment type of the task's sandbox, such as ``docker`` or ``e2b``. A rollout that an older Reef queued holds it as ``environment``.
   ``selection`` : object
       the artifact selection that serves the candidate: each component name mapped to an artifact ID (a string).
   ``tree`` : object or null
       the harness tree (``TreeHarnessSpec``); null when ``agent`` is the harness. Its keys are ``adapter`` and ``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of variable name to text, left out when empty; missing reads as ``{}``).
   ``log_probs`` : boolean
       whether the model calls ask for log probabilities. Missing reads as false.
   ``owner`` : string or null
       for task templates and Harbor packages, the owner that the scenario record stored at admission. Null when absent or not needed. Older package work can omit it.
   ``requires_prepared_templates`` : boolean
       whether the rollout runs a trial only from its task's prepared templates; true only on ``e2b``. Missing reads as false.
   ``serving_config`` : object
       the serving fields at admission. An empty object selects deployment defaults. Older items omit it and use the current serving request.
   ``served`` : object
       for a rollout of a harness artifact, or of the model that the scenario serves, the route of the model that the scenario served at admission (``ServedArtifact``): ``artifact_id``, ``url`` and ``model_name``, three non-empty strings. The agent's calls go to it, and no candidate starts. Left out for a rollout of a model artifact.
   ``task_digest`` : string
       the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work that pins no task files.

**Result**

.. container:: config

   ``score`` : number or string
       the rollout's score, a finite number, or ``"failed"`` when the rollout ran and gave no score (``RolloutScore``).
   ``rewards`` : object or null
       the rewards of the task's verifier (``verifier_rewards``), reward name to number, at most ``MAX_VERIFIER_REWARDS``; null when the verifier wrote none. A reader checks that it is an object, but not its values: nothing scores with them. Missing reads as null.
   ``error`` : string or null
       why a ``"failed"`` score has no value; null for a scored rollout. Missing reads as null.
   ``trial_exception`` : string or null
       the class name of the error that ended the trial, as Harbor recorded it, such as ``AgentTimeoutError`` for a scored rollout whose agent ran out of the task's time; null for a trial with no error and for a trial with no result file. Missing reads as null.
   ``truncated_calls`` : integer or null
       the agent calls of the attempt whose reply a token limit cut short (``TRUNCATED_FINISH_REASONS``), among the calls of the attempt that the worker gave to the store: those that the attempt's ``agent_calls`` counts. Missing reads as null: the result is older than these two keys, so how its trial ended is unknown, and its null ``trial_exception`` does not mean "no error".
   ``extra_instructions`` : list of strings
       the texts that the rollout added after the task's instruction, in the order the agent received them (``TaskRollout.extra_instructions``). Present only when the rollout added one. Missing reads as an empty list.

``evaluation_task_template`` items
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Build the e2b sandbox templates of one task of an evaluation before its rollouts run; the payload is the task's first rollout.

**Payload**

.. container:: config

   ``scenario`` : string
       the non-empty name of the scenario of the evaluation.
   ``evaluation_id`` : string
       the non-empty ID of the evaluation.
   ``artifact_id`` : string or null
       the non-empty ID of the candidate artifact that the rollout evaluates.
   ``component`` : string or null
       the non-empty name of the component of the scenario's artifacts that the candidate is.
   ``task_index`` : integer
       the position of the task in the evaluation's task list, from 0.
   ``task_name`` : string
       the non-empty name of the task.
   ``repeat`` : integer
       the number of this rollout among the rollouts of its task, from 0; 0 in a template item.
   ``model`` : object or null
       the model that inference serves for the candidate (``PolicyModel``): ``name`` (non-empty string) and ``adapter`` (a non-empty string, the location of a LoRA adapter, or null).
   ``agent`` : object or null
       the Harbor agent configuration; null when ``tree`` is the harness.
   ``sandbox`` : string
       the non-empty Harbor environment type of the task's sandbox, such as ``docker`` or ``e2b``. A rollout that an older Reef queued holds it as ``environment``.
   ``selection`` : object
       the artifact selection that serves the candidate: each component name mapped to an artifact ID (a string).
   ``tree`` : object or null
       the harness tree (``TreeHarnessSpec``); null when ``agent`` is the harness. Its keys are ``adapter`` and ``api`` (non-empty strings), ``files`` (an object of path to text) and ``env`` (an object of variable name to text, left out when empty; missing reads as ``{}``).
   ``log_probs`` : boolean
       whether the model calls ask for log probabilities. Missing reads as false.
   ``owner`` : string or null
       for task templates and Harbor packages, the owner that the scenario record stored at admission. Null when absent or not needed. Older package work can omit it.
   ``requires_prepared_templates`` : boolean
       whether the rollout runs a trial only from its task's prepared templates; true only on ``e2b``. Missing reads as false.
   ``serving_config`` : object
       the serving fields at admission. An empty object selects deployment defaults. Older items omit it and use the current serving request.
   ``served`` : object
       for a rollout of a harness artifact, or of the model that the scenario serves, the route of the model that the scenario served at admission (``ServedArtifact``): ``artifact_id``, ``url`` and ``model_name``, three non-empty strings. The agent's calls go to it, and no candidate starts. Left out for a rollout of a model artifact.
   ``task_digest`` : string
       the lowercase hex SHA-256 of the accepted task's files. Left out when null, for work that pins no task files.

**Result**

.. container:: config

   ``prepared_images`` : list of object
       the images that the trials of the task can start (``PreparedImage``), each with the keys ``directory``, ``source_image``, ``image``, ``template_id``, ``start`` and ``ready``. No two of them have the same ``directory`` and ``source_image``. Left out when null, when the builder gave none.
   ``task_digest`` : string or null
       the non-empty task digest that the builder made the images for; null when the task resolver gave no digest. Missing reads as null.

Metadata keys:

- ``waits_for_retry``: true on a final rollout item that runs again once max_concurrent_rollouts lets it, else false or missing. Control writes it for a retry or a resume; the evaluation worker writes it when it parks a rollout that found no capacity, whose error is then 'waiting for capacity' and which waits until its available_at. Control reads it.
- ``retry_stopped``: on the first rollout item and each rollout item that a retry of a failure stop ran again, the number of rollouts that the stop left unstarted, which wait for a resume; false or missing otherwise. Control writes it, reads it, and sets it to false on a resume.
- ``decided_stop_bypassed``: true on the first rollout item and each resumed rollout item after an explicit resume overrode a decided early stop, else false or missing. Control writes and reads it.
- ``retry_stop_reason``: on the first rollout item and each rollout item that a retry of a decided stop ran again, the stop reason that left unstarted rollouts waiting for a resume; false or missing otherwise (defaults to failure_stop when RETRY_STOP_METADATA is set). Control writes it, reads it, and sets it to false on a resume.
- ``failure_cause``: {attempt, cause}: the last attempt, from 1, that failed with a known cause, and the cause, a name of ROLLOUT_FAILURE_CAUSES; the evaluation worker sets it in the change that fails the attempt, and control reads it for a failed rollout whose last attempt is that attempt and that control did not end for lost rollouts.
- ``agent_calls``: an object of each attempt, as a decimal string, to the number of agent calls that it captured; the evaluation worker writes it before the attempt ends, and readers of the kept calls check them against it (agent_calls_kept).
- ``sandbox_requeue_count``: number of times the worker requeued this rollout at the sandbox provider's request without consuming a retry. Defaults to 0.
- ``sandbox_stop_record``: provider record used to stop the attempt's sandboxes and confirm they are gone before the rollout runs again. Null or absent when no stop is pending.

``data``
~~~~~~~~

Work on the data store that runs apart from control: artifact copies after a commit, imports and exports.

- **Added by:** `control`_, `data`_
- **Run by:** `data`_

``artifact_copy`` items
^^^^^^^^^^^^^^^^^^^^^^^

Store an artifact item in the owner's data store for each artifact that the item's scenario lists.

**Payload**

.. container:: config

   ``artifact_ids`` : list of strings, optional
       when present, copy only those non-empty artifact IDs from the scenario; when omitted or null, copy every artifact that the scenario lists (full repair pass).

**Result**

.. container:: config

   ``items`` : integer
       the number of items, from 0: the artifact items that a copy stored, the items that an import stored, or, in a progress entry of a trajectory import, the items stored so far.

``data_import`` items
^^^^^^^^^^^^^^^^^^^^^

Import the files at a URI as task or trajectory items of one owner; each progress entry of a trajectory import counts the items stored so far.

**Payload**

.. container:: config

   ``owner`` : string
       the non-empty name of the owner whose items the import stores; the item's scenario holds it too. The data routes check it as an owner name.
   ``uri`` : string
       where the files are, such as ``s3://bucket/prefix`` or ``file:///path``; it holds ``://``.
   ``metadata`` : object
       the metadata of each item that the import stores. Its ``kind`` is ``"task"`` (each Harbor task directory becomes a task item) or ``"trajectory"`` (each line of a JSON Lines file becomes a trajectory item).

**Result**

.. container:: config

   ``items`` : integer
       the number of items, from 0: the artifact items that a copy stored, the items that an import stored, or, in a progress entry of a trajectory import, the items stored so far.

**Progress entry**

.. container:: config

   ``items`` : integer
       the number of items, from 0: the artifact items that a copy stored, the items that an import stored, or, in a progress entry of a trajectory import, the items stored so far.

``data_export`` items
^^^^^^^^^^^^^^^^^^^^^

Write items of one owner, by ID, by set, or by kind and scenario, to a tar.gz archive at a URI.

**Payload**

.. container:: config

   ``owner`` : string
       the name of the owner whose items the export writes, a name that ``check_owner`` takes; the item's scenario holds it too.
   ``uri`` : string
       where the archive goes, such as ``s3://bucket/key`` or ``file:///path``; it holds ``://``.
   ``ids`` : list of string or null
       the IDs of the items to write, 1 to ``MAX_QUERY_LIMIT`` non-empty IDs. Left out when null, except that a null that the request gave stays.
   ``kind`` : string or null
       without ``ids`` or ``set``, write only the items of this kind, one of ``ITEM_KINDS``. Left out when null, except that a null that the request gave stays.
   ``scenario`` : string or null
       without ``ids`` or ``set``, write only the items that this scenario uses. Left out when null, except that a null that the request gave stays.
   ``set`` : object
       without ``ids``, ``kind``, or ``scenario``, write only the items in this benchmark or trajectory set, ``{"kind": "benchmark" | "trajectory_set", "name": "<non-empty name>"}`` (``ExportSet``). Left out when absent; explicit null is rejected.

**Result**

.. container:: config

   ``items`` : integer
       the number of items in the archive, from 0.
   ``bytes`` : integer
       the size of the archive in bytes, from 0.

``data_sync``
~~~~~~~~~~~~~

The syncs that the data service asks control for after each data write, one for each scenario and owner.

- **Added by:** `data`_
- **Run by:** `control`_

``data_sync`` items
^^^^^^^^^^^^^^^^^^^

Sync the item's scenario, when it is loaded and has the owner, with the owner's items: wake its trainers, whose record selections read the new and changed items.

**Payload**

.. container:: config

   ``owner`` : string
       the non-empty name of the owner whose items the scenario of the item reads. A scenario of another owner does not sync.

**Result**: an empty object, ``{}``.

``harness_sync``
~~~~~~~~~~~~~~~~

The harness syncs that the harness service asks control to commit, for POST /reef/harness/import.

- **Added by:** `harness`_
- **Run by:** `control`_

``harness_sync`` items
^^^^^^^^^^^^^^^^^^^^^^

Commit a sync of a person's harness files onto the active harness of the item's scenario, and answer the harness service.

**Payload**

.. container:: config

   ``files`` : object
       each file's path under the adapter's render roots, mapped to the file's text (a string).
   ``base_artifact_id`` : string or null
       the non-empty ID of the harness artifact that the client installed. Left out when null, except that a null that the client sent stays. Control refuses a sync without it once it found the scenario.
   ``<other key>`` : any JSON type
       another key of the body, as the client sent it. It is written but not read.

**Result**

.. container:: config

   ``answer`` : object, a ``HarnessImportAnswer``
       present when control committed the sync; the answer of the sync.
   ``refused`` : object, an ``ImportRefusal``
       present when control refused the sync; why it refused.

``recipe_rounds``
~~~~~~~~~~~~~~~~~

The rounds of the scenarios' recipe runs, which control's round loop queues and the evaluation service runs.

- **Added by:** `control`_
- **Run by:** `evaluation`_

``recipe_round`` items
^^^^^^^^^^^^^^^^^^^^^^

Run one attempt of one round of a recipe run as a Harbor trial: src, then the tests, and answer what they left.

**Payload**

.. container:: config

   ``run_id`` : string
       the ID of the recipe run, 32 lowercase hexadecimal digits.
   ``round`` : integer
       the round, from 0.
   ``attempt`` : integer
       the attempt of the round, from 1.
   ``source`` : string
       the SHA-256 of the recipe source that holds the recipe directory, as 64 lowercase hexadecimal digits.
   ``config`` : object
       the recipe's config with the run's config merged in.
   ``start_artifact`` : string or null
       the training start when the attempt opens: the artifact that a training without ``train_from`` continues, also when it does not serve; null while the runtime has none.
   ``serving_artifact`` : string or null
       the active artifact when the attempt opens, also while its runtime is stopped; null while the scenario has none.
   ``history`` : list of object
       a summary of each earlier decided round, in increasing order of ``round`` (``RoundSummary``, with its metrics and reason).
   ``carry`` : string or null
       the base64 of the gzip tar of the files that the previous round carried, at most ``MAX_CARRY_CHARACTERS`` characters; null when it carried none.
   ``expires_at`` : integer
       the Unix time in whole seconds after which the round's tokens open nothing.

**Result**

.. container:: config

   ``error`` : string or null
       why the round failed: ``src`` exited with an error, or Harbor ran no trial; null when ``src`` ran to its end.
   ``check`` : object or null
       the decision of the tests (``RoundCheckResult``), or null for a recipe without tests or a failed round.
   ``carry`` : string or null
       the base64 of the gzip tar of the files that the round carries to the next, at most ``MAX_CARRY_CHARACTERS`` characters; null when it carries none.

``scenario_deletes``
~~~~~~~~~~~~~~~~~~~~

The cleanups of deleted scenarios, one queued item for each scenario; every service drops its copies of the scenario when it sees an item.

- **Added by:** `control`_
- **Run by:** `control`_

``scenario_delete`` items
^^^^^^^^^^^^^^^^^^^^^^^^^

Remove what Reef keeps of the item's scenario once its delete marked it, and ask the training and samples services to remove what they keep.

**Payload**: an empty object, ``{}``.

**Result**

.. container:: config

   ``deleted`` : boolean
       whether the scenario was marked deleted, so that the cleanup removed it. False when the delete stopped before its mark: the scenario is whole, and the cleanup removed nothing.
   ``archived`` : list of string
       the non-empty archive locations of the scenario's storage. Left out when ``deleted`` is false.
