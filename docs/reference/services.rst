Services
========

A Reef deployment runs seven services. ``reef serve`` runs all of them in one process, and ``reef serve --service NAME`` runs one (`Run the services in separate processes <../user-guide/split-services.rst>`__). The services never call each other. They share one store, and a service asks another for work by adding an item to a work queue in that store. The other service runs the item and stores a result.

This page is generated from ``reef/api/contracts.py`` (``python .github/scripts/check_service_reference.py --write``). Each queue's messages are typed in the code (``reef.core.messages``), so a producer and a reader of a queue use the same fields.

.. list-table::
   :header-rows: 1
   :widths: 14 46 20 20

   * - Service
     - What it does
     - Takes work from
     - Adds work to
   * - `control`_
     - Owns the scenarios: it accepts records and reports, runs the trainers that turn samples into training jobs, commits new versions, decides which version serves, and queues work for the other services.
     - none
     - none
   * - `inference`_
     - Starts the engines for the versions that each scenario serves, answers model requests, and appends a record for each request.
     - none
     - none
   * - `samples`_
     - Reads new records and turns them into training samples with the recipe's record-to-sample stage.
     - none
     - none
   * - `training`_
     - Runs training jobs and the checks before them on the training backend, and saves checkpoints.
     - none
     - none
   * - `evaluation`_
     - Runs the evaluation rollouts of candidate versions in sandboxes and scores them. It asks inference to serve each candidate.
     - none
     - none
   * - `data`_
     - Stores the data items of each user: uploads, imports and exports, sets and collections. It also answers the read routes of each scenario.
     - none
     - none
   * - `harness`_
     - Answers the harness client: it gives the current harness tree and queues the trees that clients send back.
     - none
     - none

The services
------------

control
~~~~~~~

Owns the scenarios: it accepts records and reports, runs the trainers that turn samples into training jobs, commits new versions, decides which version serves, and queues work for the other services.

- **HTTP:** The whole Reef API: scenarios, records and reports, training requests, artifacts, evaluations and status (HTTP API reference). It also answers the model routes and the harness routes, and, when it runs in one process with the data service, the data routes.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - scenario storage: records, commits and settings
  - data store: samples and training job data
  - artifact repository: commits and activation
  - coordination store: served models, the control lease and the work queues

- **What a recipe adds:** The report type (Recipe.report_type), the sample-to-job stage (Sample2Job) and the activation rule that decides whether a new version serves.
- **Control lease:** Needs the control lease. Standbys wait for it; an instance that loses it stops.
- **Scaling:** One active instance and any number of standbys. A standby takes over within 10 seconds after a normal stop and within 30 seconds after a crash.

inference
~~~~~~~~~

Starts the engines for the versions that each scenario serves, answers model requests, and appends a record for each request.

- **HTTP:** The model routes: /v1/*, /reef/scenarios/{scenario}/v1/* and the artifact and evaluation model routes (Inference API), and the inference status of each scenario.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - coordination store: reads served models; the engine owner writes them
  - scenario storage: appends records
  - artifact repository: stages snapshots in storage.artifact-cache-dir

- **What a recipe adds:** The artifact components (Recipe.build_components): what a version holds and how to load it.
- **Control lease:** No control lease. One replica holds the inference-owner item and starts the engines.
- **Scaling:** Any number of replicas answer requests. One of them owns the engines; when it stops, another replica takes the inference-owner item and adopts the engines that still run.

samples
~~~~~~~

Reads new records and turns them into training samples with the recipe's record-to-sample stage.

- **HTTP:** None besides GET /healthz.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - scenario storage: reads records
  - data store: writes samples

- **What a recipe adds:** The record-to-sample stage (Record2Sample), and the task generator of a generated-task recipe.
- **Control lease:** No control lease.
- **Scaling:** Any number of replicas. Each trainer of a scenario has one selection at a time.

training
~~~~~~~~

Runs training jobs and the checks before them on the training backend, and saves checkpoints.

- **HTTP:** None besides GET /healthz.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - data store: reads the data of each job
  - task files: the tasks of task jobs
  - artifact repository: reads the start snapshot and writes checkpoint files

- **What a recipe adds:** The job parameters (WeightTrainingRecipe.default_parameters) with the objective and loss family that they name, or, for harness evolution, the method (Method), the task scorer and the task collector.
- **Control lease:** No control lease.
- **Scaling:** training.max-jobs jobs at once for each training component in each process. When a worker stops, the next one continues the job from its checkpoints.

evaluation
~~~~~~~~~~

Runs the evaluation rollouts of candidate versions in sandboxes and scores them. It asks inference to serve each candidate.

- **HTTP:** None besides GET /healthz.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - scenario storage: reads the scenario of each rollout
  - data store: writes evaluation calls and trajectories
  - artifact repository: reads task files

- **What a recipe adds:** Nothing. The deployment selects the trial observer and the task template builder.
- **Control lease:** No control lease.
- **Scaling:** evaluation.max-sandboxes rollouts at once in each process. evaluation.on-stop says whether a stopping worker gives its rollouts back or lets them finish.

data
~~~~

Stores the data items of each user: uploads, imports and exports, sets and collections. It also answers the read routes of each scenario.

- **HTTP:** The data routes /reef/namespaces/{owner}/* (Data API), artifact files, and the scenario read routes.
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - data store: items, sets and collections
  - scenario storage: reads, and copies records
  - artifact repository: reads artifact files

- **What a recipe adds:** Nothing.
- **Control lease:** No control lease. A write waits up to 30 seconds for control to sync the scenario.
- **Scaling:** Any number of replicas.

harness
~~~~~~~

Answers the harness client: it gives the current harness tree and queues the trees that clients send back.

- **HTTP:** The harness routes /reef/harness* (Harness API).
- **Takes work from:** none
- **Adds work to:** none
- **Stores:**

  - scenario storage and artifact repository: reads commits and artifacts

- **What a recipe adds:** The harness adapter of the harness recipe. The service refuses a recipe without a harness.
- **Control lease:** No control lease. An import waits up to 30 seconds for control to commit it.
- **Scaling:** Any number of replicas.

Work queues
-----------

Each queue has kinds of items. A kind written as ``name:{placeholder}`` is a family of kinds, one for each value. An item's payload is what its producer asks for, and its result is what the worker stores when it finishes.
