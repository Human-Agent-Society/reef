Glossary
========

The terms of the Reef docs, in alphabetical order. Each term links to the page that explains it.
`How Reef works <../getting-started/concepts.rst>`__ explains the main terms together.

Activation rule
---------------

The scenario setting that decides when the artifact of a training request serves: at once, never, or after an
evaluation. It does not apply to an artifact that a recipe run trained or imported: its `round <#round>`__ decides. See
`Activation rules <http-api-scenarios.rst#activation-rules>`__.

Active artifact
---------------

The artifact of a component that answers a request that names no artifact, unless a traffic split sends the request to
another one. It has the largest weight of the `served artifacts <#served-artifact>`__. A round of a recipe run has it
as ``serving_artifact``. An artifact stays the active one while its runtime is stopped. See `Served artifacts
<http-api-scenarios.rst#served-artifacts>`__.

Agent
-----

A harness and the model that it calls. Reef encompasses both, and can train a new version of either.
See `Introduction <../getting-started/intro.rst>`__.

Algorithm
---------

The training algorithm that the training service runs for each job: a weight algorithm gives the loss of each
optimizer step, and a harness method (a ``HarnessAlgorithm``) edits the harness tree. Each algorithm that Reef has is a
built-in of its training backend, with a short name, such as ``sft`` or ``reefine``. A training names it as its
``objective``. A recipe lists the objectives that it can name in ``permissions.objectives``. See `Recipes
<../user-guide/recipes.rst>`__ and `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

Artifact
--------

A stored version of a component, identified by ``artifact_id``. Reef never changes an artifact, and keeps every one.
See `HTTP API: artifacts <http-api-artifacts.rst>`__.

Candidate
---------

An artifact that a round of a recipe directory proposed to serve: one that a job trained, or a harness that the script
edited. See `How a round runs <../user-guide/recipes/recipe-directory.rst#how-a-round-runs>`__.

Commit
------

One numbered entry in a scenario's history. It holds one change, such as a training step, an activation or an
import. The commit of a training step names the artifact that the step made, and ``activated`` says whether that
artifact serves. See `GET /reef/scenarios/{scenario}/operations
<http-api-records.rst#get-reef-scenarios-scenario-operations>`__.

Component
---------

A part of a scenario that Reef trains and versions, ``weights`` or ``harness``, with its own artifact selection. A
recipe names the one that it changes in ``target`` of ``recipe.yml``. See `What the deployment declares
<configuration.rst#what-the-deployment-declares>`__.

Deployment
----------

One running Reef server: where it serves models, the backend that trains, and where it keeps its data. See `How Reef
works <../getting-started/concepts.rst>`__.

Deployment file
---------------

The YAML file, such as ``serve.yaml``, that ``reef serve`` reads once at startup. See `The
deployment file <configuration.rst>`__.

Feedback
--------

What a report says about a run: a score, text or structured data, such as a correction or a demonstration. The
recipe decides its meaning. See `POST /reef/report <http-api-records.rst#post-reef-report>`__.

Harness
-------

The part of an agent other than its model: the code, instructions and tools that run a task and call the model.
See `The harness section <configuration-harness.rst>`__.

Job
---

One training run, with starting weights or harness files, job data and job parameters. See `Write a recipe
<../developer-guide/write-a-recipe.rst>`__.

OpenClaw-RL
-----------

A `recipe <../../recipes/openclawrl/README.md>`__ that learns from later conversation turns.

Python protocols
----------------

The types that recipe and algorithm authors use to describe feedback, training examples, jobs,
scores and program actions. See `reef.protocol <python-protocols.rst>`__ for examples.

Receipt
-------

The ID of a record, which Reef returns in the response header ``x-reef-agent-record-id``. A report names receipts to
identify the calls it grades. See `POST /reef/report <http-api-records.rst#post-reef-report>`__.

Recipe
------

How a scenario learns: which feedback to use, how to turn it into training data, which algorithm trains, and when a
new version serves. A recipe is a `recipe directory <#recipe-directory>`__. A scenario that runs none keeps its records,
and trains only when a person asks. See `Recipes <../user-guide/recipes.rst>`__.

Recipe directory
----------------

A recipe as a directory: a manifest, ``recipe.yml``, an image and the scripts of its rounds. ``reef recipe run`` starts
it on a scenario. See `The recipe format <../user-guide/recipes/recipe-directory.rst>`__.

Recipe run
----------

One run of a recipe directory on a scenario, from ``reef recipe run`` until it finishes, fails or is stopped. It is a
sequence of rounds, and a scenario has at most one running run. See `HTTP API: recipe runs <http-api-recipe-runs.rst>`__.

Recipe source
-------------

An uploaded ``tar.gz`` of a `recipe directory <#recipe-directory>`__, which Reef keeps by the SHA-256 of its bytes. A
recipe run names it in ``source``. See `Keep a recipe source <http-api-scenarios.rst#keep-a-recipe-source>`__.

Record
------

One model call through Reef, stored with its request and response. Reef also stores each report as a record. See
`HTTP API: records <http-api-records.rst>`__.

Report
------

The feedback on a run that your code sends to Reef, with the receipts of the calls it grades in ``references``. See
`POST /reef/report <http-api-records.rst#post-reef-report>`__.

Rollout
-------

One run of a task with a model and a harness. A verifier can score the result.

Round
-----

One step of a recipe run. The script ``src`` runs in a container: it reads records, trains and proposes candidates.
Then the recipe's tests, when it has them, pick the candidate that serves, or none. See `How a round runs
<../user-guide/recipes/recipe-directory.rst#how-a-round-runs>`__.

Runtime
-------

The implementation that serves inference requests and, when supported, loads published weights. See `Inference
serving <configuration-inference.rst>`__.

Sample
------

One training input: a trajectory or a task to run. The script of a recipe decides which samples make one job.

SAO
---

`Single-Rollout Asynchronous Optimization <../../recipes/sao/README.md>`__: a built-in algorithm of Slime, ``sao``,
that trains on one graded rollout at a time.

Scenario
--------

One workload, such as one agent or one product feature, with its own records, recipe, training and versions. A
request names it in the header ``x-reef-scenario``. See `How Reef works <../getting-started/concepts.rst>`__.

Served artifact
---------------

An artifact that Reef serves for a component: the `active artifact <#active-artifact>`__, or one beside it with a weight
of its own. ``served`` has three meanings in the API:

- In the settings of a scenario, it maps each served artifact to its weight, the active one included.
- In a row of the artifact list, it is true for an artifact that serves *beside* the active one, and false for the
  active one.
- As the ``outcome`` of a `round <#round>`__, it says that Reef activated a candidate of the round. ``served_artifact`` is
  that candidate. It answers requests once its runtime runs.

See `Served artifacts <http-api-scenarios.rst#served-artifacts>`__.

Service
-------

One of the seven parts of a deployment, each with one kind of work: ``control``, ``inference``, ``samples``,
``training``, ``evaluation``, ``data`` and ``harness``. A service is not a component. See `Services <services.rst>`__.

Skill
-----

A set of agent instructions in a ``SKILL.md`` file under the harness tree's ``skills/`` directory.

Snapshot chain
--------------

The repository history that Reef uses to publish and recover snapshots. Selecting an existing artifact adds no
snapshot. See `State model <../concepts/state-model.rst>`__.

Teacher context
---------------

The text ``metadata.teacher_context`` of a report. Its meaning depends on the recipe:

- ``sdft``: a demonstration of the answer, which only the teacher reads.
- ``sdpo``: the feedback of the environment, which the teacher reads with ``include_environment_feedback``.
- ``opd``: empty. A report with a text there trains nothing.

Training start
--------------

The artifact that the next job of a component starts from, when the job names no ``train_from``. Each such job moves it to
the artifact that it made, also when that artifact does not serve. A person can `set it
<http-api-training.rst#set-the-training-start>`__. So it can differ from the `active artifact <#active-artifact>`__. A
round of a recipe run has it as ``start_artifact``, and its script also as ``reef.round.training_start``.

Trajectory set
--------------

Trajectories of a scenario under one name, which a training job reads. The script of a recipe directory makes one from
records with ``register_set``. See `Register a trajectory set
<http-api-recipe-runs.rst#register-a-trajectory-set>`__.

TTT-Discover
------------

A `test-time training recipe <../../recipes/tttd/README.md>`__ that specializes a model as it searches for a
solution to one problem.

Version
-------

One trained state of the model weights or of the harness. Reef stores each version as an artifact, and the response
header ``x-reef-artifact-id`` names the version that answered. See `How Reef works
<../getting-started/concepts.rst>`__.
