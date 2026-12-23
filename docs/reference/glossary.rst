Glossary
========

The terms of the Reef docs, in alphabetical order. Each term links to the page that explains it.
`How Reef works <../getting-started/concepts.rst>`__ explains the main terms together.

Activation rule
---------------

The rule that decides when a new version serves: at once, after an evaluation, or when you choose it. It does not
apply to a version that a recipe directory trained: the round decides. See
`The activation section <../user-guide/recipes/recipe-file.rst#the-activation-section>`__.

Agent
-----

A harness and the model that it calls. Reef encompasses both, and can train a new version of either.
See `Introduction <../getting-started/intro.rst>`__.

Algorithm
---------

The training algorithm that the training service runs for each job: a weight algorithm gives the loss of each
optimizer step, and a harness evolution method (a ``HarnessAlgorithm``) edits the harness tree. Each algorithm that
Reef has is a built-in of its training backend, with a short name, such as ``sft`` or ``reefine``. A recipe file names
it in ``job-parameters.objective`` or ``evolution.method``, and a recipe class can name it. See `Recipes
<../user-guide/recipes.rst>`__ and `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

Artifact
--------

A stored version of a component, identified by ``artifact_id``. Reef never changes an artifact, and keeps every one.
See `HTTP API: artifacts <http-api-artifacts.rst>`__.

Commit
------

One numbered entry in a scenario's history. It holds one change, such as a training step, an activation or an
import. The commit of a training step names the artifact that the step made, and ``activated`` says whether that
artifact serves. See `GET /reef/scenarios/{scenario}/operations
<http-api-records.rst#get-reef-scenarios-scenario-operations>`__.

Component
---------

A part of a scenario that Reef trains and versions, ``weights`` or ``harness``, with its own artifact selection. See
`The trained component <../user-guide/recipes/recipe-file.rst#the-trained-component>`__.

Deployment
----------

One running Reef server: where it serves models, the backend that trains, and where it keeps its data. See `How Reef
works <../getting-started/concepts.rst>`__.

Deployment file
---------------

The YAML file, such as ``serve.yaml``, that ``reef serve`` reads once at startup. It holds no recipe. See `The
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

Mount
-----

To attach a recipe file to a scenario while Reef runs, with ``reef scenario mount`` or the ``recipe`` key of a
scenario request. See `Mount a recipe on a scenario <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__.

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

Record
------

One model call through Reef, stored with its request and response. Reef also stores each report as a record. See
`HTTP API: records <http-api-records.rst>`__.

Recipe
------

How a scenario learns: which feedback to use, how to turn it into training data, which algorithm trains, and when a
new version serves. A scenario that mounts no recipe keeps its records and trains nothing. See `The recipe file
<../user-guide/recipes/recipe-file.rst>`__.

Recipe directory
----------------

A recipe as a directory: a manifest, ``recipe.yml``, an image and the scripts of its rounds. ``reef recipe run`` starts
it on a scenario. See `The recipe directory <../user-guide/recipes/recipe-directory.rst>`__.

Recipe file
-----------

The YAML file, such as ``recipe.yaml``, with a ``recipe`` section, optional ``activation`` and ``pipeline``
sections, and the ``model`` of the scenario. A scenario mounts it. See `The recipe file
<../user-guide/recipes/recipe-file.rst>`__.

Recipe reference
----------------

The value of ``recipe.implementation``, such as ``reef.plugins.samples:WeightTrainingRecipe``. See `Choose the implementation
<../user-guide/recipes/recipe-file.rst#choose-the-implementation>`__.

Report
------

The feedback on a run that your code sends to Reef, with the receipts of the calls it grades in ``references``. See
`POST /reef/report <http-api-records.rst#post-reef-report>`__.

Rollout
-------

One run of a task with a model and a harness. A verifier can score the result.

Runtime
-------

The implementation that serves inference requests and, when supported, loads published weights. See `Inference
serving <configuration-inference.rst>`__.

Sample
------

One training input: a recorded trajectory or a task to run. ``recipe.jobs.job-samples`` sets how many make one job.

SAO
---

`Single-Rollout Asynchronous Optimization <../../recipes/sao/README.md>`__: a built-in algorithm of Slime, ``sao``,
that trains on one graded rollout at a time.

Scenario
--------

One workload, such as one agent or one product feature, with its own records, recipe, training and versions. A
request names it in the header ``x-reef-scenario``. See `How Reef works <../getting-started/concepts.rst>`__.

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

TTT-Discover
------------

A `test-time training recipe <../../recipes/tttd/README.md>`__ that specializes a model as it searches for a
solution to one problem.

Version
-------

One trained state of the model weights or of the harness. Reef stores each version as an artifact, and the response
header ``x-reef-artifact-id`` names the version that answered. See `How Reef works
<../getting-started/concepts.rst>`__.
