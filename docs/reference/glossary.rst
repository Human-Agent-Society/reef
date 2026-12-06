Glossary
========

A recipe uses feedback from a scenario to update model weights or a harness.

Algorithm
---------

The class of a recipe that the training service runs for each job. A weight recipe's algorithm is a ``WeightAlgorithm``: it says what each job trains, and gives the loss of each optimizer step; a job names it in its ``objective`` parameter, and some messages of the training backends still call it a loss family. A harness recipe's algorithm is a ``HarnessAlgorithm``: its ``run`` edits the harness tree. See `Write a recipe <../developer-guide/write-a-recipe.rst>`__.

Artifact
--------

An immutable version of a component, identified by ``artifact_id``. Serving and training can select different artifacts.

Service
-------

One of the seven parts of a deployment, each with one kind of work: ``control``, ``inference``, ``samples``,
``training``, ``evaluation``, ``data`` and ``harness``. A service is not a component. See `Services <services.rst>`__.

Component
---------

A part of a scenario, such as model weights or a harness, with its own artifact selection.

Deployment file
---------------

The YAML file, such as ``serve.yaml``, that ``reef serve`` reads once at startup. It declares the server, the
model, the training backend, the harness and storage, and holds no recipe. See `The deployment file
<configuration.rst>`__.

Feedback
--------

A score, text or structured data that describes a model exchange. The recipe defines its meaning.

Harness
-------

The code, instructions and tools an agent uses to call a model and complete tasks.

Job
---

One training run with starting weights or harness files, job data and recipe parameters.

Mount
-----

To attach a recipe to a scenario while Reef runs, with ``reef scenario mount`` or the ``recipe`` key of a scenario
request. A scenario that mounts no recipe keeps its records and trains nothing. See `Mount a recipe on a scenario
<configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__.

OpenClaw-RL
-----------

A `recipe <../../recipes/openclawrl/README.md>`__ that learns from later conversation turns.

Receipt
-------

The ID of a recorded inference exchange. A report uses receipts to identify the responses it grades.

Recipe
------

The choice of learning stages, objective and components for a scenario. A scenario mounts its recipe from a
recipe file. A scenario that mounts no recipe only records exchanges.

Recipe file
-----------

The YAML file, such as ``recipe.yaml``, with the ``recipe`` section and optional ``activation`` and ``pipeline``
sections. A scenario mounts it. See `The recipe file <configuration-recipe.rst>`__.

Recipe reference
----------------

The value of ``recipe.implementation``, such as ``reef.recipe.sft:SFTRecipe``. See `The recipe file <configuration-recipe.rst>`__.

Report
------

A record that submits feedback and identifies related inference records in ``references``.

Rollout
-------

One run of a task with a model and harness. A verifier can score the result.

Runtime
-------

The implementation that serves inference requests and, when supported, loads published weights.

Sample
------

One training input: a recorded trajectory or a task to run. ``job_samples`` counts these inputs.

SAO
---

`Single-Rollout Asynchronous Optimization <../../recipes/sao/README.md>`__ trains on one graded rollout at a time.

Scenario
--------

An isolated workload with its own records, recipe, training state and artifact history.

Skill
-----

A set of agent instructions in a ``SKILL.md`` file under the harness tree's ``skills/`` directory.

Snapshot chain
--------------

The repository history that Reef uses to publish and recover snapshots. Selecting an existing artifact adds no snapshot.

TTT-Discover
------------

A `test-time training recipe <../../recipes/tttd/README.md>`__ that specializes a model as it searches for a solution to one problem.
