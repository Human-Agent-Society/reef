Use or write a recipe
=====================

A recipe is a training method: a Python class that a deployment selects with ``recipe.implementation``.
It gives each Reef service the part of the method that the service runs.
This page shows how to deploy a recipe and how to write one, starting from the smallest complete recipe.

What a recipe adds to each service
----------------------------------

.. list-table::
   :header-rows: 1

   * - Service
     - What the recipe adds
     - Base class or hook
     - How it is selected
   * - control
     - The `report type <#report-type>`__: the fields that a report must have
     - ``Recipe.report_type``, a ``ReportBase`` subclass
     - The recipe class
   * - samples
     - The `record-to-sample stage <#record-to-sample-stage>`__: the records that train, and their samples
     - ``Record2Sample``
     - ``Recipe.pipeline_spec()``, or ``pipeline.record2sample.module``
   * - control
     - The `sample-to-job stage <#sample-to-job-stage>`__: the size and the data of each job
     - ``Sample2Job``
     - ``Recipe.pipeline_spec()``, or ``pipeline.sample2job.module``
   * - training
     - The `job parameters <#job-parameters>`__: the objective of each job and its options
     - ``WeightTrainingRecipe.default_parameters()``
     - The recipe class, then ``recipe.config.job-parameters``, then a request's ``parameters``
   * - training
     - The `training objective <#training-objective>`__ and its loss family: the training signal and the loss
     - ``SlimeObjective`` or ``TinkerObjective``, with ``SlimeAlgorithm`` or ``TinkerLoss``
     - The job parameter ``objective``
   * - control
     - The `activation rule <#activation-rule>`__: whether a new artifact serves
     - ``ActivationRule``
     - The ``activation`` section; ``always`` by default
   * - inference
     - The `components <#components>`__: the artifacts of a snapshot, such as ``weights``
     - ``Recipe.build_components()``
     - The recipe class

A recipe that evolves a harness has a method, a task scorer and a task collector
in place of the job parameters and the objective. See `Harness recipes <#harness-recipes>`__.
`Services <../reference/services.rst>`__ says what each service does and which work queues connect them.

Use a recipe
------------

1. Choose a recipe in the `recipe catalog <../user-guide/recipes.rst>`__.
   Its page gives a complete example deployment.
2. Write the deployment file. This is the example of the `minimal recipe <../../recipes/minimal/README.md>`__ on Tinker:

   .. code:: yaml

      # The minimal recipe on Tinker: LoRA training on the Tinker service, no local GPU. See recipes/minimal/README.md.
      reef:
        host: 127.0.0.1
        port: 8900
        token: ${REEF_TOKEN}
        # Tinker saves the first checkpoint and fetches the tokenizer before /healthz answers.
        ready-timeout: 600
      inference:
        model-path: Qwen/Qwen3-8B
      recipe:
        implementation: recipes.minimal.recipe:MinimalRecipe
      pipeline:
        sample2job:
          config:
            # A job starts when four reported runs wait.
            job-samples: 4
      training:
        backend: tinker
        options:
          state-dir: ${REEF_MINIMAL_STATE_DIR}/tinker
          # One optimizer step trains the four runs of a job.
          batch-size: 4
      storage:
        artifact-repository: ${REEF_MINIMAL_STATE_DIR}/artifacts.git
        artifact-work-dir: ${REEF_MINIMAL_STATE_DIR}/artifact-work
        artifact-cache-dir: ${REEF_MINIMAL_STATE_DIR}/artifact-cache
        agent-record-dir: ${REEF_MINIMAL_STATE_DIR}/agent-record

   - ``recipe.implementation`` names the class as ``package.module:ClassName``.
     ``reef.recipe.sft:SFTRecipe`` ships with Reef. The other recipes are in the ``recipes/`` directory of the checkout.
   - ``pipeline.sample2job.config.job-samples`` is the job size: an automatic job starts when this many samples wait.
     A weight recipe has no default.
   - ``training.backend`` selects the training backend, such as ``slime`` or ``tinker``.
     ``training.options`` holds its options.
     See `Train model weights <../user-guide/evolve-your-model.rst>`__ and `Train with Tinker <../user-guide/tinker.rst>`__.
   - ``recipe.config`` holds the recipe's own settings. See `Recipe configuration <../reference/configuration-recipe.rst>`__.

3. Make the recipe package importable in each service process. Each process imports the recipe class.
   ``reef serve`` finds the package in the directory of the deployment file or in a parent directory.
   It adds that directory to the import path of each service that it starts.
   A service on another host needs the package there too. The Reef wheel does not include ``recipes/``.
4. Check the file:

   .. code:: bash

      reef serve -c serve.yaml --print-config

   The command imports the recipe class and prints each setting with its source. It starts no process.
   The services check the recipe's own settings when they start.

Write a recipe
--------------

Start from ``recipes/minimal/recipe.py``. It is the smallest complete weight recipe:
it uses Reef's built-in stages and the built-in ``sft`` objective.

.. code:: python

   """The minimal weight recipe: fine-tune the served model on the agent runs that a client reports."""

   from __future__ import annotations

   from collections.abc import Mapping
   from dataclasses import dataclass
   from typing import Any

   from reef.core.job_data import SampleKind
   from reef.recipe import WeightTrainingRecipe
   from reef.samples import ReportSamples
   from reef.train.pipeline import PipelineSpec
   from reef.train.sample2job import DistillJobData


   @dataclass(frozen=True, kw_only=True)
   class MinimalRecipe(WeightTrainingRecipe):
       """Fine-tune the served model on each agent run that a client reports.

       Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
       Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. Each report becomes one trajectory
       sample of the run that it references, and each job trains the built-in ``sft`` objective. The objective does not
       read the report's score, so a client reports only the runs that the model should learn.
       """

       name: str = "minimal"

       @classmethod
       def pipeline_spec(cls) -> PipelineSpec:
           return PipelineSpec(record2sample=ReportSamples, sample2job=DistillJobData)

       @classmethod
       def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
           return {"trajectory": {"objective": "sft"}}

The sections below follow the data. A report arrives at control. The samples service makes samples.
Control makes a job, and the training service trains it. Control activates the new artifact, and inference serves it.
Each section gives the hook, the service that calls it, how a deployment selects it, and what the minimal recipe uses.
The docstring of each base class is the full contract.

Report type
~~~~~~~~~~~

- **Hook:** the property ``Recipe.report_type``. It returns a frozen ``ReportBase`` dataclass, or ``None``.
- **Called by:** control, when a report arrives (``POST /reef/report`` or ``POST /reef/records``).
  Control returns 400 and stores nothing for a report that does not parse.
  The record-to-sample stage gets the parsed report in ``ReportContext.parsed_report``.
- **Selected by:** the recipe class.
- **Minimal recipe:** ``None``. Control then checks only the score and the references of a report.
- **Contract:** `ReportBase <../../reef/core/reports/base.py>`__. Built-in types are in
  `reef/core/reports/ <../../reef/core/reports/__init__.py>`__, such as ``ScoredRolloutReport``.

A report type's ``score`` field is the report's top-level ``score``. Each other field is ``metadata.<field>`` of the report.
A field without a default is required. Override ``validate()`` for a rule between fields.

Record-to-sample stage
~~~~~~~~~~~~~~~~~~~~~~

- **Hook:** ``Record2Sample``: ``from_config(config, *, context, environ)``, ``push(record)`` and
  ``make_samples(record_set) -> SampleResult``.
- **Called by:** the samples service. It pushes each record of the scenario in append order.
  The stage puts the records that train together into a record set and forms it.
  ``make_samples`` returns ``SampleResult.ready(samples)`` or ``SampleResult.skipped()``.
  Control calls only ``uploaded_sample``, for an uploaded trajectory.
- **Selected by:** ``Recipe.pipeline_spec()``. ``pipeline.record2sample.module`` replaces the class,
  and ``pipeline.record2sample.config`` is its config.
- **Minimal recipe:** ``ReportSamples``. Each report becomes one trajectory sample of the calls that it scores.
- **Contract:** `Record2Sample <../../reef/samples/base.py>`__. The built-in stages are listed in
  `reef/samples/__init__.py <../../reef/samples/__init__.py>`__.

A stage obeys these rules:

- ``push`` and ``make_samples`` run on the trainer thread. They make no network or model calls.
  A stage with slow work, such as a model judge, runs it on a worker that it owns, as ``JudgedSamples`` does.
- The stage parses ``config`` with a ``PluginSettings`` dataclass. An unknown key raises ``PluginConfigError``.
- ``is_stale(samples, served)`` decides whether stored samples can still train automatically.
  The default is on-policy: a sample is stale when the artifact that made it does not serve now.
  Set ``goes_stale = False`` for samples that do not depend on the model, such as SFT targets.
  The samples service marks stale samples, and automatic jobs leave them out. A training request can still name them.

To change only the sample of each report, subclass ``ReportSamples`` and override ``make_sample``.
A ``ReportGrouping`` makes reports train in groups; see `reports.py <../../reef/samples/reports.py>`__.
A stage can also make tasks with no record, as `task generators <task-generators.rst>`__ do.

Sample-to-job stage
~~~~~~~~~~~~~~~~~~~

- **Hook:** ``Sample2Job``: ``from_config(config, *, context, record2sample, environ)``,
  ``make_job_data(samples, data_id) -> JobData`` and ``job_parameters(data)``.
- **Called by:** control. In ``auto`` mode, an automatic job starts when ``job-samples`` untrained samples wait
  that are not stale. In ``manual`` mode, a training request names the samples of its job.
  Control gives the samples, in store order, to ``make_job_data``. Then it submits the job with ``job_parameters(data)``.
- **Selected by:** ``Recipe.pipeline_spec()``. ``pipeline.sample2job.module`` replaces the class,
  and ``pipeline.sample2job.config`` is its config.
- **Minimal recipe:** ``DistillJobData``. It puts the samples into the job data as they come.
- **Contract:** `Sample2Job <../../reef/train/sample2job/base.py>`__.

A stage obeys these rules:

- ``make_job_data`` makes no network or model calls. The job uses up every sample that it receives,
  also a sample that ``make_job_data`` leaves out. A failed job does not give its samples back.
- ``job-samples`` is the fewest samples of an automatic job. ``buffer-size`` is the most samples that one automatic job takes,
  beside the rest of each group that those touch; it defaults to ``job-samples``.
  The backend cuts the job's data into optimizer steps (``batch-size`` on Tinker, ``global-batch-size`` on Slime).
- Class attributes state what the stage takes: ``accepts_trajectories`` for uploaded trajectories,
  ``accepts_imported_tasks`` for imported train tasks, and ``supported_training_modes``.

Job parameters
~~~~~~~~~~~~~~

- **Hook:** the class method ``WeightTrainingRecipe.default_parameters()``. It maps a sample kind,
  ``trajectory`` or ``task``, to the parameters of a job of that kind.
- **Called by:** control, for each job: ``Sample2Job.job_parameters`` merges the request's ``parameters`` over them.
  The training service gives them to the backend when it connects the training component.
  The training component checks the parameters of each job and fills the ones that the job leaves out.
- **Selected by:** the recipe class. ``recipe.config.job-parameters`` goes over the defaults of each kind.
  A training request's ``parameters`` go over that.
- **Minimal recipe:** ``{"trajectory": {"objective": "sft"}}``.
- **Contract:** `WeightTrainingRecipe <../../reef/recipe/base.py>`__. The parameters that each backend takes:
  `SlimeJobParameters <../../reef/train/slime_backend/parameters.py>`__ and
  `TinkerJobParameters <../../reef/train/tinker_backend/parameters.py>`__.

The parameters are part of each job's identity, so the result must be the same at every call.
One job has samples of one kind.

Training objective
~~~~~~~~~~~~~~~~~~

- **Hook:** ``SlimeObjective`` or ``TinkerObjective``: ``prepare(data, state) -> TrainingSignal``,
  and the class attributes ``name``, ``loss_family``, ``supports_multiple_epochs`` and ``rollout_unit``.
- **Called by:** the training service, once for each job, with all the data of the job.
  It calls ``prepare`` before it cuts the data into optimizer steps.
- **Selected by:** the job parameter ``objective``. The training component resolves it in this order:
  a name in the recipe's ``objectives``, a built-in name (``sft``; on Slime also ``slime_dataset``),
  then a ``package.module:ClassName`` reference.
- **Minimal recipe:** the built-in ``sft``: cross-entropy on the trained turns, with the same weight for each sample.
- **Contract:** `SlimeObjective <../../reef/train/slime_backend/objectives.py>`__ and
  `TinkerObjective <../../reef/train/tinker_backend/objectives.py>`__.
  The loss family computes the loss of each optimizer step; see `Loss families <loss-families.rst>`__.

An objective obeys these rules:

- ``prepare`` does not change its inputs. The component keeps the returned state with the job's last checkpoint.
  A ``skip`` job trains nothing and saves no checkpoint.
- The module that defines the objective imports no torch, Ray, Slime or Tinker at module scope.
  A service without the GPU stack imports it to read ``loss_family``.
- A job with more than one epoch needs ``supports_multiple_epochs = True``.
- The training component renders trajectory samples with the model's chat template.
  Match the `serving template arguments <../reference/configuration-inference.rst#chat-template-arguments>`__.
  On Slime, the ``sft`` family needs ``training.options.loss-type: sft_loss``.

A recipe class declares the objectives and loss families that it provides, for each backend
(``slime``, or ``tinker`` for Tinker and Spindle), by reference:

.. code:: python

   from reef.train.objectives import RecipeObjectives


   class SDFTRecipe(WeightTrainingRecipe):
       objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
           "slime": RecipeObjectives(
               {"sdft": "recipes.sdft.slime:SdftObjective"}, {"sdft": "recipes.sdft.slime:SdftAlgorithm"}
           ),
       }

The backend imports a referenced module when a job first uses its name.
A recipe can name the classes of another recipe, as ``CoralRecipe`` names those of ``recipes.tttd``.

Activation rule
~~~~~~~~~~~~~~~

- **Hook:** ``ActivationRule``: ``from_config(config)``, ``activates(made) -> bool``, and
  ``activates_evaluated(artifact_id, evaluation) -> bool``, which is false by default.
- **Called by:** control. It calls ``activates`` when a training step publishes an artifact,
  and ``activates_evaluated`` when an evaluation of an artifact ends.
- **Selected by:** the deployment's ``activation`` section. Its ``module`` is ``always`` (the default),
  ``never``, ``evaluated``, or ``package.module:ClassName``; its ``config`` is the rule's config.
  A scenario can select a built-in rule for itself.
- **Minimal recipe:** the default, ``always``.
- **Contract:** `ActivationRule <../../reef/core/activation.py>`__. The built-in rules are in
  `reef/evaluation/activation.py <../../reef/evaluation/activation.py>`__;
  see `The activation section <../reference/configuration-recipe.rst#the-activation-section>`__.

A rule decides from its arguments alone.

Components
~~~~~~~~~~

- **Hook:** ``Recipe.build_components(scenario) -> ScenarioComponents``, and ``Recipe.default_start()``.
- **Called by:** each service, when it loads the recipe. The loader builds the components once to check them.
  Inference loads the ``weights`` component into its engines.
  The training service checks each checkpoint with its component's validator before it stores the checkpoint.
- **Selected by:** the recipe class.
- **Minimal recipe:** the one ``weights`` component of ``WeightTrainingRecipe``.
- **Contract:** `Scenario components <components.rst>`__.

Recipe settings
~~~~~~~~~~~~~~~

A recipe is a frozen dataclass. Declare each setting as a field with ``config_field(default, help=...)``.
The field is a key under ``recipe.config``, and ``help`` is its description.
Check relations between values in ``__post_init__``: call the base class's ``__post_init__``,
and raise ``RecipeConfigError``. Keep clients and workers out of the recipe; the services build them.
The class attributes ``config_sections``, ``refused_sections``, ``section_defaults`` and ``trains_task_jobs``
are described in `reef/recipe/base.py <../../reef/recipe/base.py>`__.

Harness recipes
---------------

A harness recipe uses ``reef.recipe.harness:HarnessEvolutionRecipe`` and its built-in stages.
It adds these parts. See `Write a harness method <write-a-harness-method.rst>`__ for the contract and an example.

.. list-table::
   :header-rows: 1

   * - Service
     - What the recipe adds
     - Base class or hook
     - How it is selected
   * - training
     - The method: it edits the harness tree into a candidate, once for each job
     - ``Method.run(job)``
     - ``recipe.config.evolution.method``
   * - training
     - The task scorer: the score of one evaluation run
     - ``TaskScorer.score(task, result)``
     - ``recipe.config.evolution.evaluation.scorer``
   * - training
     - The task collector: the trace prompts that become evaluation tasks
     - ``TaskCollector.collect(samples)``
     - ``recipe.config.evolution.evaluation.collector``

To train weights and evolve a harness in one scenario, use a
`composite recipe <../reference/configuration-recipe.rst#composite-recipes>`__.

Package and ship
----------------

A recipe is a package with this layout. Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required:

.. code:: text

   recipes/<name>/
     README.md          what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py        exports the recipe class
     recipe.py          the recipe class
     stages.py          the recipe's own stages
     report.py          the recipe's own report type
     slime/             the Slime objective and loss family
     tinker.py          the Tinker objective
     examples/<example>/
       serve.yaml       a deployment of the recipe
   tests/recipes/<name>/  the recipe's tests

A harness recipe has ``method.py``, the ``Method``, in place of ``recipe.py``.
A beta recipe is under ``recipes/beta/<name>/``.

Put the tests in ``tests/recipes/<name>/``. They run without a GPU:
build the stages with ``recipe.stages().build(context)`` and push fake records, as
`the minimal recipe's test <../../tests/recipes/minimal/test_minimal_recipe.py>`__ does.
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__ checks each deployment file under ``recipes/``.
Add a new deployment file to its list of examples.
