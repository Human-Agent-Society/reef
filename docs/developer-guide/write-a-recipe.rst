Write a recipe
==============

A recipe is how a scenario learns from its feedback (`How Reef works <../getting-started/concepts.rst>`__). In
Python, it is one class that names four parts, one for each decision of the loop. This page shows the smallest
recipe, then each part.

- **You will:** write a recipe class, test it without a server or a GPU, and mount it on a scenario.
- **You need:** a checkout of Reef (`Install Reef <../getting-started/installation.rst#install-reef-on-a-laptop>`__)
  and Python. To train, you also need a deployment with a training backend
  (`Use Reef <../user-guide/use-reef.rst>`__).

The smallest recipe
-------------------

The ``minimal`` recipe fine-tunes the model on the agent runs that pass the client's check. This is its recipe class
(`recipes/minimal/recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   from dataclasses import dataclass

   from recipes.minimal.report import RunReport
   from recipes.minimal.samples import PassedRuns
   from reef.evaluation.activation import AlwaysActivate
   from reef.recipe import WeightTrainingRecipe


   @dataclass(frozen=True, kw_only=True)
   class MinimalRecipe(WeightTrainingRecipe):
       """Fine-tune the served model on each agent run that passes the client's check.

       Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
       Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. A client reports every run with
       the score of its check (``RunReport``). Each run that scores at least ``min_score`` becomes one trajectory sample
       (``PassedRuns``), and each job trains the built-in ``sft`` algorithm on its samples.
       """

       name: str = "minimal"

       # control: what a report holds. Control refuses a report that this type does not parse.
       report = RunReport
       # samples: what a report becomes. Control calls PassedRuns.make_sample once for each report.
       samples = PassedRuns
       # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
       algorithm = "sft"
       # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
       evaluation = AlwaysActivate

``minimal`` writes two parts itself, ``RunReport`` and ``PassedRuns``. The other two are classes that Reef has.

The recipe file (``recipe.yaml``) selects the class by its reference and sets the settings of its parts
(`recipes/minimal/examples/slime/recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4

While Reef runs, mount the recipe file on the scenario that the client uses. The command creates the scenario when
it does not exist:

.. code:: bash

   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

To start your own recipe, copy ``recipes/minimal/`` to ``recipes/<name>/`` and change one part at a time.

The four parts
--------------

A recipe class subclasses ``WeightTrainingRecipe`` from ``reef.recipe``, or ``HarnessEvolutionRecipe`` from
``reef.recipe.harness`` to evolve a harness. For each part, subclass the base class (from ``reef.recipe``) or name a
class that Reef has:

.. list-table::
   :header-rows: 1

   * - Attribute
     - The question that the part answers
     - Base class
     - You implement
   * - ``report``
     - What does a report hold?
     - ``Report``
     - The fields of the dataclass
   * - ``samples``
     - What does a report become for the training?
     - ``ReportSamples``
     - ``make_sample(context)``
   * - ``algorithm``
     - How does a job train?
     - ``WeightAlgorithm``, or ``HarnessAlgorithm`` for a harness
     - ``prepare_job(data, state)`` and the loss, or ``run(job)`` for a harness
   * - ``evaluation``
     - Does Reef accept the new version?
     - ``Evaluation``
     - ``accepts(scores)``

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The four classes that a recipe names, at their steps of the loop. Inference stores the call: nothing to write. Control checks each report with the class report. Control calls make_sample of the class samples. Control makes a job from the samples that wait with the jobs class of the samples: by default the samples as they come. The training service calls the class algorithm: prepare_job and then its loss for a weight recipe, run for a harness recipe. Control commits a version: nothing to write. Reef calls accepts of the class evaluation, which decides whether the version serves. Inference serves it: nothing to write.

The loop calls the parts in this order. The names are short for the real ones:

.. code:: text

   # inference, for each model call
   record = store(call)                                    # the response carries the record's ID: the receipt

   # control, for each report (POST /reef/report)
   report = recipe.report.from_dict(body)                  # 1. report
   store(report)

   # control, for each stored report
   sample = recipe.samples.make_sample(context)            # 2. samples
   store(sample)

   # control, when enough samples wait
   data = JobData(samples)                                 #    the data of a job: the samples as they come
   submit(data)

   # training service, for each job
   signal = recipe.algorithm.prepare_job(data, state)      # 3. algorithm: train or skip, the advantages
   checkpoint = backend.train(data, signal)                #    and the algorithm's loss at each optimizer step

   # control, for each checkpoint
   version = commit(checkpoint)

   # evaluation service, for a recipe whose evaluation reads scores
   scores = run(tasks, version)                            # the score of each evaluation task with the new version

   # control
   if recipe.evaluation.accepts(scores):                   # 4. evaluation
       serve(version)                                      # inference loads it

The report (control)
--------------------

The report type decides which fields a client sends with each report, beside ``references``: the receipts of the
model calls that the report is about.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Report`` (`base.py <../../reef/core/reports/base.py>`__)
   * - Reef calls it
     - In the control service, for each ``POST /reef/report``, before it stores the report
   * - You implement
     - A frozen dataclass. Each field is one field of the report
   * - Input
     - The body of the report. The field ``score`` is the report's ``score``, and every other field is
       ``metadata.<field>``. Reef itself reads ``references``: the receipts of the model calls
   * - Output
     - The parsed report, which the samples class reads as ``context.parsed_report``
   * - Rules
     - A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally
       ``| None``. A field without a default is required. For a rule between fields, override ``validate()``
       and raise ``ReportValidationError``

A report of ``minimal`` must hold a score (`report.py <../../recipes/minimal/report.py>`__):

.. code:: python

   @dataclass(frozen=True)
   class RunReport(Report):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

A report that does not parse gets 400, and the message names the field: ``score is required``.

**Classes that Reef has.** ``ScoredRolloutReport`` requires a score, as ``RunReport`` does. Without a ``report``,
control checks only that a score is a finite number and that the references name stored calls.

The samples (control)
---------------------

The samples class decides what one report, with the model calls of its runs, becomes for the training.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``ReportSamples`` (`reports.py <../../reef/samples/reports.py>`__)
   * - Reef calls it
     - In control, once for each report, when the report and its calls are stored
   * - You implement
     - ``make_sample(context)``
   * - Input
     - ``context``, a ``ReportContext``. ``context.parsed_report`` is the report, ``context.score`` its score,
       and ``context.inferences`` the model calls of the report's runs, oldest first. Each call holds the
       request in ``payload["messages"]`` and the model's answer in ``payload["response"]``
   * - Output
     - A ``Sample``, or ``SkippedReport(reason)`` for a report that trains nothing
   * - Rules
     - The method makes no network call and no model call. It raises ``ValueError`` for a report that breaks
       the recipe's contract

``minimal`` skips a run whose score is below ``min_score``. For every other run it returns the base class's sample:
the run's calls as one trajectory, in which each reply of the model trains
(`samples.py <../../recipes/minimal/samples.py>`__):

.. code:: python

   class PassedRuns(ReportSamples):
       """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
       in the run. A run with a lower score trains nothing."""

       settings_type = PassedRunsSettings
       settings: PassedRunsSettings

       def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
           if context.score is None or context.score < self.settings.min_score:
               return SkippedReport(f"the score {context.score} is below min_score {self.settings.min_score}")
           # The default sample: the run's calls as one trajectory, in which each reply of the model is a trained step.
           return super().make_sample(context)

The dataclass ``PassedRunsSettings`` in the same file declares the setting ``min_score``. The recipe file sets it
as ``recipe.samples.min-score``.

**Classes that Reef has.** ``ReportSamples`` itself makes one trajectory sample of each report. Without
``samples``, a recipe makes no sample of a report. For other shapes of sample, see
`Less common parts <#less-common-parts-of-a-recipe>`__.

The data of a job
~~~~~~~~~~~~~~~~~

A job starts when ``recipe.jobs.job-samples`` samples wait. By default it holds its samples as they come, and the
recipe writes nothing for this step (`distill.py <../../reef/train/jobs/distill.py>`__):

.. code:: python

   def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
       return JobData(data_id, samples)

To arrange the samples, name a class in ``jobs``. TTT-Discover lays one step out as groups of rollouts
(`jobs.py <../../recipes/tttd/jobs.py>`__), and GEPA makes each job one minibatch
(`jobs.py <../../recipes/gepa/jobs.py>`__).

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Jobs`` (`base.py <../../reef/train/jobs/base.py>`__)
   * - Reef calls it
     - In the control service, when ``job-samples`` samples wait, and for the samples that a training request
       names
   * - You implement
     - ``make_job_data(samples, data_id)``
   * - Input
     - ``samples``: the samples of the job, oldest first. ``data_id``: the ID that the result must have
   * - Output
     - A ``JobData``: the samples that the job trains, in the order in which it trains them
   * - Rules
     - The result has the ID ``data_id``. The job uses up every sample of ``samples``, also one that the
       result leaves out

The algorithm (training)
------------------------

The algorithm decides how one job trains. Its base class depends on what a version of the recipe is:

.. list-table::
   :header-rows: 1

   * - A version is
     - Base class
     - Reef calls it, in the training service
     - You implement
   * - Model weights
     - ``WeightAlgorithm`` (`objectives.py <../../reef/train/objectives.py>`__)
     - ``prepare_job`` once for each job, then the loss at each optimizer step
     - ``name``, ``prepare_job(data, state)`` and the loss
   * - A harness tree
     - ``HarnessAlgorithm`` (`contract.py <../../reef/train/harness_backend/contract.py>`__)
     - ``run(job)`` once for each job
     - ``run(job)``, which edits the tree

A ``WeightAlgorithm`` has a name and two parts
(``HarnessAlgorithm``: `A recipe that evolves a harness <#a-recipe-that-evolves-a-harness>`__):

- ``prepare_job(data, state)`` runs once for each job, without a GPU, and reads all the samples of the job. It
  returns a ``TrainingSignal``: ``train`` or ``skip``, the next job's state, metrics, and optionally one advantage
  for each trajectory. The default trains every job without advantages.
- The **loss** runs at each optimizer step, in the training backend, where the model is.

``minimal`` names Reef's ``sft``. SDFT writes ``SdftAlgorithm``: it keeps the default ``prepare_job`` and names two
functions that run on the GPU workers (`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

**The loss on each backend.** An algorithm subclasses the class of its training backend: ``SdftAlgorithm`` is a
``SlimeAlgorithm``.

.. list-table::
   :header-rows: 1

   * - Backend
     - Subclass of ``WeightAlgorithm``
     - How the class gives the loss
   * - Slime, on your GPUs
     - ``SlimeAlgorithm``
     - ``loss`` names your loss function in ``slime/worker.py``, or ``loss_type`` names a loss of Slime
   * - Tinker
     - ``TinkerAlgorithm``
     - ``loss_fn`` names a loss of Tinker, and ``inputs(rows, ...)`` gives the values of each token that the
       loss reads

`Write an algorithm <write-an-algorithm.rst>`__ lists every member of these classes.

**Name the algorithm in the recipe.** The attribute ``algorithm`` takes one of three forms:

.. list-table::
   :header-rows: 1

   * - The recipe writes
     - Meaning
     - Example
   * - A name
     - An algorithm that Reef has
     - ``algorithm = "sft"`` in ``minimal``
   * - One class
     - Your algorithm, for the one backend that the recipe supports
     - ``algorithm = SdftAlgorithm`` in SDFT
   * - One class for each backend
     - Your algorithm, for both backends. The deployment's ``training.backend`` selects the class that runs
     - ``algorithm = (TttdAlgorithm, TttdTinkerAlgorithm)`` in TTT-Discover

Each job names its algorithm in its ``objective`` parameter: the name, or the reference of the class for the
deployment's backend (``recipes.sdft.slime.algorithm:SdftAlgorithm``). The class must be importable where that
backend runs. When the backend has no class of the recipe, the mount fails with 400: for example, SDFT on Tinker.

**Classes that Reef has.** ``sft`` on both backends, and ``slime_dataset`` on Slime: Slime's own rollouts and loss
on a prompt dataset or on tasks.

**Options.** The recipe file sets the algorithm's options under ``recipe.algorithm``. Each job of the algorithm
carries them in its ``algorithm_options`` parameter. A recipe whose ``algorithm`` is ``None`` refuses them.

The evaluation (evaluation)
---------------------------

The evaluation class decides whether Reef accepts a version that training made. It reads the scores of the version
on the evaluation tasks.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Evaluation`` (`evaluation.py <../../reef/core/evaluation.py>`__)
   * - Reef calls it
     - After training made a version. For a class that reads scores, Reef first runs the evaluation tasks with
       the new version
   * - You implement
     - ``accepts(scores)``, and the attribute ``sides``: the versions whose scores the method reads
   * - Input
     - ``scores``, a ``VersionScores``. ``scores.candidate`` holds the score of each evaluation run of the new
       version, and ``scores.mean_score`` is their mean. With the side ``current``, ``scores.current`` holds the
       scores of the version that the new one would replace, on the same tasks
   * - Output
     - ``True``: Reef accepts the version
   * - Rules
     - The method decides from ``scores`` alone. Reef builds the class without arguments

``sides`` says what Reef runs before it asks:

.. list-table::
   :header-rows: 1

   * - ``sides``
     - What Reef runs
     - What ``accepts`` gets
   * - ``()``
     - No task
     - No scores
   * - ``("candidate",)``, the default
     - The evaluation tasks, with the new version
     - ``scores.candidate``
   * - ``("candidate", "current")``
     - The evaluation tasks, with the new version and with the version that it would replace
     - ``scores.candidate`` and ``scores.current``. Only a harness recipe has this side

What an accepted version is, and where the tasks come from, depend on the kind of recipe:

.. list-table::
   :header-rows: 1

   * - Kind of recipe
     - An accepted version
     - A version that is not accepted
     - The evaluation tasks
   * - Weights
     - Serves
     - Is stored, and does not serve
     - The setting ``artifact_evaluation`` of the scenario
       (`scenario settings <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__). The
       evaluation service runs them
   * - Harness
     - Is kept as a new version of the tree
     - Is dropped
     - ``recipe.config.evolution.evaluation`` of the recipe file. The job runs them, after the method

``minimal`` names Reef's ``AlwaysActivate``: no sides, and every version serves at once.

This class accepts a version when its mean score on the evaluation tasks is at least a half
(`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__):

.. code:: python

   class PassingVersions(Evaluation):
       """Accept a new version when its mean score on the evaluation tasks is at least a half."""

       # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
       sides = ("candidate",)

       def accepts(self, scores: VersionScores) -> bool:
           return scores.mean_score is not None and scores.mean_score >= 0.5

**Compare with the current version.** Use ``scores.paired_means()``, not ``mean_score`` against
``current_mean_score``: when a run fails on one side only, those two means cover different tasks.
``paired_means()`` pairs the runs by task and repeat, and drops each pair with a failed run.

It returns ``candidate_mean`` and ``current_mean`` on the remaining pairs, the counts ``paired`` and ``dropped``,
and ``difference`` (``candidate_mean - current_mean``). With no remaining pair, the means and ``difference`` are
None. This class accepts a tree whose paired mean is higher (`test_gepa.py <../../tests/recipes/gepa/test_gepa.py>`__):

.. code:: python

   class BetterMean(Evaluation):
       sides = ("candidate", "current")

       def accepts(self, scores: VersionScores) -> bool:
           means = scores.paired_means()
           return means is not None and means.difference is not None and means.difference > 0

**Classes that Reef has.** Each one is an ``Evaluation``:

.. list-table::
   :header-rows: 1

   * - Class
     - Kind of recipe
     - Sides
     - Accepts
   * - ``AlwaysActivate``
     - Weights
     - None
     - Every version. The default of a weight recipe
   * - ``NeverActivate``
     - Weights
     - None
     - No version. A person selects what serves (`Use Reef <../user-guide/use-reef.rst>`__, step 5)
   * - ``EvaluatedActivation``
     - Weights
     - The candidate
     - A version whose mean score is at least ``min_mean_score``
   * - ``NoEvaluationPolicy``
     - Harness
     - None
     - Every tree
   * - ``FloorPolicy``
     - Harness
     - The candidate
     - A tree whose every task reaches ``floor_score``
   * - ``ComparePolicy``
     - Harness
     - The candidate and the current tree
     - A tree that scores better than the current tree

A recipe file can replace the recipe's class, with its settings: in the ``activation`` section for weights
(`the activation section <../reference/configuration-recipe.rst#the-activation-section>`__), and in
``evolution.evaluation.policy`` for a harness.

Test and run the recipe
-----------------------

``reef.testing.OfflinePipeline`` runs the recipe's parts in memory, with no server, model or GPU. A test makes
calls and reports, then reads the samples and jobs. The ``minimal`` test reports five runs, one of them wrong (`test_minimal_recipe.py <../../tests/recipes/minimal/test_minimal_recipe.py>`__):

.. code:: python

   # The run that failed made no sample. Each sample holds both replies of one run.
   samples = pipeline.samples()
   assert len(samples) == 4
   assert isinstance(samples[0], TrajectorySample)
   replies = [step["message"] for step in samples[0].trajectory["steps"] if step["source"] == "agent"]
   assert replies == ["Let me add them.", "2"]

   # Four samples make one job, which trains the built-in sft algorithm.
   job = pipeline.next_job()
   assert job is not None and len(job.data.samples) == 4
   assert job.parameters == {"objective": "sft"}
   assert pipeline.prepare(job).action == "train"

Run the tests of ``minimal``:

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then run the recipe as `Use Reef <../user-guide/use-reef.rst>`__ does from step 1. To check the deployment file
(``serve.yaml``) without starting a process, print its settings with their sources:

.. code:: bash

   reef serve -c serve.yaml --print-config

Start it with ``reef serve -c serve.yaml`` and mount the recipe file with ``reef scenario mount``. The mount
fails with 400 for a recipe that fails a check, such as an algorithm that the backend cannot run.

**Set the settings of the parts.** Each section of the recipe file sets the settings of one part:

.. list-table::
   :header-rows: 1

   * - Section of the recipe file
     - Sets the settings of
   * - ``recipe.samples``
     - The class ``samples``
   * - ``recipe.jobs``
     - The size of a job, ``job-samples``, and the settings of a ``jobs`` class
   * - ``recipe.algorithm``
     - The class ``algorithm``, through the ``algorithm_options`` parameter of each job of that class
   * - ``activation``
     - Another rule in place of the class ``evaluation``, with the settings of that rule

**Change the recipe of a scenario.** Mount another recipe on it. Reef does not restart: a running job finishes, and the
scenario uses the new recipe from its next job. Over HTTP, send the sections as ``recipe`` of a scenario update, with the service token (`Mount a recipe <../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__):

.. code:: bash

   curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/demo/update \
     -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": {"implementation": "recipes.minimal.recipe:MinimalRecipe",
                     "samples": {"min-score": 1.0}, "jobs": {"job-samples": 4}}}'

A recipe that evolves a harness
-------------------------------

A harness recipe subclasses ``HarnessEvolutionRecipe``. A version is a tree of text files, so the algorithm is a
``HarnessAlgorithm``, which edits the tree. The ``Evaluation`` then decides whether the tree is kept. The training
service runs both in one job.

.. figure:: ../assets/harness-method-step-light.svg
   :alt: One training job from the method's view. Reef writes a workspace: a copy of the head tree, the job's material and the method's state from the last job. The method reads it, calls the services and leaves a tree, its state and its output. Reef then checks the tree, asks the evaluation whether it keeps the tree, and applies the activation rule.
   :width: 100%

   One job of a harness recipe. Reef writes the workspace, the method edits the tree, and the evaluation decides
   whether the tree is kept.

.. list-table::
   :header-rows: 1

   * - Attribute
     - Base class
     - The class that the base recipe names
   * - ``report``
     - ``Report``
     - ``ScoredRolloutReport``: a report holds a score
   * - ``samples``
     - ``ReportSamples``
     - ``TraceSamples``: one reported run is one trace. By default one trace starts one job
   * - ``algorithm``
     - ``HarnessAlgorithm``
     - None: the recipe names it
   * - ``evaluation``
     - ``Evaluation``
     - The class that the recipe file's ``recipe.config.evolution.evaluation.policy`` names: ``compare``,
       ``floor`` or ``none``

**The algorithm of a harness recipe** is a ``HarnessAlgorithm``:

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``HarnessAlgorithm`` (`contract.py <../../reef/train/harness_backend/contract.py>`__)
   * - Reef calls it
     - In the training service: ``run(job)`` once for each job, in a new workspace
   * - You implement
     - ``run(job)``
   * - Input
     - ``job.workspace``, the directories of the job: ``harness/`` is a copy of the tree that serves,
       ``material/`` holds the traces and the tasks of the job, and ``state/`` holds the method's files from the
       job before. ``job.services`` is what Reef runs for the method: the models, the tree check, the evaluation
       and the coding agent
   * - Output
     - The tree that the method leaves in ``harness/``: the candidate. Its files in ``state/`` for the next job,
       and a summary in ``output/``
   * - Rules
     - Write only files that a part of the adapter takes: ``workspace.host()["parts"]`` lists them. An unchanged
       tree skips the job. An exception fails the job, and Reef keeps none of its changes. Take the models and
       the agent from ``job.services``. Wrap trace text in ``untrusted_text``, and keep credentials out of the
       tree

**The evaluation of a harness recipe** (`The evaluation <#the-evaluation-evaluation>`__): the job scores the
class's sides on the tasks of ``evolution.evaluation``, then calls ``accepts``. A subclass of ``ComparePolicy``,
``FloorPolicy`` or ``NoEvaluationPolicy`` sets the recipe's defaults of those settings in ``setting_defaults``
(`policy.py <../../reef/evaluation/harness/policy.py>`__).

A kept tree is a new version, and the ``activation`` rule decides whether it serves. A tree that changes a part
that the adapter marks for review waits for a person.

To test a method, call ``run`` on a ``Workspace.create`` workspace with a canned model, as
`ACE's tests <../../tests/recipes/ace/test_ace.py>`__ do. `Evolve a harness <../user-guide/evolve-your-harness.rst>`__
writes GEPA in full.

Package the recipe
------------------

A recipe is a package with this layout. Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class: the four classes
     report.py            control: the report type
     samples.py           samples: the samples class and its settings
     jobs.py              samples: a jobs class, for a recipe that arranges the samples of a job
     slime/algorithm.py   training on Slime: the algorithm class and its settings
     slime/worker.py      training on Slime: the loss on the GPU workers
     tinker.py            training on Tinker: the algorithm class
     evaluation.py        evaluation: the evaluation class
     examples/<example>/
       serve.yaml         the deployment file: where the recipe runs
       recipe.yaml        the recipe file that the example's scenario mounts
       run.sh             starts reef serve, waits for /healthz, then mounts recipe.yaml
   tests/recipes/<name>/  the recipe's tests

A file exists only when the recipe writes that class itself. A beta recipe is under ``recipes/beta/<name>/``.
The Reef wheel does not include ``recipes/``.

Add each new example deployment file to the list of
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__. It loads the file with the recipe file beside
it mounted.

Less common parts of a recipe
-----------------------------

- **Other shapes of sample.** Override the samples class's ``make_grouping`` for reports that train together,
  such as the rollouts of one prompt (`reports.py <../../reef/samples/reports.py>`__). Subclass ``JudgedSamples``
  to ask a model judge (`judging.py <../../reef/samples/judging.py>`__). For samples without a report, subclass
  ``InferenceSamples`` (`traces.py <../../reef/samples/traces.py>`__), as
  `ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ does, or ``TrajectorySamples`` for one sample of
  each trajectory (`trajectories.py <../../reef/samples/trajectories.py>`__). Reef runs the stage of each base
  around the class; a recipe writes only the samples class.
- **Components.** A deployment declares ``weights`` with a training backend and ``harness`` with a ``harness``
  section. A recipe names the one it trains in ``trained_component``; a ``CompositeRecipe`` binds one recipe to
  each. The mount fails for a component that the deployment does not declare.
- **A task generator.** The recipe ``reef.recipe.generated_tasks:GeneratedTaskRecipe`` trains on tasks that a
  ``TaskGenerator`` makes (`generator.py <../../reef/samples/generated_tasks/generator.py>`__;
  `Generated tasks <../reference/configuration-generated-tasks.rst>`__).
  `SPADE <../../recipes/beta/spade/README.md>`__ is an example.
- **A method without a recipe class.** A recipe file selects ``reef.recipe.harness:HarnessEvolutionRecipe`` and
  names the method in ``recipe.config.evolution.method``. For a method of prompts only, use ``AgentMethod``
  (`agent protocol <../../reef/train/harness_backend/agent/protocol.md>`__).
- **A task scorer and a task collector** of a harness recipe. ``TaskScorer.score(task, result)`` scores each
  evaluation run (`scoring.py <../../reef/evaluation/harness/scoring.py>`__), and
  ``TaskCollector.collect(samples)`` chooses the trace prompts that become evaluation tasks
  (`tasks.py <../../reef/evaluation/harness/tasks.py>`__). A recipe file selects them under
  ``recipe.config.evolution.evaluation``.

Next steps
----------

- Three complete recipes: `SDFT <../user-guide/evolve-your-model.rst>`__ trains weights,
  `GEPA <../user-guide/evolve-your-harness.rst>`__ evolves a harness's rules and skills, and
  `ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ builds a memory.
- `Write an algorithm <write-an-algorithm.rst>`__: your own loss.
- `The recipe file <../reference/configuration-recipe.rst>`__: every key of the ``recipe`` section.
- `Production interfaces <production-interfaces.rst>`__: the training backend, serving runtime, sandbox and store
  contracts.
