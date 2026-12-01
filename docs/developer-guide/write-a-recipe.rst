Write a recipe
==============

A recipe is a Python package that says how Reef trains from an agent's runs.
It names one class for each service whose work the method defines: what a report holds, what a report becomes,
the data of a job, and how a job trains. Reef runs the loop, and calls each class at its step.

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The four classes that a recipe names, at their steps of the loop. Inference stores the call: nothing to write. Control checks each report with the class report. The samples service calls make_sample of the class samples. Control calls make_job_data of the class jobs. The training service calls prepare_job of the class algorithm, and then its loss. Control commits a version, and inference serves it: nothing to write.

This page writes one complete recipe, the recipe with the name ``minimal``, class by class. You will:

#. copy the ``minimal`` recipe and run its test;
#. write the report type (control);
#. write the samples class (samples);
#. choose the jobs class (control);
#. choose the algorithm (training);
#. name the four classes in the recipe class;
#. test the recipe without a GPU;
#. run it.

Each of the steps 2 to 5 has the same parts: what you write, when Reef calls it, the contract, the complete file,
its settings, and what happens without it.

Before you start
----------------

Run the loop once with a recipe that exists: `Use Reef <../user-guide/use-reef.rst>`__.
Steps 1 to 7 need no GPU.

The whole recipe
----------------

A recipe class has four attributes. Each one names a class, and the comment above it says which service calls
that class. This is the ``minimal`` recipe (`recipes/minimal/recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   name: str = "minimal"

   # control: what a report holds. Control refuses a report that this type does not parse.
   report = RunReport
   # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
   samples = PassedRuns
   # control: the data of one job. DistillJobData is the default: a job holds its samples as they come.
   jobs = DistillJobData
   # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
   algorithm = "sft"

The package has one file for each class that the recipe writes itself:

.. code:: text

   recipes/minimal/
     recipe.py       the recipe class: the four attributes
     report.py       control: RunReport, what a report holds
     samples.py      samples: PassedRuns, what a report becomes
     examples/       two deployment files and a client
   tests/recipes/minimal/
     test_minimal_recipe.py

.. list-table::
   :header-rows: 1

   * - Attribute
     - Service
     - Base class
     - You write
     - Step
   * - ``report``
     - control
     - ``ReportBase``
     - The fields of a report
     - `2 <#the-report-control>`__
   * - ``samples``
     - samples
     - ``ReportSamples``
     - ``make_sample(context)``
     - `3 <#the-samples-samples-service>`__
   * - ``jobs``
     - control
     - ``Sample2Job``
     - ``make_job_data(samples, data_id)``
     - `4 <#the-jobs-control>`__
   * - ``algorithm``
     - training
     - ``SlimeAlgorithm``, ``TinkerLoss``
     - ``prepare_job(data, state)`` and the loss
     - `5 <#the-algorithm-training>`__

How Reef runs a recipe
----------------------

The loop belongs to the control service, and it is the same for every recipe. A recipe does not write the loop.
It gives the classes that the loop calls. The names below are short for the real ones:

.. code:: text

   # inference, for each model call
   record = store(call)                                  # the response carries the record's ID: the receipt

   # control, for each report (POST /reef/report)
   report = recipe.report.from_dict(body)                # answers 400 when the body does not parse
   store(report)

   # samples service, for each stored report
   sample = recipe.samples.make_sample(context)          # context holds the report and the calls of its runs
   store(sample)

   # control, in each cycle of a scenario
   if job_samples samples wait:
       data = recipe.jobs.make_job_data(samples, data_id)
       submit(data, {"objective": algorithm.name})       # the job's parameters name the algorithm

   # training service, for each job
   signal = algorithm.prepare_job(data, state)           # train or skip, the advantages, the next state
   checkpoint = backend.train(data, signal)              # the algorithm's loss at each optimizer step

   # control, for each checkpoint
   version = commit(checkpoint)
   if activation_rule.activates(version):                # the deployment's rule; "always" by default
       serve(version)                                    # inference loads it

Two parts of the loop are settings of the deployment, not classes of the recipe: the size of a job
(``recipe.jobs.job-samples``) and the activation rule (`What a recipe does not hold <#what-a-recipe-does-not-hold>`__).

1. Copy the minimal recipe
--------------------------

``recipes/minimal/`` is a complete recipe with two deployment files, a client and a test.
Run its test first:

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then copy ``recipes/minimal/`` to ``recipes/<name>/``, and change one class at a time.

2. The report (control)
-----------------------

**You write** a frozen dataclass that subclasses ``ReportBase``, in ``report.py``.

**Reef calls it** in the control service. Control parses the body of each ``POST /reef/report`` with the class,
before it stores the report.

**Contract.**

- The field ``score`` is the report's top-level ``score``. Every other field is ``metadata.<field>`` of the report.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``.
- A field without a default is required.
- For a rule between fields, override ``validate()`` and raise ``ReportValidationError``.

**The file** (`recipes/minimal/report.py <../../recipes/minimal/report.py>`__):

.. code:: python

   @dataclass(frozen=True)
   class RunReport(ReportBase):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

A type with a field of its own. A client sends it as ``{"metadata": {"passed": true}}``:

.. code:: python

   @dataclass(frozen=True)
   class CheckedReport(ReportBase):
       """A run's score and whether the client's check passed it."""

       passed: bool
       score: float | None = None

**What the client sees.** A report that does not parse gets 400, and the message names the field, such as
``score is required``. ``GET /reef/scenarios/{scenario}/contract`` gives the type as a JSON Schema.

**Without it.** A recipe that names no ``report`` accepts every report: control checks only that the score is a
number and that the references name stored calls.

3. The samples (samples service)
--------------------------------

**You write** a subclass of ``ReportSamples`` with the method ``make_sample``, in ``samples.py``. When the class
has settings, you also write their dataclass.

**Reef calls it** in the samples service: ``make_sample(context)`` once for each report that parsed, when the
report and the calls that it references are stored.

**Contract.**

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``make_sample(context)``
     - Yes
     - Returns the sample of the report, or ``SkippedReport(reason)`` for a report that trains nothing.
       Raises ``ValueError`` for a report that breaks the recipe's contract. Makes no network or model call.
   * - ``settings_type``
     - No
     - The ``PluginSettings`` dataclass of the class's settings. Reef parses the deployment's ``recipe.samples``
       with it, and the class reads the result as ``self.settings``.

``context`` is a ``ReportContext``:

- ``parsed_report``: the report, as the report type parsed it.
- ``score``: the report's score, or ``None``. ``require_score()`` raises for a report without one.
- ``inferences``: the model calls of the runs that the report references, oldest first. Each is an
  ``AgentRecord``: ``payload["messages"]`` is the request, and ``payload["response"]`` the model's answer.
- ``ends``: the last call of each run. The request of a last call holds the whole run.

**The file** (`recipes/minimal/samples.py <../../recipes/minimal/samples.py>`__). The ``minimal`` recipe skips the runs
below a score, and keeps the default sample for the others:

.. code:: python

   @dataclass(frozen=True)
   class PassedRunsSettings(PluginSettings):
       """The settings of ``PassedRuns``, which a deployment sets under ``recipe.samples``."""

       min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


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

**Settings.** Each field of the settings dataclass is one key of ``recipe.samples`` in the deployment file, with a
hyphen for each underscore: ``min_score`` is ``recipe.samples.min-score``. A key that the dataclass does not have
fails the deployment at startup.

**Without it.** A recipe that names no ``samples`` makes no sample, so it trains nothing. Name ``ReportSamples``
itself for one trajectory sample of each report.

**Other shapes of sample** use other members of the same base class:

- Reports that train together, such as the rollouts of one prompt: override ``make_grouping`` and return a
  ``ReportGrouping`` with ``placement`` and ``decide`` (`reports.py <../../reef/samples/reports.py>`__).
- A report that owns its calls, as one scored rollout does: ``exclusive_sources = True``.
- Samples that stay valid after the served model changes, such as SFT targets: ``goes_stale = False``.
- A class that asks a model judge: subclass ``JudgedSamples`` (`judging.py <../../reef/samples/judging.py>`__).
- Samples without a report, such as one sample for each call: subclass ``Record2Sample``
  (`base.py <../../reef/samples/base.py>`__).

4. The jobs (control)
---------------------

**You write** nothing in the ``minimal`` recipe: it names the built-in ``DistillJobData``. A recipe whose job is more
than its samples in order writes a subclass of ``Sample2Job``, in ``jobs.py``.

**Reef calls it** in the control service. When ``job-samples`` samples wait, control calls
``make_job_data(samples, data_id)`` with those samples, oldest first, and submits the result as one job.

**Contract.**

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``make_job_data(samples, data_id)``
     - Yes
     - Returns the ``JobData`` of one job, with the ID ``data_id``.
   * - ``settings_type``
     - No
     - A dataclass that extends ``Sample2JobSettings``, which holds ``job_samples`` and ``buffer_size``.
       Reef parses the deployment's ``recipe.jobs`` with it, and the class reads the result as ``self.settings``.

**The file.** ``DistillJobData`` puts the samples in the job as they come
(`distill.py <../../reef/train/sample2job/distill.py>`__):

.. code:: python

   def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
       return JobData(data_id, samples)

A jobs class of your own, with one setting
(`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__):

.. code:: python

   @dataclass(frozen=True)
   class NewestFirstSettings(Sample2JobSettings):
       """The settings of ``NewestFirst``: whether the newest sample comes first."""

       reverse: bool = config_option(True, help="Put the newest sample first.")


   class NewestFirst(Sample2Job):
       """A job-data stage with settings and no ``from_config`` of its own."""

       settings_type = NewestFirstSettings
       settings: NewestFirstSettings

       def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
           return JobData(data_id, samples[::-1] if self.settings.reverse else samples)

**Settings.** ``recipe.jobs.job-samples`` is the size of a job, and ``recipe.jobs.buffer-size`` the most samples
that one job takes. A weight recipe has no default job size: the deployment sets ``job-samples``.

**Without it.** A recipe that names no ``jobs`` makes no job.

5. The algorithm (training)
---------------------------

**You write** nothing in the ``minimal`` recipe: it names the built-in algorithm ``sft`` by its name. A method with
its own loss writes one algorithm class for each training backend that it supports.

**Reef calls it** in the training service, for each job:

#. ``prepare_job(data, state)`` once, with all the samples of the job and the state that the job before returned.
   It says whether the job trains, and gives the advantage of each sample when the loss reads one.
#. The loss, at each optimizer step of the job.

**Built-in algorithms.** Name one as a string:

.. list-table::
   :header-rows: 1

   * - Name
     - Backends
     - What it trains
   * - ``sft``
     - Slime, Tinker
     - Cross-entropy on each reply of the model that the sample marks as trained. Every job trains.
   * - ``slime_dataset``
     - Slime
     - Slime's own rollouts and loss on a prompt dataset or on tasks
       (`Training configuration <../reference/configuration-training.rst>`__).

**Contract of a class of your own.**

.. list-table::
   :header-rows: 1

   * - Backend
     - Base class
     - Required
     - Optional
   * - Tinker, Spindle
     - ``TinkerLoss``
     - ``name``; ``loss_fn``, the name of a loss of Tinker; ``inputs(rows, base_logprobs, kl_coef)``, the values
       that the loss reads
     - ``prepare_job``; ``supports_multiple_epochs``
   * - Slime
     - ``SlimeAlgorithm``
     - ``name``; ``loss_type``, the ``--loss-type`` of Slime; ``validate_specific_args``
     - ``prepare_job``; ``supports_multiple_epochs``; a settings dataclass for the ``--<name>-*`` flags;
       ``worker_module``, the module of the loss that runs on the GPU workers

``name`` is the algorithm's name. The parameter ``objective`` of each job holds it, and a deployment sets the
algorithm's options under ``recipe.algorithm``.

``prepare_job(data, state)`` returns a ``TrainingSignal``: ``train`` or ``skip``, the next state, metrics, and
optionally one advantage for each trajectory. It does not change its inputs, and it runs without a GPU. The
default trains every job without advantages.

**An algorithm of your own.** This class trains each run with its score as the advantage. It keeps the loss of a
built-in class, and writes only ``prepare_job``
(`test_offline_pipeline.py <../../tests/recipe/test_offline_pipeline.py>`__):

.. code:: python

   class ScoredRuns(ImportanceSamplingLoss):
       """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

       name = "scored"

       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           # The state is what the job before returned: here the count of the jobs.
           jobs = int(state.get("jobs", 0)) + 1
           # One advantage for each trajectory of the job, in the order of the job's data.
           advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
           return TrainingSignal("train", {"jobs": jobs}, {"jobs": jobs}, advantages)

A recipe names the class, or one class for each backend:

.. code:: python

   algorithm = (MyAlgorithm, MyTinkerLoss)

An algorithm with a loss of its own on Slime has two more files, which the
`SDFT example <../user-guide/evolve-your-model.rst>`__ writes in full: ``slime/algorithm.py`` for the class, and
``slime/worker.py`` for the loss on the GPU workers. `Write an algorithm <write-an-algorithm.rst>`__ is the reference of
both base classes.

**Settings.** A deployment sets the algorithm's options under ``recipe.algorithm``. On Slime, the option
``divergence`` of the algorithm ``sdft`` is the flag ``--sdft-divergence``. The backend itself is the deployment's
choice, ``training.backend`` (`Run Reef in production <../user-guide/production.rst#train>`__).

**Without it.** A recipe that names no ``algorithm`` gives a job no algorithm. A job then trains only when the
deployment's ``recipe.config.job-parameters`` or a training request names one in the parameter ``objective``.

6. Name the classes in the recipe class
---------------------------------------

**You write** the recipe class in ``recipe.py``: a frozen dataclass that subclasses ``WeightTrainingRecipe``, with
its ``name`` and the four attributes (`recipes/minimal/recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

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
       # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
       samples = PassedRuns
       # control: the data of one job. DistillJobData is the default: a job holds its samples as they come.
       jobs = DistillJobData
       # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
       algorithm = "sft"

**Reef finds it** by the reference that a deployment file gives: ``recipe.implementation`` is
``<package>.<module>:<Class>``. No other registration exists. ``reef serve`` imports the package from the directory
of the deployment file or a parent directory, or as an installed package. Reef loads the four classes when
``reef serve`` starts: a class that does not import, or an ``algorithm`` that is no algorithm class, stops the
deployment at startup with a message that names it.

Each section of the deployment file configures the class of the attribute with the same name:

.. list-table::
   :header-rows: 1

   * - Deployment section
     - Configures
     - Parsed by
   * - ``recipe.samples``
     - The class ``samples``
     - Its ``settings_type``
   * - ``recipe.jobs``
     - The class ``jobs``
     - Its ``settings_type``
   * - ``recipe.algorithm``
     - The class ``algorithm``
     - The class's settings, as the flags ``--<name>-*`` on Slime
   * - ``recipe.config``
     - The recipe class
     - Its ``config_field`` fields, such as ``training-mode``

7. Test the recipe without a GPU
--------------------------------

``reef.testing.OfflinePipeline`` runs the recipe's classes in memory, with no server, model or GPU.
``from_deployment`` loads a deployment file as ``reef serve`` does. Each call of the test is the work of one
service. The test of the ``minimal`` recipe
(`test_minimal_recipe.py <../../tests/recipes/minimal/test_minimal_recipe.py>`__):

.. code:: python

   @pytest.mark.unit
   def test_a_run_trains_only_when_its_check_passes(environment) -> None:
       pipeline = OfflinePipeline.from_deployment(EXAMPLE)
       for run in range(5):
           question = {"role": "user", "content": f"What is {run} + 2?"}
           first = pipeline.call([question], "Let me add them.")
           # The last run gives a wrong answer.
           answer = str(run + 2) if run < 4 else "0"
           last = pipeline.call(
               [question, {"role": "assistant", "content": "Let me add them."}, {"role": "user", "content": "Go on."}],
               answer,
           )
           # The client reports the last call of the run, with the score of its check.
           pipeline.report([last], score=1.0 if answer == str(run + 2) else 0.0)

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
       assert pipeline.prepare(job, "tinker").action == "train"

       # Control refuses a report without a score, as RunReport requires one.
       with pytest.raises(ReportValidationError, match="score is required"):
           pipeline.report([first])

.. list-table::
   :header-rows: 1

   * - Call of the test
     - Service
     - Class of the recipe
   * - ``call(messages, reply)``
     - inference
     - None: it records one model call and returns its receipt
   * - ``report(references, score=..., metadata=...)``
     - control
     - ``report``. It raises ``ReportValidationError`` where control answers 400
   * - ``samples()``
     - samples
     - ``samples``
   * - ``next_job()``
     - control
     - ``jobs``
   * - ``prepare(job, backend)``
     - training
     - ``algorithm``: its ``prepare_job``. The loss does not run

8. Run it
---------

A deployment file selects the recipe by its class, and sets the settings of its classes in the same section
(`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step.
       job-samples: ${training.config.global_batch_size}

Check the file. The command prints each setting with its source, and starts no process:

.. code:: bash

   reef serve -c serve.yaml --print-config

Then follow `Use Reef <../user-guide/use-reef.rst>`__ from step 1 with your file.
In a `split deployment <../user-guide/production.rst#split-the-services>`__, the control, samples, training and inference
processes each import the recipe's package.

What a recipe does not hold
---------------------------

A recipe holds the method. The deployment holds where and how the method runs:

.. list-table::
   :header-rows: 1

   * - Choice
     - Where it is set
     - Default
   * - Whether a new version serves
     - The ``activation`` section: ``always``, ``never``, ``evaluated``, or the reference of your own
       ``ActivationRule`` class (`the activation section <../reference/configuration-recipe.rst#the-activation-section>`__)
     - ``always``
   * - The training backend
     - ``training.backend`` (`Training backends <production-interfaces.rst#training-backend>`__)
     - Slime
   * - The engine that serves the model
     - ``inference`` (`Serving runtimes <production-interfaces.rst#serving-runtime>`__)
     - SGLang on this host's GPUs
   * - The stores
     - ``storage``
     - SQLite and local directories

`Production interfaces <production-interfaces.rst>`__ gives the contract of each of these parts.

A recipe that evolves a harness
-------------------------------

A harness recipe has the same form. It subclasses ``HarnessEvolutionRecipe``, whose ``algorithm`` is a ``Method``
class, and it names one more class, ``evaluation``: the policy that decides whether the tree of a step is kept.
The training service runs both in one job: first the method, then the policy on the method's tree.

.. list-table::
   :header-rows: 1

   * - Attribute
     - Service
     - Base class
     - Default
   * - ``report``
     - control
     - ``ReportBase``
     - ``ScoredRolloutReport``
   * - ``samples``
     - samples
     - ``ReportSamples``
     - ``TraceSamples``: one reported run is one trace
   * - ``jobs``
     - control
     - ``Sample2Job``
     - ``TraceJobData``: one trace starts one step
   * - ``algorithm``
     - training
     - ``Method``
     - None: the recipe names it
   * - ``evaluation``
     - training, after the method
     - ``PublicationPolicy``
     - The deployment's ``evolution.evaluation.policy``

.. figure:: ../assets/harness-method-step-light.svg
   :alt: One training job from the method's view. Reef writes a workspace: a copy of the head tree, the job's material and the method's state from the last job. The method reads it, calls the services and leaves a tree, its state and its output. Reef then checks the tree, runs the publication policy and applies the activation rule.
   :width: 100%

   One job of a harness recipe. Reef writes the workspace, the method edits the tree, and the policy decides
   whether the tree is kept.

The classes that a harness recipe writes:

- **The method** (``algorithm``): a ``Method`` subclass with ``run(job)``. The training service calls it once for
  each job, in a new workspace. It edits the tree in ``job.workspace``, and takes what runs from ``job.services``:
  the models, the tree check, the evaluation and the coding agent. Set ``runs_agent = True`` to use the coding
  agent. Contract: `contract.py <../../reef/train/harness_backend/contract.py>`__ and
  `workspace.py <../../reef/train/harness_backend/workspace.py>`__. A method that is only prompts uses
  ``AgentMethod`` and its `agent protocol <../../reef/train/harness_backend/agent/protocol.md>`__.
- **The publication policy** (``evaluation``): a subclass of ``ComparePolicy``, ``FloorPolicy`` or
  ``NoEvaluationPolicy``. ``setting_defaults`` gives the class's own defaults of the ``evolution.evaluation``
  settings, and ``decide(candidate, evaluation)`` says whether the job keeps the tree. Contract:
  `policy.py <../../reef/evaluation/harness/policy.py>`__. A deployment that sets another policy name gets the
  built-in policy of that name.
- **A task scorer**: ``TaskScorer.score(task, result)`` scores each evaluation run. A deployment selects it in
  ``recipe.config.evolution.evaluation.scorer``. Contract:
  `scoring.py <../../reef/evaluation/harness/scoring.py>`__.
- **A task collector**: ``TaskCollector.collect(samples)`` chooses the trace prompts that become evaluation tasks,
  when ``evolution.evaluation.collect_failures`` is true. A deployment selects it in
  ``recipe.config.evolution.evaluation.collector``. Contract:
  `tasks.py <../../reef/evaluation/harness/tasks.py>`__.

Rules of a method:

- Write only files that a part of the adapter takes; ``workspace.host()["parts"]`` lists them.
- An unchanged or invalid tree skips the job. An exception fails it, and Reef keeps none of its changes.
- ``workspace.step`` counts ended jobs, failed ones included, plus one. A retry keeps its step: ignore history at or
  after it.
- Wrap trace text in ``untrusted_text``, and keep credentials out of tree files.

A method without a recipe class of its own runs with the base class: the deployment selects
``reef.recipe.harness:HarnessEvolutionRecipe`` and names the method in ``recipe.config.evolution.method``.
To test a method, call ``run`` on a ``Workspace.create`` workspace with a canned model, as
`ACE's tests <../../tests/recipes/ace/test_ace.py>`__ do.

`Evolve a harness <../user-guide/evolve-your-harness.rst>`__ (GEPA) and
`its memory example <../user-guide/evolve-your-harness-memory.rst>`__ (ReasoningBank) each write a harness recipe in
full.

Less common parts of a recipe
-----------------------------

- **Components.** A recipe whose versions hold more than weights or a harness tree overrides
  ``Recipe.build_components(scenario)``. It returns a ``ComponentSpec`` for each named part of a version: how Reef
  checks it, whether it takes imports, what a client pulls, and whether inference loads it
  (`components.py <../../reef/artifact/components.py>`__). Build the declaration from the recipe's configuration
  alone.
- **A task generator.** The built-in recipe ``reef.recipe.generated_tasks:GeneratedTaskRecipe`` trains on tasks
  that a ``TaskGenerator`` makes. A deployment selects the generator in ``recipe.samples.generator``. The samples
  service calls ``generate``, then ``validate`` for each task, and ``record_results`` after the rollouts
  (`generator.py <../../reef/recipe/generated_tasks/generator.py>`__;
  `Generated tasks <../reference/configuration-generated-tasks.rst>`__). `SPADE <../../recipes/beta/spade/README.md>`__
  is an example.

Package the recipe
------------------

A recipe is a package with this layout. Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class: one attribute for each service
     report.py            control: the report type
     samples.py           samples: the samples class and its settings
     jobs.py              control: the jobs class and its settings
     slime/algorithm.py   training on Slime: the algorithm class and its settings
     slime/worker.py      training on Slime: the loss on the GPU workers
     tinker.py            training on Tinker: the algorithm class
     examples/<example>/
       serve.yaml         a deployment of the recipe
   tests/recipes/<name>/  the recipe's tests

A file exists only when the recipe writes that class itself. A beta recipe is under ``recipes/beta/<name>/``.
The Reef wheel does not include ``recipes/``.
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__ checks each deployment file under ``recipes/``;
add a new deployment file to its list of examples.

Next steps
----------

- Three worked examples, each from the method's ideas to the class and the function that runs each idea:
  `SDFT <../user-guide/evolve-your-model.rst>`__ trains weights, `GEPA <../user-guide/evolve-your-harness.rst>`__
  evolves the rules and skills of a harness, and
  `ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ builds a memory.
- `Production interfaces <production-interfaces.rst>`__: the contract of the training backend, the serving runtime,
  the sandbox, the stores and the harness adapter.
- `Recipe configuration <../reference/configuration-recipe.rst>`__: the keys of the ``recipe`` section.
- `The recipes that ship <../user-guide/recipes.rst>`__: what each one trains.
