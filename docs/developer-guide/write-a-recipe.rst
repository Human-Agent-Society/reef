Write a recipe
==============

A recipe says how Reef learns from an agent's runs. Reef runs the same loop for every recipe. At four steps of the
loop, it calls a class of the recipe. So a recipe is four classes. For each class, this page gives the base class,
the rules of a subclass, the data that the class reads and returns, and notes.

The example on this page is the recipe ``minimal`` (`recipes/minimal/ <../../recipes/minimal/recipe.py>`__). It
fine-tunes the model on the agent runs that pass a check.

The loop and the four classes
-----------------------------

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The four classes of a recipe at their steps of the loop. Control parses each report with the class report. The samples service calls make_sample of the class samples. The training service calls the class algorithm. Control calls accepts of the class evaluation, which decides whether the new version serves.

.. list-table::
   :header-rows: 1

   * - Step
     - Attribute
     - Base class
     - You implement
     - Service that calls it
   * - 1. A report arrives
     - ``report``
     - ``Report``
     - The fields of a dataclass
     - control
   * - 2. A report becomes a sample
     - ``samples``
     - ``ReportSamples``
     - ``make_sample(context)``
     - samples
   * - 3. A job trains
     - ``algorithm``
     - ``WeightAlgorithm`` or ``HarnessAlgorithm``
     - ``prepare_job`` and the loss, or ``run(job)``
     - training
   * - 4. A new version waits
     - ``evaluation``
     - ``Evaluation``
     - ``accepts(scores)``
     - control, with scores from the evaluation service

Control queues the work of the other services. The samples, training and evaluation services take that work
from their queues (`Services <../reference/services.rst>`__). The loop, with the names shortened:

.. code:: text

   # inference, for each model call
   record = store(call)                                  # the response carries the record's ID: the receipt

   # control, for each POST /reef/report
   report = recipe.report.from_dict(body)                # 1. report
   store(report); queue(samples)

   # samples service, for each stored report
   sample = recipe.samples.make_sample(context)          # 2. samples
   store(sample)

   # control, when recipe.jobs.job-samples samples wait
   data = recipe.jobs.make_job_data(samples, data_id)    #    default: the samples as they come
   queue(jobs, data)

   # training service, for each job
   signal = recipe.algorithm.prepare_job(data, state)    # 3. algorithm: train or skip, and the advantages
   checkpoint = backend.train(data, signal)              #    the algorithm's loss at each optimizer step

   # control, for each checkpoint
   version = commit(checkpoint)
   scores = queue(evaluations, version)                  # only when the evaluation class reads scores
   if recipe.evaluation.accepts(scores):                 # 4. evaluation
       serve(version)

The recipe class names the four classes. It subclasses ``WeightTrainingRecipe``, or ``HarnessEvolutionRecipe`` for a
recipe that evolves a harness. For each attribute, you write a subclass of the base class or name a class that Reef
has. This is the whole ``minimal`` recipe (`recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   name: str = "minimal"

   # control: what a report holds. Control refuses a report that this type does not parse.
   report = RunReport
   # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
   samples = PassedRuns
   # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
   algorithm = "sft"
   # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
   evaluation = AlwaysActivate

``RunReport`` and ``PassedRuns`` are classes of ``minimal``. ``"sft"`` and ``AlwaysActivate`` are classes that Reef
has.

1. Report
---------

.. code:: text

   @dataclass(frozen=True)
   class Report:                        # reef/core/reports/base.py
       def validate(self) -> None: ...  # optional: rules between fields

**Rules**

- Write a frozen dataclass. Each field is one field of the report body.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``.
- A field without a default is required.
- For a rule between fields, override ``validate()`` and raise ``ReportValidationError``.

**Data**

The client sends the report body to ``POST /reef/report``. Control maps the body to the fields:

.. list-table::
   :header-rows: 1

   * - Body key
     - Field
   * - ``score``
     - The field ``score``
   * - ``metadata.<field>``
     - Every other field
   * - ``references``
     - No field. Reef reads it: the receipts of the model calls that the report is about

A body that does not parse gets 400, and the message names the field, for example ``score is required``. The parsed
report goes to the samples class as ``context.parsed_report``.

**Example** (`report.py <../../recipes/minimal/report.py>`__)

.. code:: python

   class RunReport(Report):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

**Notes**

- Reef has ``ScoredRolloutReport``, which holds a required score, as ``RunReport`` does.
- A recipe that names no ``report`` gets only the checks that every report gets: a score is a finite number, and the
  references name stored calls.

2. Samples
----------

.. code:: text

   class ReportSamples:                 # reef/samples/reports.py
       settings_type = NoSettings       # optional: a dataclass that recipe.samples fills
       def make_sample(self, context: ReportContext) -> Sample | SkippedReport: ...

**Rules**

- Override ``make_sample``. The samples service calls it once for each report, after the report and its calls are
  stored.
- Return ``SkippedReport(reason)`` for a valid report that trains nothing.
- Raise ``ValueError`` for a report that breaks the recipe's contract.
- Make no network call and no model call.
- The default ``make_sample`` returns the report's calls as one trajectory. Each reply of the model is a step that
  trains.

**Data**

``context`` is a ``ReportContext``: one report and the model calls of the runs that it scores.

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Meaning
   * - ``report``
     - ``AgentRecord``
     - The stored report. ``report.payload`` is its body, and ``report.references`` its receipts
   * - ``score``
     - ``float | None``
     - The report's ``score``
   * - ``parsed_report``
     - ``Report | None``
     - The report, parsed with the class ``report``. None when the recipe names no ``report``
   * - ``inferences``
     - ``tuple[AgentRecord, ...]``
     - Every model call of the report's runs, oldest first. In each call, ``payload["messages"]`` is the request and
       ``payload["response"]`` the model's answer
   * - ``ends``
     - ``tuple[AgentRecord, ...]``
     - The last call of each run. Its request holds the whole run

A ``Sample`` is one of two types (`job_data.py <../../reef/core/job_data.py>`__):

- ``TrajectorySample``: an ATIF document in ``trajectory``. Its
  ``steps`` are the turns of the run. ``group_id`` puts samples in one comparison group, and
  ``source_agent_record_ids`` names the calls that the sample came from. The training backend renders the tokens.
- ``TaskSample``: a task directory in ``task_path``, for a recipe whose training rolls the task out.

**Example** (`samples.py <../../recipes/minimal/samples.py>`__)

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

``PassedRunsSettings`` declares ``min_score``, and the recipe file sets it as ``recipe.samples.min-score``.

**Notes**

- Reports that train together, such as the rollouts of one prompt: override ``make_grouping``
  (`reports.py <../../reef/samples/reports.py>`__).
- A model judge: subclass ``JudgedSamples`` (`judging.py <../../reef/samples/judging.py>`__).
- Samples without a report, such as one sample for each run that ends: subclass ``InferenceSamples``
  (`traces.py <../../reef/samples/traces.py>`__) or ``TrajectorySamples``
  (`trajectories.py <../../reef/samples/trajectories.py>`__).
- A recipe that names no ``samples`` makes no sample.

The job data
~~~~~~~~~~~~

The samples wait in the sample store. When ``recipe.jobs.job-samples`` samples wait, control makes one job of them.
By default the job holds the samples as they come, and the recipe writes nothing for this step. To arrange the
samples of a job, name a class in the attribute ``jobs``:

.. code:: text

   class Jobs:                          # reef/train/jobs/base.py
       def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData: ...

**Rules**

- ``samples`` are the samples of the job, oldest first. The job uses up every one of them, also one that the result
  leaves out.
- Return a ``JobData`` with the ID ``data_id``. Its ``samples`` are the samples that the job trains, in training order.

**Notes**

- TTT-Discover lays one step out as groups of rollouts (`jobs.py <../../recipes/tttd/jobs.py>`__).
- GEPA makes each job one minibatch (`jobs.py <../../recipes/gepa/jobs.py>`__).

3. Algorithm
------------

The algorithm says how one job trains. This section is for a recipe whose version is model weights. For a harness
recipe, see `A recipe that evolves a harness`_.

.. code:: text

   class WeightAlgorithm:               # reef/train/objectives.py
       name: str                        # required: the algorithm's name
       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal: ...
       # and the loss, in the form of the training backend (see the notes)

**Rules**

- ``prepare_job`` runs once for each job, before the training. It reads all the samples of the job.
- The default ``prepare_job`` trains every job, without advantages.
- ``prepare_job`` changes neither argument. It reads no model and no GPU.
- The loss runs at each optimizer step, in the training backend, where the model is.
- Subclass the class of your backend, ``SlimeAlgorithm`` or ``TinkerAlgorithm``, not ``WeightAlgorithm`` itself.

**Data**

.. list-table::
   :header-rows: 1

   * - Value
     - Type
     - Meaning
   * - ``data``
     - ``JobData``
     - ``data.data_id`` is the job's ID, and ``data.samples`` the samples that the job trains
   * - ``state``
     - ``Mapping``
     - The ``next_algorithm_state`` of the job before. Empty for the first job
   * - Return
     - ``TrainingSignal``
     - ``action``: ``"train"`` or ``"skip"``. ``next_algorithm_state``: the state for the next job. ``metrics``: the
       values that the job reports. ``advantages``: one value for each trajectory, in the order of ``data``, or None

**Example**

``minimal`` names ``"sft"``, which Reef has. SDFT writes its own class. It keeps the default ``prepare_job`` and names
two functions that run on the GPU workers (`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

**Notes**

- How a class gives the loss depends on the backend:

  .. list-table::
     :header-rows: 1

     * - Backend
       - Base class
       - The loss
     * - Slime, on your GPUs
       - ``SlimeAlgorithm``
       - ``loss`` names your function in ``slime/worker.py``, or ``loss_type`` names a loss of Slime
     * - Tinker
       - ``TinkerAlgorithm``
       - ``loss_fn`` names a loss of Tinker, and ``inputs(rows, ...)`` gives the values that it reads

- The attribute ``algorithm`` takes a name of a class that Reef has (``"sft"``), one class (``SdftAlgorithm``), or one
  class for each backend (``(TttdAlgorithm, TttdTinkerAlgorithm)``). The deployment's ``training.backend`` selects the
  class that runs. When the backend has no class of the recipe, Reef refuses to mount the recipe (400).
- The training backend imports the class by its ``package.module:Class`` reference, so the class must be importable
  where the backend runs.
- Reef has ``sft`` on both backends, and ``slime_dataset`` on Slime: Slime's own rollouts and loss on a prompt dataset.
- ``recipe.algorithm`` of the recipe file sets the algorithm's options. Each job carries them as
  ``algorithm_options``.
- `Write an algorithm <write-an-algorithm.rst>`__ lists every member of ``WeightAlgorithm``, ``SlimeAlgorithm`` and
  ``TinkerAlgorithm``. `Evolve a model <../user-guide/evolve-your-model.rst>`__ writes the SDFT loss in full.

4. Evaluation
-------------

.. code:: text

   class Evaluation:                    # reef/core/evaluation.py
       sides: tuple[str, ...] = ("candidate",)   # the versions whose scores accepts reads
       def accepts(self, scores: VersionScores) -> bool: ...

**Rules**

- Return True to accept the new version. A weight version that is accepted serves. One that is not accepted is
  stored and does not serve.
- Decide from ``scores`` alone. Reef builds the class without arguments.
- ``sides`` is ``()``, ``("candidate",)`` or ``("candidate", "current")``. Before it calls ``accepts``, Reef runs the
  evaluation tasks with each side. With ``()``, no task runs.

**Data**

``scores`` is a ``VersionScores``:

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``candidate``
     - The scores of the new version: ``RolloutScores``, one tuple of ``RolloutScore`` for each task. A score's
       ``value`` is None when the run failed
   * - ``current``
     - The same, for the version that the new one would replace. Only with the side ``current``
   * - ``mean_score``, ``current_mean_score``
     - The mean of each side over its own scored runs
   * - ``paired_means()``
     - The means of both sides over the runs that both scored, and their ``difference``. Use it to compare two
       versions: the two plain means can cover different tasks

**Example**

``minimal`` names ``AlwaysActivate``, which has no sides and accepts every version. This class accepts a version
whose mean score on the evaluation tasks is at least a half
(`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__):

.. code:: python

   class PassingVersions(Evaluation):
       """Accept a new version when its mean score on the evaluation tasks is at least a half."""

       # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
       sides = ("candidate",)

       def accepts(self, scores: VersionScores) -> bool:
           return scores.mean_score is not None and scores.mean_score >= 0.5

**Notes**

- Classes that Reef has:

  .. list-table::
     :header-rows: 1

     * - Class
       - Recipe
       - Sides
       - Accepts
     * - ``AlwaysActivate``
       - Weights
       - None
       - Every version. The default of a weight recipe
     * - ``NeverActivate``
       - Weights
       - None
       - No version. A person selects what serves
     * - ``EvaluatedActivation``
       - Weights
       - Candidate
       - A version whose mean score is at least ``min_mean_score``
     * - ``NoEvaluationPolicy``
       - Harness
       - None
       - Every tree
     * - ``FloorPolicy``
       - Harness
       - Candidate
       - A tree whose every task reaches ``floor_score``
     * - ``ComparePolicy``
       - Harness
       - Candidate and current
       - A tree that scores better than the current tree

- The tasks of a weight recipe are the scenario's ``artifact_evaluation`` setting
  (`scenario settings <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__). The evaluation
  service runs them.
- The ``activation`` section of the recipe file can name another class in place of the recipe's
  (`the activation section <../reference/configuration-recipe.rst#the-activation-section>`__).

A recipe that evolves a harness
-------------------------------

A harness recipe subclasses ``HarnessEvolutionRecipe``. A version is a tree of text files, not weights. The four
classes stay. Two of them differ:

- The algorithm is a ``HarnessAlgorithm``. It edits the tree.
- The evaluation runs inside the training job, after the algorithm. An accepted tree is kept as a new version, and
  one that is not accepted is dropped.

.. code:: text

   class HarnessAlgorithm:              # reef/train/harness_backend/contract.py
       def run(self, job: HarnessJob) -> None: ...

**Rules**

- ``run`` is called once for each job, in a new workspace.
- Write only the files that a part of the adapter takes: ``workspace.host()["parts"]`` lists them.
- An unchanged tree skips the job. An exception fails the job, and Reef keeps none of its changes.
- Take the models and the coding agent from ``job.services``. Wrap trace text in ``untrusted_text``. Keep credentials
  out of the tree.

**Data**

.. list-table::
   :header-rows: 1

   * - Directory of ``job.workspace``
     - Holds
   * - ``harness/``
     - A copy of the tree that serves. What the method leaves here is the candidate
   * - ``material/``
     - The traces and the tasks of the job
   * - ``state/``
     - The method's files from the job before. What the method leaves here goes to the next job
   * - ``output/``
     - The method's summary of the job

**Notes**

- The base recipe names ``ScoredRolloutReport`` and ``TraceSamples``: one reported run is one trace, and by default
  one trace starts one job.
- ``recipe.config.evolution.evaluation`` of the recipe file sets the tasks and the policy: ``compare``, ``floor`` or
  ``none``.
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__ writes GEPA in full, and
  `its memory example <../user-guide/evolve-your-harness-memory.rst>`__ writes ReasoningBank. To test a method, call
  ``run`` on a ``Workspace.create`` workspace with a canned model, as `ACE's tests <../../tests/recipes/ace/test_ace.py>`__
  do.

Notes
-----

The recipe file
~~~~~~~~~~~~~~~

A scenario mounts a recipe file. ``recipe.implementation`` selects the recipe class, and the
other sections set the settings of its classes
(`recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4

.. list-table::
   :header-rows: 1

   * - Section
     - Sets
   * - ``recipe.samples``
     - The settings of the class ``samples``
   * - ``recipe.jobs``
     - ``job-samples``, and the settings of a ``jobs`` class
   * - ``recipe.algorithm``
     - The options of the algorithm, as ``algorithm_options`` of each job
   * - ``activation``
     - Another evaluation class, with its settings

Test and run
~~~~~~~~~~~~

The test of ``minimal`` runs the classes in memory, with no server and no GPU:

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then mount the recipe file on a scenario of a running deployment. Reef checks the recipe and answers 400 for one that
fails a check. Mount another recipe at any time: a running job finishes, and the next job uses the new recipe.

.. code:: bash

   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

`Use Reef <../user-guide/use-reef.rst>`__ runs this recipe from the start, and
`The recipe file <../reference/configuration-recipe.rst>`__ lists every key.

Package layout
~~~~~~~~~~~~~~

Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required. A file exists only when the
recipe writes that class itself:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class
     report.py            the report class
     samples.py           the samples class and its settings
     jobs.py              a jobs class
     slime/algorithm.py   the algorithm class for Slime
     slime/worker.py      the loss on Slime's GPU workers
     tinker.py            the algorithm class for Tinker
     evaluation.py        the evaluation class
     examples/<example>/  serve.yaml (the deployment), recipe.yaml (the recipe file) and run.sh
   tests/recipes/<name>/  the recipe's tests

A beta recipe is under ``recipes/beta/<name>/``. The Reef wheel does not include ``recipes/``. Add a new deployment
file to the examples of `test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__.

Less common parts
~~~~~~~~~~~~~~~~~

- A recipe for each component: a ``CompositeRecipe`` binds one recipe to each component that the deployment declares.
  ``trained_component`` names the component that a recipe trains.
- A task generator: ``reef.recipe.generated_tasks:GeneratedTaskRecipe`` trains on tasks that a ``TaskGenerator`` makes
  (`Generated tasks <../reference/configuration-generated-tasks.rst>`__). `SPADE <../../recipes/beta/spade/README.md>`__
  is an example.
- A harness method without a recipe class: select ``reef.recipe.harness:HarnessEvolutionRecipe`` and name the method in
  ``recipe.config.evolution.method``. A method that is only prompts uses ``AgentMethod``.
- A task scorer and a task collector of a harness recipe: ``TaskScorer.score(task, result)`` scores each evaluation
  run, and ``TaskCollector.collect(samples)`` chooses the trace prompts that become evaluation tasks.

More
~~~~

Three complete recipes: `SDFT <../user-guide/evolve-your-model.rst>`__ trains weights,
`GEPA <../user-guide/evolve-your-harness.rst>`__ evolves a harness, and
`ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ builds a memory.
`The recipes that ship <../user-guide/recipes.rst>`__ lists what each recipe trains.
