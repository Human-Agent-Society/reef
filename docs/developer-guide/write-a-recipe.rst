Write a recipe
==============

A recipe says how Reef learns from an agent's runs. Reef runs the same loop for every recipe, and at five steps
of the loop it calls a class of the recipe. So a recipe is five classes, one for each of these steps. Each class
has a base class, and the base class says what you implement:

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The five classes that a recipe names, at their steps of the loop. Inference stores the call: nothing to write. Control checks each report with the class report. The samples service calls make_sample of the class samples. Control calls make_job_data of the class jobs. The training service calls prepare_job of the class algorithm, and then its loss. Control commits a version: nothing to write. The class evaluation decides whether the version serves. Inference serves it: nothing to write.

.. list-table::
   :header-rows: 1

   * - Attribute
     - The question that the class answers
     - Base class
     - You implement
   * - ``report``
     - What does a report hold?
     - ``ReportBase``
     - The fields of the dataclass
   * - ``samples``
     - What does a report become for the training?
     - ``ReportSamples``
     - ``make_sample(context)``
   * - ``jobs``
     - Which samples train together in one job?
     - ``Sample2Job``
     - ``make_job_data(samples, data_id)``
   * - ``algorithm``
     - How does a job train?
     - ``Algorithm``
     - ``prepare_job(data, state)`` and the loss
   * - ``evaluation``
     - Does the new version serve?
     - ``ActivationRule``
     - ``activates(made)``

The recipe itself is a subclass of ``WeightTrainingRecipe``, and ``reef.recipe`` exports it with the five base
classes. For each class you either write a subclass of the base class, or name a class that Reef has. This page
defines the five classes one by one. Each section has the same parts: the definition of the class, the example, and the
classes that Reef has. The example is the recipe with the name ``minimal``
(`recipes/minimal/ <../../recipes/minimal/recipe.py>`__): it fine-tunes the model on the agent runs that pass a
check. The page shows the core code, and each section names the file that holds the complete code.
`Use Reef <../user-guide/use-reef.rst>`__ runs this recipe.

The recipe class
----------------

The recipe class names the five classes. This is the whole ``minimal`` recipe
(`recipe.py <../../recipes/minimal/recipe.py>`__):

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
   # evaluation: every new version serves at once. The deployment's activation section can name another rule.
   evaluation = AlwaysActivate

``minimal`` writes two of the five classes itself, ``RunReport`` and ``PassedRuns``. The other three are classes
that Reef has.

The loop calls the classes in this order. The names are short for the real ones:

.. code:: text

   # inference, for each model call
   record = store(call)                                    # the response carries the record's ID: the receipt

   # control, for each report (POST /reef/report)
   report = recipe.report.from_dict(body)                  # 1. report
   store(report)

   # samples service, for each stored report
   sample = recipe.samples.make_sample(context)            # 2. samples
   store(sample)

   # control, when enough samples wait
   data = recipe.jobs.make_job_data(samples, data_id)      # 3. jobs
   submit(data)

   # training service, for each job
   signal = recipe.algorithm.prepare_job(data, state)      # 4. algorithm: train or skip, the advantages
   checkpoint = backend.train(data, signal)                #    and the algorithm's loss at each optimizer step

   # control, for each checkpoint
   version = commit(checkpoint)
   if recipe.evaluation.activates(version):                # 5. evaluation: serve it at once?
       serve(version)                                      # inference loads it

   # evaluation service, for each version, when the scenario has evaluation tasks
   evaluation = run(tasks, version)                        # the score of each task with the new version
   if recipe.evaluation.activates_evaluated(version, evaluation):
       serve(version)                                      # 5. evaluation: serve it after its scores?

1. The report (control)
-----------------------

The report type says which fields a client sends with each report.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``ReportBase`` (`base.py <../../reef/core/reports/base.py>`__)
   * - Reef calls it
     - In the control service, for each ``POST /reef/report``, before it stores the report
   * - You implement
     - A frozen dataclass. Each field is one field of the report
   * - Input
     - The body of the report. The field ``score`` is the report's ``score``, and every other field is
       ``metadata.<field>``
   * - Output
     - The parsed report, which the samples class reads as ``context.parsed_report``
   * - Rules
     - A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally
       ``| None``. A field without a default is required. For a rule between fields, override ``validate()``
       and raise ``ReportValidationError``

**The example** (`report.py <../../recipes/minimal/report.py>`__). A report of ``minimal`` must hold a score:

.. code:: python

   @dataclass(frozen=True)
   class RunReport(ReportBase):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

A report that does not parse gets 400, and the message names the field: ``score is required``.

**Classes that Reef has.** ``ScoredRolloutReport`` holds a required score, as ``RunReport`` does. A recipe that
names no ``report`` accepts every report.

2. The samples (samples service)
--------------------------------

The samples class turns one report, with the model calls of its runs, into one training sample.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``ReportSamples`` (`reports.py <../../reef/samples/reports.py>`__)
   * - Reef calls it
     - In the samples service, once for each report, when the report and its calls are stored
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

**The example** (`samples.py <../../recipes/minimal/samples.py>`__). ``minimal`` skips a run whose score is below
``min_score``. For every other run it returns the sample of the base class: the calls of the run as one
trajectory, in which each reply of the model is a step that trains.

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

``min_score`` is a setting of the class. The dataclass ``PassedRunsSettings`` in the same file declares it, and a
deployment sets it as ``recipe.samples.min-score``.

**Classes that Reef has.** ``ReportSamples`` itself makes one trajectory sample of each report. A recipe that names
no ``samples`` makes no sample, so it trains nothing.

3. The jobs (control)
---------------------

The jobs class makes the data of one job from the samples that wait.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Sample2Job`` (`base.py <../../reef/train/sample2job/base.py>`__)
   * - Reef calls it
     - In the control service, when ``job-samples`` samples wait
   * - You implement
     - ``make_job_data(samples, data_id)``
   * - Input
     - ``samples``: the samples of the job, oldest first. ``data_id``: the ID that the result must have
   * - Output
     - A ``JobData``: the samples that the job trains, in the order in which it trains them
   * - Rules
     - The result has the ID ``data_id``. The job uses up every sample of ``samples``, also one that the
       result leaves out

**The example.** ``minimal`` names ``DistillJobData``, a class that Reef has. A job holds its samples as they come
(`distill.py <../../reef/train/sample2job/distill.py>`__):

.. code:: python

   def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
       return JobData(data_id, samples)

The deployment sets the size of a job, ``recipe.jobs.job-samples``. A weight recipe has no default size.

**Classes that Reef has.** ``DistillJobData``. A recipe that names no ``jobs`` makes no job. For a jobs class of
your own with a setting, see ``NewestFirst`` in
`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__.

4. The algorithm (training)
---------------------------

The algorithm says how one job trains. It is one class with a name and two parts:

- ``prepare_job`` runs once for each job, before the training. It reads all the samples of the job and decides
  three things: whether the job trains, the advantage of each sample when the loss reads one, and the state that
  the next job gets.
- The **loss** runs at each optimizer step, in the training backend, where the model is.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Algorithm`` (`objectives.py <../../reef/train/objectives.py>`__). Your class subclasses
       ``SlimeAlgorithm`` to train on Slime, on your GPUs, or ``TinkerAlgorithm`` to train on Tinker
   * - Reef calls it
     - In the training service: ``prepare_job`` once for each job, then the loss at each optimizer step
   * - You implement
     - ``name``, ``prepare_job(data, state)`` and the loss. The default ``prepare_job`` trains every job
       without advantages
   * - Input
     - ``data``: the ``JobData`` that the jobs class made. ``state``: the state that the ``prepare_job`` of the
       job before returned, empty for the first job
   * - Output
     - A ``TrainingSignal``: the action ``train`` or ``skip``, the next state, metrics, and optionally one
       advantage for each trajectory, in the order of the job's data
   * - Rules
     - ``prepare_job`` changes neither argument, and reads no model and no GPU. Two classes of one algorithm,
       one for each backend, have the same ``name``

``Algorithm`` defines the name and ``prepare_job``, which are the same on every backend. The loss has another form
on each backend, because each backend computes it in another place. So ``Algorithm`` has one subclass for each
backend, which says how a class gives its loss:

.. list-table::
   :header-rows: 1

   * - Backend
     - Subclass of ``Algorithm``
     - Where the loss runs
     - How the class gives the loss
   * - Slime
     - ``SlimeAlgorithm``
     - On your GPUs, in the worker processes of Slime
     - ``loss_type`` names a loss of Slime, or ``worker_module`` names the module with your own loss function
       (``slime/worker.py``)
   * - Tinker
     - ``TinkerAlgorithm``
     - On Tinker's side
     - ``loss_fn`` names a loss of Tinker, and ``inputs(rows, ...)`` gives the values of each token that the
       loss reads

A recipe names its algorithm in one of three ways:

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

**The example.** ``minimal`` names the algorithm ``sft``, supervised fine-tuning, which Reef has: every job
trains, and the loss is the cross-entropy on each reply of the model in the sample. What ``minimal`` adds to plain
fine-tuning is its samples class: only the runs that passed train.

The class of ``sft`` on Tinker shows the whole form of an algorithm: the name, the loss of Tinker, and the values
that the loss reads (`losses.py <../../reef/train/tinker_backend/losses.py>`__). It keeps the default
``prepare_job``:

.. code:: python

   class CrossEntropyLoss(TinkerAlgorithm):
       """Supervised fine-tuning: Tinker's ``cross_entropy`` on every response token the loss mask selects."""

       name = "sft"
       loss_fn = "cross_entropy"
       uses_rollout_log_probs = False
       uses_advantages = False
       # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
       supports_multiple_epochs = True

       def check_kl_coef(self, kl_coef: float) -> None:
           if kl_coef:
               raise ValueError("sft trains no KL penalty; set kl-coef to 0")

       def inputs(
           self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
       ) -> list[dict[str, list[Any] | MatrixInput]]:
           # Position i predicts token i+1; prompt positions weigh 0.
           return [
               {
                   "target_tokens": list(row.tokens[1:]),
                   "weights": [0.0] * (len(row.tokens) - len(row.mask) - 1) + [float(mask) for mask in row.mask],
               }
               for row in rows
           ]

The class of ``sft`` on Slime has the same name and names Slime's loss: ``loss_type = "sft_loss"``
(`sft.py <../../reef/train/slime_backend/sft.py>`__).

**A** ``prepare_job`` **of your own.** This algorithm trains each run with its score as the advantage. It keeps
the loss of a class that Reef has, and writes only ``prepare_job``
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

**A loss of your own** on Slime is a function in ``slime/worker.py``.
`Evolve a model <../user-guide/evolve-your-model.rst>`__ writes one in full, for SDFT, and
`Write an algorithm <write-an-algorithm.rst>`__ lists every member of both base classes.

**Classes that Reef has.** ``sft`` on both backends, and ``slime_dataset`` on Slime: Slime's own rollouts and loss
on a prompt dataset or on tasks. A deployment sets the options of an algorithm under ``recipe.algorithm``.

5. The evaluation (evaluation)
------------------------------

The evaluation class decides whether a version that training made serves.

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``ActivationRule`` (`activation.py <../../reef/core/activation.py>`__)
   * - Reef calls it
     - In the control service: ``activates(made)`` when training makes a version, and
       ``activates_evaluated(artifact_id, evaluation)`` when the evaluation service has scored the version
   * - You implement
     - ``activates(made)``, and ``activates_evaluated(artifact_id, evaluation)`` for a rule that reads the
       scores. The default of the second method is ``False``
   * - Input
     - ``made``: the new version, a ``MadeArtifact``. ``evaluation``: a ``PolicyEvaluation`` with the score of
       each evaluation run and their ``mean_score``
   * - Output
     - ``True``: Reef serves the version. ``False``: the version is stored, and it does not serve
   * - Rules
     - Each method decides from its arguments alone. Reef builds the class without arguments

The evaluation service scores a version only when the scenario has evaluation tasks: the setting
``artifact_evaluation`` of the scenario
(`scenario settings <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__). It runs each
task with the new version, and then Reef asks ``activates_evaluated``.

**The example.** ``minimal`` names ``AlwaysActivate``, a class that Reef has: every version serves at once, and no
task runs.

**An evaluation class of your own.** This rule serves a version only after its evaluation, when the mean score is
at least a half (`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__):

.. code:: python

   class PassingVersions(ActivationRule):
       """Serve a new version only after an evaluation of it, when the mean score is at least a half."""

       def activates(self, made: MadeArtifact) -> bool:
           # Asked when training makes the version: do not serve it yet.
           return False

       def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
           # Asked when the evaluation service scored the version on the scenario's tasks.
           return evaluation.mean_score is not None and evaluation.mean_score >= 0.5

**Classes that Reef has.**

.. list-table::
   :header-rows: 1

   * - Class
     - Name in a deployment
     - A new version serves
   * - ``AlwaysActivate``
     - ``always``
     - At once. The default of a recipe
   * - ``NeverActivate``
     - ``never``
     - When a person selects it (`Use Reef <../user-guide/use-reef.rst>`__, step 5)
   * - ``EvaluatedActivation``
     - ``evaluated``
     - After its evaluation, when the mean score is at least ``min_mean_score``

A deployment can name another rule in place of the recipe's class, in its ``activation`` section
(`the activation section <../reference/configuration-recipe.rst#the-activation-section>`__). A rule with settings,
such as ``evaluated``, gets them there.

6. Run the recipe
-----------------

A deployment file selects the recipe by its class: ``recipe.implementation`` is ``<package>.<module>:<Class>``.
No other registration exists. The sections beside it set the settings of the classes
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

.. list-table::
   :header-rows: 1

   * - Section of the deployment file
     - Sets the settings of
   * - ``recipe.samples``
     - The class ``samples``
   * - ``recipe.jobs``
     - The class ``jobs``
   * - ``recipe.algorithm``
     - The class ``algorithm``
   * - ``activation``
     - Another rule in place of the class ``evaluation``, with the settings of that rule

Test the recipe first. The test of ``minimal`` runs the five classes in memory, with no server, no model and no
GPU (`test_minimal_recipe.py <../../tests/recipes/minimal/test_minimal_recipe.py>`__):

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then check the deployment file, and run it as `Use Reef <../user-guide/use-reef.rst>`__ does from step 1. The
first command prints each setting with its source, and starts no process:

.. code:: bash

   reef serve -c serve.yaml --print-config

The deployment file also holds where the recipe runs: the training backend, the engine that serves the model and
the stores (`Run Reef in production <../user-guide/production.rst>`__).

To start a recipe of your own, copy ``recipes/minimal/`` to ``recipes/<name>/`` and change one class at a time.

A recipe that evolves a harness
-------------------------------

A harness recipe has the same five attributes, and it subclasses ``HarnessEvolutionRecipe``. A version is a tree
of text files, not weights. So two of the five classes have other base classes: the algorithm is a ``Method``,
which edits the tree, and the evaluation is a ``PublicationPolicy``, which decides whether the edited tree is
kept. The training service runs both in one job: first the method, then the policy on the method's tree.

.. figure:: ../assets/harness-method-step-light.svg
   :alt: One training job from the method's view. Reef writes a workspace: a copy of the head tree, the job's material and the method's state from the last job. The method reads it, calls the services and leaves a tree, its state and its output. Reef then checks the tree, runs the publication policy and applies the activation rule.
   :width: 100%

   One job of a harness recipe. Reef writes the workspace, the method edits the tree, and the policy decides
   whether the tree is kept.

.. list-table::
   :header-rows: 1

   * - Attribute
     - Base class
     - The class that the base recipe names
   * - ``report``
     - ``ReportBase``
     - ``ScoredRolloutReport``: a report holds a score
   * - ``samples``
     - ``ReportSamples``
     - ``TraceSamples``: one reported run is one trace
   * - ``jobs``
     - ``Sample2Job``
     - ``TraceJobData``: one trace starts one job
   * - ``algorithm``
     - ``Method``
     - None: the recipe names it
   * - ``evaluation``
     - ``PublicationPolicy``
     - The policy that the deployment's ``evolution.evaluation.policy`` names

**The algorithm of a harness recipe** is a ``Method``:

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``Method`` (`contract.py <../../reef/train/harness_backend/contract.py>`__)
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

**The evaluation of a harness recipe** is a ``PublicationPolicy``:

.. list-table::
   :header-rows: 1

   * - Part
     - Definition
   * - Base class
     - ``ComparePolicy``, ``FloorPolicy`` or ``NoEvaluationPolicy``
       (`policy.py <../../reef/evaluation/harness/policy.py>`__)
   * - Reef calls it
     - In the training service, after the method: ``evaluate(candidate)`` runs the evaluation tasks with the
       candidate tree, and ``decide(candidate, evaluation)`` reads their scores
   * - You implement
     - ``setting_defaults``: the recipe's defaults of the ``evolution.evaluation`` settings. For a decision of
       your own, also ``decide(candidate, evaluation)``
   * - Input
     - ``candidate``: the tree of the job. ``evaluation``: the scores of the evaluation runs
   * - Output
     - A ``SelectionDecision``: whether the job keeps the tree, and the reason
   * - Rules
     - A deployment that sets another ``evolution.evaluation.policy`` gets Reef's policy of that name

.. list-table::
   :header-rows: 1

   * - Policy that Reef has
     - Name
     - The job keeps the tree
   * - ``ComparePolicy``
     - ``compare``
     - When the candidate scores better than the tree that serves, on the same tasks
   * - ``FloorPolicy``
     - ``floor``
     - When every task of the candidate reaches ``floor_score``
   * - ``NoEvaluationPolicy``
     - ``none``
     - Always: no task runs

A tree that the job keeps is a new version. The deployment's ``activation`` section then decides whether the
version serves, as for weights. A tree that changes a part that the adapter marks for review waits for a person.

`Evolve a harness <../user-guide/evolve-your-harness.rst>`__ writes a harness recipe in full, GEPA, and
`its memory example <../user-guide/evolve-your-harness-memory.rst>`__ writes ReasoningBank. To test a method, call
``run`` on a ``Workspace.create`` workspace with a canned model, as
`ACE's tests <../../tests/recipes/ace/test_ace.py>`__ do.

Less common parts of a recipe
-----------------------------

- **Other shapes of sample.** Reports that train together, such as the rollouts of one prompt: override
  ``make_grouping`` of the samples class (`reports.py <../../reef/samples/reports.py>`__). A class that asks a
  model judge: subclass ``JudgedSamples`` (`judging.py <../../reef/samples/judging.py>`__). Samples without a
  report, such as one sample for each run that ends: subclass ``InferenceSamples``
  (`traces.py <../../reef/samples/traces.py>`__), as
  `ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ does.
- **Components.** A recipe whose versions hold more than weights or a harness tree overrides
  ``Recipe.build_components(scenario)``. It returns a ``ComponentSpec`` for each named part of a version
  (`components.py <../../reef/artifact/components.py>`__).
- **A task generator.** The recipe ``reef.recipe.generated_tasks:GeneratedTaskRecipe`` trains on tasks that a
  ``TaskGenerator`` makes (`generator.py <../../reef/recipe/generated_tasks/generator.py>`__;
  `Generated tasks <../reference/configuration-generated-tasks.rst>`__).
  `SPADE <../../recipes/beta/spade/README.md>`__ is an example.
- **A method without a recipe class.** A deployment selects ``reef.recipe.harness:HarnessEvolutionRecipe`` and
  names the method in ``recipe.config.evolution.method``. A method that is only prompts uses ``AgentMethod`` and
  its `agent protocol <../../reef/train/harness_backend/agent/protocol.md>`__.
- **A task scorer and a task collector** of a harness recipe. ``TaskScorer.score(task, result)`` scores each
  evaluation run (`scoring.py <../../reef/evaluation/harness/scoring.py>`__), and
  ``TaskCollector.collect(samples)`` chooses the trace prompts that become evaluation tasks
  (`tasks.py <../../reef/evaluation/harness/tasks.py>`__). A deployment selects them under
  ``recipe.config.evolution.evaluation``.

Package the recipe
------------------

A recipe is a package with this layout. Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class: the five attributes
     report.py            control: the report type
     samples.py           samples: the samples class and its settings
     jobs.py              control: the jobs class and its settings
     slime/algorithm.py   training on Slime: the algorithm class and its settings
     slime/worker.py      training on Slime: the loss on the GPU workers
     tinker.py            training on Tinker: the algorithm class
     evaluation.py        evaluation: the evaluation class
     examples/<example>/
       serve.yaml         a deployment of the recipe
   tests/recipes/<name>/  the recipe's tests

A file exists only when the recipe writes that class itself. A beta recipe is under ``recipes/beta/<name>/``.
The Reef wheel does not include ``recipes/``.
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__ checks each deployment file under ``recipes/``;
add a new deployment file to its list of examples.

Next steps
----------

- Three complete recipes, each with its five classes: `SDFT <../user-guide/evolve-your-model.rst>`__ trains
  weights, `GEPA <../user-guide/evolve-your-harness.rst>`__ evolves the rules and skills of a harness, and
  `ReasoningBank <../user-guide/evolve-your-harness-memory.rst>`__ builds a memory.
- `Write an algorithm <write-an-algorithm.rst>`__: every member of the two algorithm base classes.
- `Production interfaces <production-interfaces.rst>`__: the contract of the training backend, the serving runtime,
  the sandbox, the stores and the harness adapter.
- `Recipe configuration <../reference/configuration-recipe.rst>`__: the keys of the ``recipe`` section.
- `The recipes that ship <../user-guide/recipes.rst>`__: what each one trains.
