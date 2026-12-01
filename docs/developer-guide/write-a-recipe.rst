Write a recipe
==============

A recipe is a Python class that says what each Reef service does for one training method.
You write code only for the service whose work you change. Every other service keeps its default.

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: What a recipe defines at each step of the loop. Inference stores the call: nothing to write. Control checks the report with the report type. Samples calls make_sample. Control calls make_job_data. Training calls prepare of the objective. Control asks the activation rule. Inference serves the components. Each step has a default.

This page builds a recipe from the smallest one. Steps 2 to 6 have the numbers of the figure. You will:

#. start from the minimal recipe;
#. define what a report holds (control);
#. define the samples of a report (samples);
#. define the data and the parameters of a job (control);
#. define how a job trains (training);
#. decide whether a new version serves (control);
#. test the recipe without a GPU, and run it.

Before you start
----------------

Run the loop once with a recipe that exists: `Use Reef <../user-guide/use-reef.rst>`__.
Steps 1 to 6 and the test need no GPU. For a recipe that evolves a harness, see
`Write a harness method <write-a-harness-method.rst>`__.

The whole recipe
----------------

A weight recipe subclasses ``WeightTrainingRecipe`` and names one class for each step.
This is the minimal recipe (`recipes/minimal/recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   @property
   def report_type(self) -> type[ReportBase]:
       # control: the type of each report.
       return RunReport

   @classmethod
   def pipeline_spec(cls) -> PipelineSpec:
       # samples: the class that makes the samples. control: the class that makes each job's data, here the default.
       return PipelineSpec(record2sample=PassedRuns, sample2job=DistillJobData)

   @classmethod
   def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
       # training: the objective of each job, here the built-in sft.
       return {"trajectory": {"objective": "sft"}}

Each name follows the protocol of one service. To keep a default, name the built-in class:

.. list-table::
   :header-rows: 1

   * - Step
     - Service
     - The recipe defines
     - Protocol
     - To keep the default
   * - `2 <#control-the-report>`__
     - control
     - What a report holds
     - A ``ReportBase`` dataclass
     - Leave ``report_type`` out
   * - `3 <#samples-the-samples-of-a-report>`__
     - samples
     - The samples of a report
     - ``ReportSamples.make_sample(context)``
     - Name ``ReportSamples``
   * - `4 <#control-the-data-of-a-job>`__
     - control
     - The data and the parameters of a job
     - ``Sample2Job.make_job_data(samples, data_id)``
     - Name ``DistillJobData``
   * - `5 <#training-the-objective>`__
     - training
     - How a job trains
     - ``prepare(data, state)`` of an objective, and a loss family
     - Name the objective ``sft``
   * - `6 <#control-the-activation-rule>`__
     - control
     - Whether a new version serves
     - ``ActivationRule.activates(made)``
     - Write nothing

Reef calls the classes in this order. The names are short for the real ones:

.. code:: text

   # inference, for each model call
   record = store(call)                               # the response carries the record's ID, the receipt

   # control, for each report
   report = recipe.report_type.from_dict(body)        # answers 400 when the body does not parse
   store(report)

   # samples, for each stored report
   sample = samples_stage.make_sample(context)        # context holds the report and its calls

   # control, when job-samples samples wait
   data = job_stage.make_job_data(samples, data_id)
   parameters = recipe.default_parameters()[kind]     # such as {"objective": "sft"}

   # training, for each job
   signal = objective.prepare(data, state)            # train or skip, and the next state
   checkpoint = backend.train(data, signal)           # the loss family computes each step's loss

   # control, for each checkpoint
   version = commit(checkpoint)
   if rule.activates(version):
       serve(version)                                 # inference loads it

1. Start from the minimal recipe
--------------------------------

``recipes/minimal/`` is a complete recipe in one short file, with two deployment files, a client and a test.
Run its test first. It needs no GPU:

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then copy ``recipes/minimal/`` to ``recipes/<name>/``, and change one step at a time.
The docstring of each base class is the full contract of its protocol.

2. Control: the report
----------------------

Control parses each report with the report type before it stores the report.

**Default.** Without a report type, control checks only the score and the references of a report.

**Protocol.** A frozen dataclass that subclasses ``ReportBase``:

- The field ``score`` is the report's top-level ``score``. Every other field is ``metadata.<field>`` of the report.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``.
  A field without a default is required.
- Override ``validate()`` for a rule between fields, and raise ``ReportValidationError``.

**Example.** The minimal recipe requires a score:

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
``metadata.passed is required``. ``GET /reef/scenarios/{scenario}/contract`` gives the type as a JSON Schema.

3. Samples: the samples of a report
-----------------------------------

The samples service calls ``make_sample`` once for each report that parses, when the report and the calls that it
references are stored.

**Default.** ``ReportSamples`` makes one trajectory sample of the report's runs. Each reply of the served model is a
trained step.

**Protocol.** Subclass ``ReportSamples`` and override ``make_sample(context)``. It receives a ``ReportContext``:

- ``parsed_report``: the report, as the report type parsed it.
- ``score``: the report's score, or ``None``.
- ``inferences``: the model calls of the runs that the report references, oldest first.
  Each is an ``AgentRecord``: ``payload["messages"]`` is the request, and ``payload["response"]`` the model's answer.
- ``ends``: the last call of each run. The request of a last call holds the whole run.

It returns a sample, or ``SkippedReport(reason)`` for a report that trains nothing. It raises ``ValueError`` for a
report that breaks the recipe's contract. It makes no network or model calls.

**Example.** The minimal recipe skips the runs below a score, and keeps the default sample for the others:

.. code:: python

   def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
       if context.score is None or context.score < self.min_score:
           return SkippedReport(f"the score {context.score} is below min_score {self.min_score}")
       return super().make_sample(context)

The distillation recipes add data for the objective. Their stage reads a field of the report, and puts the request
of a teacher in the sample's metadata (`distill.py <../../reef/samples/distill.py>`__):

.. code:: python

   def make_sample(self, context: ReportContext) -> TrajectorySample:
       parsed = context.parsed_report
       if not isinstance(parsed, TeacherContextReport):
           raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")
       # The teacher's distribution is the signal; a reported score is metadata only.
       sample = student_sample(self.assembly, context, 0.0 if context.score is None else context.score)
       call = student_call(sample)
       messages, tools = self.teacher_request(call.messages, call.tools, call.reply, parsed.teacher_context)
       teacher = TeacherRequest(messages, tools, max_tokens=self.max_teacher_tokens)
       return sample.with_metadata(teacher=teacher.as_json())

**Settings.** A stage's settings are a ``PluginSettings`` dataclass of ``config_option`` fields. ``from_config``
parses them, and a deployment sets them under ``recipe.samples``. An unknown key fails the deployment at startup:

.. code:: python

   @dataclass(frozen=True)
   class PassedRunsSettings(PluginSettings):
       """The config of ``PassedRuns``, under ``recipe.samples``: the lowest score that trains."""

       min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")

**Other shapes of sample** use other hooks of the same stage:

- Reports that train together, such as the rollouts of one prompt: a ``ReportGrouping`` with ``placement`` and
  ``decide`` (`reports.py <../../reef/samples/reports.py>`__).
- A stage that asks a model judge: subclass ``JudgedSamples``.
- Samples that stay valid after the served model changes, such as SFT targets: ``goes_stale = False``.
- Samples without a report, such as one sample for each call: a ``Record2Sample`` subclass
  (`base.py <../../reef/samples/base.py>`__). See also `Task generators <task-generators.rst>`__.

4. Control: the data of a job
-----------------------------

Control makes a job when ``job-samples`` samples wait. It calls ``make_job_data`` with those samples, oldest first,
and reads the job's parameters from the recipe.

**Default.** ``DistillJobData`` puts the samples in the job as they come
(`distill.py <../../reef/train/sample2job/distill.py>`__):

.. code:: python

   def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
       return JobData(data_id, samples)

**Protocol.** Subclass ``Sample2Job`` and implement ``make_job_data(samples, data_id)``. Return the job's data with the
ID ``data_id``. Write your own when a job needs more than its samples as they come: TTT-Discover lays the rollouts of
a step out as groups, and drops a group without signal
(`recipes/tttd/stages.py <../../recipes/tttd/stages.py>`__).
``builds_job_data_in_batches = True`` says that the stage reads each sample on its own.

**The parameters.** ``default_parameters()`` gives the parameters of each job by the kind of its samples,
``trajectory`` or ``task``. The parameter ``objective`` names what the job trains (step 5).
``recipe.config.job-parameters`` goes over the defaults, and a training request's ``parameters`` go over that.

**Settings.** ``job-samples`` is the job size, and ``buffer-size`` the most samples that one job takes.
A deployment sets them under ``recipe.jobs``. A weight recipe has no default job size.

5. Training: the objective
--------------------------

The training service calls ``prepare`` once for each job, with all the samples of the job and the state that the
job before returned. Then the backend trains, and the objective's loss family computes the loss of each step.

**Default.** The built-in objective ``sft``: cross-entropy on each trained step
(`objectives.py <../../reef/train/slime_backend/objectives.py>`__):

.. code:: python

   class SftObjective(SlimeObjective):
       """Train all samples in the data with the same weight. A sample has no advantage."""

       name = "sft"
       loss_family = "sft"
       # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
       supports_multiple_epochs = True

       def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           steps = next_steps(state)
           return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(trajectories(data))})

**Protocol.** Subclass ``SlimeObjective``, or ``TinkerObjective`` for Tinker and Spindle:

- ``name`` is the value of a job's ``objective`` parameter.
- ``loss_family`` names the loss: a built-in family, or your own (`Write a loss family <loss-families.rst>`__).
- ``prepare(data, state)`` returns a ``TrainingSignal``: ``train`` or ``skip``, the next state, metrics, and
  optionally one advantage for each trajectory. It does not change its inputs.
- The module imports no torch, Ray, Slime or Tinker at module scope: a process without the GPU stack imports it.

**Example.** An objective that keeps a state and gives each trajectory its score as the advantage
(`test_offline_pipeline.py <../../tests/recipe/test_offline_pipeline.py>`__):

.. code:: python

   class ScoredObjective(TinkerObjective):
       """Each trajectory's score as its advantage, and the count of jobs as the state."""

       name = "scored"
       loss_family = "sft"

       def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           jobs = int(state.get("jobs", 0)) + 1
           advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
           return TrainingSignal("train", {"jobs": jobs}, {"jobs": jobs}, advantages)

A recipe declares its own objectives by backend, by reference. SDFT declares one objective and one loss family on
Slime (`recipes/sdft/recipe.py <../../recipes/sdft/recipe.py>`__):

.. code:: python

   objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
       "slime": RecipeObjectives(
           {"sdft": "recipes.sdft.slime:SdftObjective"}, {"sdft": "recipes.sdft.slime:SdftAlgorithm"}
       ),
   }

**Settings.** An objective's options are the flags of its loss family on Slime, such as ``--sdft-divergence``.
A deployment sets them under ``recipe.objective`` without the prefix, such as ``divergence: forward``.
The backend itself is the deployment's choice: ``training.backend``
(`Run Reef in production <../user-guide/production.rst#train>`__).

6. Control: the activation rule
-------------------------------

When training publishes a new version, control asks the rule whether the version serves.

**Default.** ``always``: every new version serves at once.

**Protocol.** Subclass ``ActivationRule`` and implement ``activates(made)``. A rule that waits for an evaluation also
implements ``activates_evaluated(artifact_id, evaluation)``.

**Example.** The built-in ``evaluated`` rule serves no version at once, and serves a version when its evaluation
reaches a score (`activation.py <../../reef/evaluation/activation.py>`__):

.. code:: python

   def activates(self, made: MadeArtifact) -> bool:
       return False

   def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
       return self.meets_threshold(evaluation.mean_score)

**Settings.** A deployment selects the rule in its
`activation section <../reference/configuration-recipe.rst#the-activation-section>`__: ``always``, ``never``,
``evaluated``, or the reference of your class.

The other services
------------------

A weight recipe writes nothing for the other services:

- **inference** serves each version's components. A weight recipe has one component, the weights. Override
  ``build_components(scenario)`` for a version that holds more (`Scenario components <components.rst>`__).
- **evaluation** runs the evaluations that you start. The ``evaluated`` activation rule reads their scores.
- **data** stores the data that you upload. **harness** serves a harness recipe's tree to agents.

7. Test the recipe, and run it
------------------------------

**Test it without a GPU.** ``reef.testing.OfflinePipeline`` runs the recipe's classes in memory, with no server,
model or GPU. ``from_deployment`` loads a deployment file as ``reef serve`` does. Each call of the test is the work
of one service. The minimal recipe's test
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

       # Four samples make one job, which trains the built-in sft objective.
       job = pipeline.next_job()
       assert job is not None and len(job.data.samples) == 4
       assert job.parameters == {"objective": "sft"}
       assert pipeline.prepare(job, "tinker").action == "train"

       # Control refuses a report without a score, as RunReport requires one.
       with pytest.raises(ReportValidationError, match="score is required"):
           pipeline.report([first])

- ``call(messages, reply)`` is inference: it records one model call and returns its receipt.
- ``report(references, score=..., metadata=...)`` is control: it raises ``ReportValidationError`` where control
  answers 400.
- ``samples()`` is the samples service, ``next_job()`` is control's next job, and ``prepare(job, backend)`` is the
  objective. The loss does not run.

**Run it.** A deployment selects the recipe by its class, and sets its settings in the same section:

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step.
       job-samples: ${training.config.global_batch_size}

``reef serve`` finds the package in the directory of the deployment file or in a parent directory, or as an
installed package. In a `split deployment <../user-guide/split-services.rst>`__, the control, samples, training and
inference processes each need it. Check the file, then follow `Use Reef <../user-guide/use-reef.rst>`__ from step 1:

.. code:: bash

   reef serve -c serve.yaml --print-config

Package the recipe
------------------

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

A beta recipe is under ``recipes/beta/<name>/``. The Reef wheel does not include ``recipes/``.
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__ checks each deployment file under ``recipes/``;
add a new deployment file to its list of examples.

Next steps
----------

- `Recipe configuration <../reference/configuration-recipe.rst>`__: the keys of the ``recipe`` section.
- `Write a loss family <loss-families.rst>`__: the loss of an objective of your own.
- `Training backends <training-backends.rst>`__ and `Serving runtimes <serving-runtimes.rst>`__: another backend
  or engine.
- `The recipes that ship <../user-guide/recipes.rst>`__: each one is a worked example of these steps.
