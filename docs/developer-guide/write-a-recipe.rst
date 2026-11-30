Write a recipe
==============

A recipe is a training method: a Python class that a deployment selects with ``recipe.implementation``.
Reef does the rest of the work. It records the model calls, stores the samples, starts the jobs,
and saves and serves each new version of the model.

A recipe that trains weights has three parts. You write each part as one class or one method:

.. list-table::
   :header-rows: 1

   * - Part
     - You write
     - It receives
     - It returns
   * - 1. `What a client reports <#part-1-the-report-type>`__
     - A ``ReportBase`` dataclass, given by ``Recipe.report_type``
     - The body of ``POST /reef/report``
     - The parsed report. Control refuses a body that does not parse, with 400.
   * - 2. `Which samples a report makes <#part-2-the-samples-of-a-report>`__
     - ``make_sample(context)`` of a ``ReportSamples`` subclass
     - ``ReportContext``: the report and the model calls of its runs
     - A sample, or ``SkippedReport``
   * - 3. `How a job trains <#part-3-the-objective>`__
     - The ``objective`` in ``default_parameters()``: a built-in name, or your objective class
     - The samples of one job
     - A ``TrainingSignal``; the loss family then computes the loss

Part 2 is like the ``__getitem__`` of a PyTorch ``Dataset``: it turns raw data into training examples.
Part 3 is like the loss of a custom trainer.
Each part has a default, so a recipe writes only the parts that it changes.
`Other parts <#other-parts>`__ lists the optional hooks, such as the data of a job.

The minimal recipe
------------------

``recipes/minimal/recipe.py`` writes each part once, in its smallest form. Copy it to start a new recipe.
A client reports every run with the score of its own check, and the recipe trains only the runs that pass:

.. code:: python

   """The minimal weight recipe: fine-tune the served model on the agent runs that pass the client's check."""

   from __future__ import annotations

   from collections.abc import Mapping
   from dataclasses import dataclass
   from typing import Any, Self

   from reef.core.config import config_option
   from reef.core.job_data import Sample, SampleKind
   from reef.core.plugins import PluginSettings
   from reef.core.reports import ReportBase
   from reef.recipe import WeightTrainingRecipe
   from reef.samples import ReportContext, ReportSamples, SkippedReport
   from reef.samples.context import PipelineContext
   from reef.train.pipeline import PipelineSpec
   from reef.train.sample2job import DistillJobData


   # 1. What a client reports: one run and the score of the client's check.
   @dataclass(frozen=True)
   class RunReport(ReportBase):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float


   @dataclass(frozen=True)
   class PassedRunsSettings(PluginSettings):
       """The config of ``PassedRuns``, under ``recipe.samples``: the lowest score that trains."""

       min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


   # 2. Which samples a report makes: one trajectory sample of each run that passed.
   class PassedRuns(ReportSamples):
       """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
       in the run. A run with a lower score trains nothing."""

       def __init__(self, context: PipelineContext, settings: PassedRunsSettings) -> None:
           super().__init__(context)
           self.min_score = settings.min_score

       @classmethod
       def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
           return cls(context, PassedRunsSettings.parse(config, plugin_class=cls))

       def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
           if context.score is None or context.score < self.min_score:
               return SkippedReport(f"the score {context.score} is below min_score {self.min_score}")
           return super().make_sample(context)


   # 3. How a job trains: the built-in sft objective, cross-entropy on each reply.
   @dataclass(frozen=True, kw_only=True)
   class MinimalRecipe(WeightTrainingRecipe):
       """Fine-tune the served model on each agent run that passes the client's check.

       Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
       Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. A client reports every run with
       the score of its check (``RunReport``). Each run that scores at least ``min_score`` becomes one trajectory sample
       (``PassedRuns``), and each job trains the built-in ``sft`` objective on its samples.
       """

       name: str = "minimal"

       @property
       def report_type(self) -> type[ReportBase]:
           return RunReport

       @classmethod
       def pipeline_spec(cls) -> PipelineSpec:
           return PipelineSpec(record2sample=PassedRuns, sample2job=DistillJobData)

       @classmethod
       def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
           return {"trajectory": {"objective": "sft"}}

``pipeline_spec()`` gives the recipe's two stages: the record-to-sample stage of part 2,
and ``DistillJobData``, which puts the waiting samples into one job as they come.
The deployment file of its example, on Tinker:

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
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait.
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
- ``recipe.samples`` holds the settings of the part 2 stage, here ``min-score``.
- ``recipe.jobs.job-samples`` is the job size: an automatic job starts when this many samples wait.
  A weight recipe has no default. ``buffer-size`` is the most samples that one automatic job takes;
  it defaults to ``job-samples``.
- ``recipe.objective`` holds the options of the objective, on Slime. The minimal recipe's ``sft`` has none.
  The ``recipe`` section holds every setting of a recipe:
  `Recipe configuration <../reference/configuration-recipe.rst>`__ lists its keys.
- ``training.backend`` selects the backend, such as ``slime`` or ``tinker``, and ``training.options`` holds its options.
  The backend cuts a job's data into optimizer steps (``batch-size`` on Tinker, ``global-batch-size`` on Slime).
  See `Train model weights <../user-guide/evolve-your-model.rst>`__ and `Train with Tinker <../user-guide/tinker.rst>`__.

Part 1: the report type
-----------------------

The report type is the contract between the recipe and its clients. Control parses each report with it before it
stores the report. A report that does not parse gets 400, and the message names the field.

- Write a frozen dataclass that subclasses ``ReportBase``, and return the class from the property ``report_type``.
- The field ``score`` is the report's top-level ``score``. Every other field is ``metadata.<field>`` of the report.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``.
  A field without a default is required.
- Override ``validate()`` for a rule between fields, and raise ``ReportValidationError``.
- The stage of part 2 gets the parsed report as ``context.parsed_report``.

Without a report type (``None``, the default), control checks only the score and the references of a report.
The shared types are in `reef/core/reports/ <../../reef/core/reports/__init__.py>`__,
such as ``TeacherContextReport``, which the distillation recipes use.

Part 2: the samples of a report
-------------------------------

Subclass ``ReportSamples`` and override ``make_sample(context)``. The samples service calls it once for each report
that parses, when the report and the calls that it references are stored.

``context`` is a ``ReportContext``:

- ``parsed_report``: the report, as the report type parsed it. ``report`` is the stored record, and
  ``report.payload`` the body as the client sent it.
- ``score``: the report's score, or ``None``.
- ``inferences``: the model calls of the runs that the report references, oldest first.
  Each is an ``AgentRecord``: ``payload["messages"]`` is the request, and ``payload["response"]`` the model's answer.
- ``ends``: the last call of each run. The request of a last call holds the whole run.

Return one of these:

- ``super().make_sample(context)``: the default, one trajectory sample of the runs, in which each reply of the
  served model is a trained step.
- A sample that you make, such as the default sample with metadata for the objective.
  OPD adds the request of its teacher this way (`recipes/opd/stages.py <../../recipes/opd/stages.py>`__):

  .. code:: python

     sample = student_sample(self.assembly, context, 0.0)
     return sample.with_metadata(teacher=TeacherRequest(max_tokens=self.max_teacher_tokens).as_json())

- ``SkippedReport(reason)``: the report trains nothing.

Raise ``ValueError`` for a report that breaks the recipe's contract, such as a missing field that only the stage
checks. ``make_sample`` runs on the samples service's thread, so it makes no network or model calls.
A stage that asks a model judge subclasses ``JudgedSamples``, which runs the judge on its own worker.

The stage's settings are a ``PluginSettings`` dataclass of ``config_option`` fields, which ``from_config`` parses.
A deployment writes them under ``recipe.samples``. An unknown key fails the deployment at startup.

Part 3: the objective
---------------------

``default_parameters()`` gives the parameters of each job by the kind of its samples, ``trajectory`` or ``task``.
The parameters are part of each job's identity, so the result is the same at every call.
``recipe.config.job-parameters`` goes over them, and a training request's ``parameters`` go over that.
The parameter ``objective`` names what each job trains:

- A built-in objective: ``sft`` (cross-entropy on the trained steps) on every backend, and ``slime_dataset`` on Slime.
- Your own objective: one class for each backend that the recipe supports, which the recipe class declares in
  ``objectives`` by reference. SDFT provides ``sdft`` on Slime
  (`recipes/sdft/recipe.py <../../recipes/sdft/recipe.py>`__):

  .. code:: python

     objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
         "slime": RecipeObjectives(
             {"sdft": "recipes.sdft.slime:SdftObjective"}, {"sdft": "recipes.sdft.slime:SdftAlgorithm"}
         ),
     }

  The key is the backend: ``slime``, or ``tinker`` for Tinker and Spindle.
  The first table names the objectives, and the second names the loss families.
  The backend imports a referenced module when a job first uses its name.
- Another recipe's objective, by its ``package.module:ClassName`` reference.

An objective subclasses ``SlimeObjective`` or ``TinkerObjective``. It declares its ``name`` and its ``loss_family``,
and implements ``prepare(data, state)``. The training service calls ``prepare`` once for each job, with all the
samples of the job and the state that the job before returned. It returns a ``TrainingSignal``: ``train`` or
``skip``, the next state, metrics, and optionally one advantage for each trajectory.
SDFT's objective (`recipes/sdft/slime/__init__.py <../../recipes/sdft/slime/__init__.py>`__):

.. code:: python

   class SdftObjective(SlimeObjective):
       name = "sdft"
       loss_family = "sdft"
       # The teacher is the policy at the start of the step; a second pass over
       # the data would distil a teacher the first pass already moved away from.
       supports_multiple_epochs = False

       def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           samples = trajectories(data)
           steps = next_steps(state)
           return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(samples)})

The loss family computes the loss of each optimizer step from the model's output.
On Slime it runs in the Megatron workers. `Loss families <loss-families.rst>`__ is its contract.

An objective obeys these rules:

- ``prepare`` does not change its inputs. The training service keeps the returned state with the job's checkpoint.
  A ``skip`` job trains nothing and saves no checkpoint.
- The module that defines the objective imports no torch, Ray, Slime or Tinker at module scope.
  A process without the GPU stack imports it to read ``loss_family``.
- A job with more than one epoch needs ``supports_multiple_epochs = True``.
- The training service renders trajectory samples with the model's chat template. Match the
  `serving template arguments <../reference/configuration-inference.rst#chat-template-arguments>`__.
  A delayed sample trains the exact tokens and log-probabilities that its served call recorded
  (``x-reef-record-training``), without a new render.
- A task-job ``SlimeObjective`` on the ``slime`` family can set ``advantage_rule``, a ``GroupAdvantageRule`` that turns
  the rewards of each task into advantages; ``None`` keeps Slime's own reward step. With a rule,
  ``carries_samples = True`` trains ``JobData.delayed`` in the job's first optimizer step.

The options of an objective are the flags of its loss family on Slime, such as ``--sdft-divergence``.
A deployment sets them in ``recipe.objective`` without the prefix, such as ``divergence: forward``.
Reef also sets the loss family's ``loss-type``.

Test the recipe without a GPU
-----------------------------

``reef.testing.OfflinePipeline`` runs the recipe's stages in memory, with no server, model or GPU.
``from_deployment`` loads a deployment file as ``reef serve`` does. Then a test makes model calls and reports,
and reads what the recipe makes of them. The minimal recipe's test
(`tests/recipes/minimal/test_minimal_recipe.py <../../tests/recipes/minimal/test_minimal_recipe.py>`__):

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

- ``call(messages, reply)`` records one model call and returns its receipt.
  A call whose messages extend an earlier call's messages and reply continues that run.
- ``report(references, score=..., metadata=...)`` checks the report as control does, and raises
  ``ReportValidationError`` where control returns 400.
- ``samples()`` returns the samples that wait for a job, ``next_job()`` the next automatic job,
  and ``prepare(job, backend)`` the result of the job's objective. The loss does not run.

Put the tests in ``tests/recipes/<name>/``.
`test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__ checks each deployment file under ``recipes/``;
add a new deployment file to its list of examples.

The client side
---------------

A client, such as an agent harness, calls the model through Reef and then reports on the run:

1. It sends each model call to ``/v1/chat/completions`` with the header ``x-reef-scenario``.
   The response header ``x-reef-agent-record-id`` is the call's receipt.
2. When the run ends, it sends ``POST /reef/report`` with the receipt of the run's last call in ``references``,
   and the fields of the recipe's report type.

``reef_client`` is the Python client. It has no dependency on Reef:

.. code:: python

   from reef_client import ReefClient

   client = ReefClient("http://127.0.0.1:8900", token="reef-local")
   body, receipt = client.inference_with_record(
       "demo", "/v1/chat/completions", {"model": "Qwen/Qwen3-8B", "messages": messages}
   )
   client.report("demo", {"score": 1.0}, references=[receipt])

``GET /reef/scenarios/{scenario}/contract`` returns ``report_schema``: the JSON Schema of the report body that the
scenario's recipe accepts, or ``null`` when the recipe declares no report type.
A client can check its reports against it before it sends them.

Other parts
-----------

Each of these parts has a default, and most recipes keep it.

.. list-table::
   :header-rows: 1

   * - Part
     - Write it when
     - Hook
   * - The data of a job
     - A job needs more than its samples as they come, such as the demonstration of a group (SDPO)
     - A ``Sample2Job`` subclass with ``make_job_data(samples, data_id) -> JobData``, in ``pipeline_spec()``
   * - Delayed samples
     - A task job also trains earlier served calls, each with an advantage that the recipe gives, such as SPADE's
       Designer replies
     - ``carries_delayed_samples()`` on the recipe, and ``JobData.delayed`` from ``make_job_data``, within
       ``context.delayed_sample_limit`` (`job_data.py <../../reef/core/job_data.py>`__); see
       `Designer replies <../reference/configuration-generated-tasks.rst#designer-replies>`__
   * - Groups of reports
     - Reports train together, such as the rollouts of one prompt (TTTD)
     - A ``ReportGrouping`` with ``placement`` and ``decide`` (`reports.py <../../reef/samples/reports.py>`__)
   * - Stale samples
     - The samples stay valid after the served model changes, such as SFT targets
     - ``goes_stale = False``, or ``is_stale(samples, served)``, on the stage
   * - Samples without a report
     - The recipe trains on each call, or makes its own tasks
     - A ``Record2Sample`` subclass (`base.py <../../reef/samples/base.py>`__), such as ``InferenceRecordSamples``;
       see `Task generators <task-generators.rst>`__
   * - The activation rule
     - A new version serves only after a check, such as an evaluation
     - The deployment's `activation section <../reference/configuration-recipe.rst#the-activation-section>`__,
       or an ``ActivationRule`` subclass
   * - The components
     - A version holds more than the weights
     - ``build_components(scenario)`` and ``default_start()``; see `Scenario components <components.rst>`__
   * - Recipe settings
     - A setting belongs to the recipe, not to one stage
     - A field of the recipe class with ``config_field(default, help=...)``, under ``recipe.config``

A deployment can replace a stage class with ``pipeline.record2sample.module`` or ``pipeline.sample2job.module``.
The stage's settings stay in ``recipe.samples`` or ``recipe.jobs``.
The docstring of each base class is its full contract.

Each part runs in one process. A split deployment needs the recipe package in each of them:

.. list-table::
   :header-rows: 1

   * - Process
     - Runs
   * - control
     - The report type (part 1), the data of each job, the activation rule
   * - samples
     - The record-to-sample stage (part 2)
   * - training
     - The objective and the loss family (part 3)
   * - inference
     - The components that it serves

`Services <../reference/services.rst>`__ says what each service does and which work queues connect them.

Harness recipes
---------------

A recipe that evolves a harness uses ``reef.recipe.harness:HarnessEvolutionRecipe`` and its built-in stages.
It writes these parts in place of parts 2 and 3. See `Write a harness method <write-a-harness-method.rst>`__.

.. list-table::
   :header-rows: 1

   * - Part
     - Hook
     - Selected by
   * - The method: it edits the harness tree into a candidate, once for each job
     - ``Method.run(job)``
     - ``recipe.config.evolution.method``
   * - The task scorer: the score of one evaluation run
     - ``TaskScorer.score(task, result)``
     - ``recipe.config.evolution.evaluation.scorer``
   * - The task collector: the trace prompts that become evaluation tasks
     - ``TaskCollector.collect(samples)``
     - ``recipe.config.evolution.evaluation.collector``

To train weights and evolve a harness in one scenario, use a
`composite recipe <../reference/configuration-recipe.rst#composite-recipes>`__.

Package and run
---------------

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

To run the recipe:

1. Make the package importable in each process. ``reef serve`` finds the package in the directory of the
   deployment file or in a parent directory. It adds that directory to the import path of each process that it
   starts. A process on another host needs the package too. The Reef wheel does not include ``recipes/``.
2. Check the file. The command imports the recipe class and prints each setting with its source.
   It starts no process:

   .. code:: bash

      reef serve -c serve.yaml --print-config

   The processes check the settings of the stages when they start.
3. Start it with ``reef serve -c serve.yaml``. `Recipe configuration <../reference/configuration-recipe.rst>`__
   describes the ``recipe``, ``pipeline`` and ``activation`` sections, and the recipe catalog's pages
   (`Recipes <../user-guide/recipes.rst>`__) give a complete deployment of each recipe.
