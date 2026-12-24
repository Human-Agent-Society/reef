Recipe classes
==============

A recipe class names one Python class for each step of learning: what a report holds, what becomes a training example,
which examples one job trains, how the job trains, and which version serves. Use this reference to implement one of
these classes. `Write a recipe <../../developer-guide/write-a-recipe.rst#recipe-classes>`__ builds a complete recipe
class, and `Python protocols <../../reference/python-protocols.rst>`__ defines the values that the methods exchange.

For a new recipe, use a `recipe directory <recipe-directory.rst>`__: its script decides each job from the results of the
last one, and needs none of these classes.

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Attribute
     - What you supply
     - Reef calls
     - To
   * - `report <#report>`__
     - A ``Report`` subclass
     - ``from_dict``, for each incoming report
     - Check the fields of the report
   * - `samples <#samples>`__
     - A ``ReportSamples`` or `TrajectorySamples <#samples-without-a-report>`__ subclass
     - ``make_sample``, for each report
     - Make a training example, or skip the report
   * - `jobs <#jobs>`__
     - A ``Jobs`` subclass. Optional
     - ``make_job_data``, for each job
     - Order the examples of the job
   * - `algorithm <#algorithm>`__
     - The name of a built-in algorithm, or a class
     - ``prepare_job``, for each job, and the loss
     - Train the job
   * - `evaluation <#evaluation>`__
     - An ``Evaluation`` subclass. Optional
     - ``accepts``, for each new version
     - Decide whether the version serves

A harness recipe has the same attributes. Its ``algorithm`` is a `HarnessAlgorithm <#harness-algorithm>`__.

The examples run without a server, a model or a GPU, from the root of a `Reef checkout
<../../getting-started/installation.rst#install-reef-on-a-laptop>`__.

Report
------

``Report`` defines the fields of a report, and checks each report that a client sends. Subclass it as a frozen
dataclass.

.. code:: text

   from reef.protocol.reports import Report, ReportValidationError

   class Report:
       def validate(self) -> None                                   # optional: rules between fields

**Fields.** Each field of the dataclass is one field of the report:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Field of the class
     - Where the report has it
   * - ``score``
     - The top-level ``score`` of the body
   * - Another name
     - ``metadata.<name>``

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Type
     - What it takes
   * - ``float``
     - A finite JSON number
   * - ``int``
     - A number with an integral value
   * - ``str``, ``bool``
     - A string; a boolean
   * - ``Mapping[str, str]``
     - An object of strings
   * - ``| None`` after a type
     - Also ``null``

A ``float`` or ``int`` field takes no boolean. A field without a default is required. Reef ignores a field of the report
that the class does not declare.

**Result.** The parsed report, which ``make_sample`` reads as ``context.parsed_report``.

**Example:**

.. code:: python

   from dataclasses import dataclass

   from reef.protocol.reports import Report, ReportValidationError


   @dataclass(frozen=True)
   class SuiteReport(Report):
       score: float
       suite: str
       retries: int = 0

       def validate(self) -> None:
           if self.retries < 0:
               raise ReportValidationError("metadata.retries must not be negative")


   print(SuiteReport.from_dict({"score": 1, "metadata": {"suite": "parser"}}))
   try:
       SuiteReport.from_dict({"score": 1})
   except ReportValidationError as error:
       print(error)

**Output:**

.. code:: text

   SuiteReport(score=1.0, suite='parser', retries=0)
   metadata.suite is required

**Errors:**

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Exception
     - When
     - What happens
   * - ``ReportValidationError``
     - A field is missing or has another type, or ``validate`` raises it
     - The client gets 400 with the message
   * - ``TypeError``
     - A field of the class has a type that the table does not list
     - Correct the class

Control also checks the ``references`` of each report: they must name stored calls. See `a working report
<../../reference/python-protocols.rst#reports>`__.

**Classes that Reef has** (`reef/core/reports/ <../../../reef/core/reports/__init__.py>`__):

- ``ScoredRolloutReport``: a required ``score``.
- ``TeacherContextReport``: an optional ``teacher_context``, the text that a distillation teacher reads beyond the
  student's request, and an optional ``score``.

Samples
-------

``ReportSamples`` turns each valid report into one training example, or skips it. Subclass it when your recipe learns
from reports, and override ``make_sample``.

.. code:: text

   from reef.plugins.samples import ReportContext, ReportSamples, SkippedReport

   class ReportSamples:                           # reef/samples/reports.py
       def make_sample(self, context: ReportContext) -> Sample | SkippedReport

**Input.** ``context``, a ``ReportContext`` (`reports.py <../../../reef/samples/reports.py>`__):

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Value
   * - ``report``
     - ``AgentRecord``
     - The stored report. ``payload`` is its body, and ``references`` its receipts
   * - ``score``
     - ``float | None``
     - The report's ``score``
   * - ``parsed_report``
     - ``Report | None``
     - The report, parsed with the recipe's ``report`` class. None when the recipe names none
   * - ``inferences``
     - ``tuple[AgentRecord, ...]``
     - The calls of the runs that the report references, oldest first, each call once. A call's ``payload``
       holds the request in ``messages`` and the model's answer in ``response``
   * - ``ends``
     - ``tuple[AgentRecord, ...]``
     - The last call of each run, in reference order. Its request holds the whole run
   * - ``require_score()``
     - ``float``
     - The report's ``score``. Raises ``ValueError`` when the report has no finite score, which fails the item of
       the report

**Result:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Return
     - For
   * - ``TrajectorySample``
     - An existing run
   * - ``TaskSample``
     - A Harbor task that the training component runs
   * - ``SkippedReport(reason)``
     - A valid report that trains nothing. The reports after it train. Reef logs the reason as a warning, with the
       report's ID, in the process that makes the samples

The default returns the report's calls as one ``TrajectorySample``, with the report's ``score`` and its ``feedback``
(`make_trajectory <../../../reef/core/trajectory/atif.py>`__). The fields of both types are in `Samples
<../../reference/python-protocols.rst#samples>`__.

**Rules.** ``make_sample`` makes no network call and no model call.

**Example.** Train only the runs that passed:

.. code:: python

   from dataclasses import dataclass

   from reef.plugins.samples import ReportContext, ReportSamples, SkippedReport, WeightTrainingRecipe
   from reef.protocol.samples import Sample
   from reef.testing import OfflinePipeline


   class PassingRuns(ReportSamples):
       def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
           if context.require_score() < 1:
               return SkippedReport("the run failed")
           return super().make_sample(context)


   @dataclass(frozen=True, kw_only=True)
   class PassingRecipe(WeightTrainingRecipe):
       samples = PassingRuns
       algorithm = "sft"


   pipeline = OfflinePipeline(PassingRecipe(), backend="tinker")
   for question, score in (("a", 0), ("b", 1)):
       receipt = pipeline.call([{"role": "user", "content": question}], f"answer to {question}")
       pipeline.report([receipt], score=score)
   for sample in pipeline.samples():
       print([step["message"] for step in sample.trajectory["steps"]])

**Output:**

.. code:: text

   ['b', 'answer to b']

**Errors:**

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Exception
     - When
     - What happens
   * - ``ValueError``
     - The recipe file or the class is wrong. ``require_score()`` also raises it for a report without a score: return
       ``SkippedReport`` first when a client can leave the score out
     - The item of the report fails, and the reports after it wait or fail with it
   * - ``TypeError``
     - ``make_sample`` returns another type
     - The item of the report fails

**Class attributes and other methods.** Override them only when you need them:

.. list-table::
   :header-rows: 1
   :widths: 26 28 46

   * - Member
     - Default
     - Meaning
   * - ``settings_type``
     - ``NoSettings``: no settings
     - The dataclass, a ``PluginSettings`` subclass, that ``recipe.samples`` of the recipe file fills. Read the values
       in ``self.settings``
   * - ``exclusive_sources``
     - ``False``
     - ``True`` when each report has calls of its own. A report that ends then releases them
   * - ``make_grouping()``
     - Each report trains by itself
     - Returns the ``ReportGrouping`` that says which reports train together

Samples without a report
~~~~~~~~~~~~~~~~~~~~~~~~

``TrajectorySamples`` makes training examples from the recorded traffic alone. Subclass it when no client sends reports.

Control links the calls into conversations, and cuts each conversation into runs. A run is the calls after the last cut,
up to the call where it ends. A later call of the conversation starts the next run.

.. code:: text

   from reef.samples.trajectories import TrajectorySamples, TrajectorySet

   class TrajectorySamples:                       # reef/samples/trajectories.py
       def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None
       def trajectory_sample(self, run: TrajectorySet) -> TrajectorySample | None

``run_ends_after`` says when a run ends:

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Input
     - Type
     - Meaning
   * - ``last_call``
     - ``AgentRecord``
     - The call at which the run may end
   * - ``next_call``
     - ``AgentRecord | None``
     - The first later call that continued or retried ``last_call``. None while there is none

It returns the seconds after ``last_call`` at which the run ends there, or None when no run ends there. A run with ``0``
ends as its call arrives. Any other run ends when control next looks after its end time. The default ends a run when
nothing continued its last call for ``recipe.samples.trajectory-idle-seconds`` (300).

``trajectory_sample`` makes the example of a run that ended:

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Input
     - Type
     - Meaning
   * - ``run``
     - ``TrajectorySet``
     - ``calls``, the calls of the run, oldest first, and ``next_call``, the call that ``next_state`` named, or None

It returns a ``TrajectorySample``, or None for a run that trains nothing. The default is the run's calls as one
trajectory, without a reward.

**Example.** Train each call as it arrives:

.. code:: python

   from dataclasses import dataclass

   from reef.plugins.samples import WeightTrainingRecipe
   from reef.protocol.records import AgentRecord
   from reef.samples.trajectories import TrajectorySamples
   from reef.testing import OfflinePipeline


   class EveryCall(TrajectorySamples):
       def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
           return 0


   @dataclass(frozen=True, kw_only=True)
   class EveryCallRecipe(WeightTrainingRecipe):
       samples = EveryCall
       algorithm = "sft"


   pipeline = OfflinePipeline(EveryCallRecipe(), backend="tinker")
   pipeline.call([{"role": "user", "content": "a"}], "answer to a")
   print(len(pipeline.samples()))

**Output:**

.. code:: text

   1

**Other methods.** Override them only when you need them:

.. list-table::
   :header-rows: 1
   :widths: 30 24 46

   * - Member
     - Default
     - Meaning
   * - ``admits(record)``
     - ``True``
     - Whether a call belongs to a conversation, such as an agent's main turns and not its side calls
   * - ``follows(record)``
     - ``None``
     - The ID of the call that ``record`` follows when its messages do not continue it, such as by a session tag
   * - ``next_state(run, next_call)``
     - ``None``
     - The call after the run that the example reads, such as the next state that a judge reads
   * - ``model_call_concurrency``
     - ``0``
     - The number of examples that may call a model at once, for a class with a model judge. ``trajectory_sample`` may
       then block, and must be safe to call from several threads. A trainer never waits for it

**Classes that Reef has:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Class
     - Its runs
   * - ``TrajectorySamples``
     - A conversation, after it is idle
   * - ``InferenceSamples`` (`traces.py <../../../reef/samples/traces.py>`__)
     - Each call by itself, at once: one unscored trace of each call
   * - ``FinishedRunSamples`` (`traces.py <../../../reef/samples/traces.py>`__)
     - Each call by itself; only a call that ends with a final reply trains

Jobs
----

``Jobs`` makes the data of one job from the examples that wait. Subclass it when the order or the choice of the examples
in a job matters. The default of a weight recipe, ``DistillJobData``, keeps the examples as they come.

.. code:: text

   from reef.plugins.samples import Jobs, JobsSettings
   from reef.protocol.training import JobData

   class Jobs:                                    # reef/train/jobs/base.py
       def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData

**Inputs:**

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Input
     - Type
     - Meaning
   * - ``samples``
     - ``tuple[Sample, ...]``
     - The samples of the job, oldest first
   * - ``data_id``
     - ``str``
     - The ID that control gives the job: ``<scenario>:data:<number>`` for a job that starts when enough samples wait,
       and ``<scenario>:request:<request id>`` for a job of a training request

**Result.** A ``JobData`` with the ID ``data_id``. Its ``samples`` are the samples that the job trains, in training
order. The job uses up every sample that it got, also one that the result leaves out. See `Training
<../../reference/python-protocols.rst#training>`__ for the optional request, the sample kinds and the grouping rules.

**Settings.** The recipe file sets them in ``recipe.jobs``:

.. list-table::
   :header-rows: 1
   :widths: 22 14 18 46

   * - Key
     - Type
     - Default
     - Meaning
   * - ``job-samples``
     - Integer
     - Required for weights
     - How many samples start a job
   * - ``buffer-size``
     - Integer
     - ``job-samples``
     - The most samples that one automatic job takes, beside the rest of a group

For more settings, subclass ``JobsSettings`` and name the subclass in ``settings_type``. A class whose settings subclass
only ``PluginSettings`` refuses ``job-samples`` as an unknown field. By convention, the name of a jobs class ends in
``JobData``.

**Example.** Train the best run first:

.. code:: python

   from reef.core.trajectory.atif import trajectory_reward
   from reef.plugins.samples import Jobs, PipelineContext
   from reef.protocol.samples import Sample, TrajectorySample
   from reef.protocol.training import JobData


   class BestFirstJobData(Jobs):
       def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
           return JobData(data_id, tuple(sorted(samples, key=trajectory_reward, reverse=True)))


   def run(reward: float) -> TrajectorySample:
       agent = {"name": "agent", "version": "1"}
       steps = [{"step_id": 1, "source": "user", "message": "Fix the parser"}]
       return TrajectorySample(
           {"schema_version": "ATIF-v1.4", "agent": agent, "steps": steps, "extra": {"reef": {"reward": reward}}}
       )


   jobs = BestFirstJobData(PipelineContext(scenario="demo"), buffer_size=2, job_samples=2)
   data = jobs.make_job_data((run(0.5), run(1.0)), "demo:data:1")
   print(data.data_id, [trajectory_reward(sample) for sample in data.samples])

**Output:**

.. code:: text

   demo:data:1 [1.0, 0.5]

Algorithm
---------

An algorithm trains the weights in each job. Write one when no built-in algorithm uses your feedback as you need it.
Subclass the class of your training backend, ``SlimeAlgorithm`` or ``TinkerAlgorithm``. Both are a ``WeightAlgorithm``.

.. code:: text

   from reef.train.objectives import TrainingSignal

   class WeightAlgorithm:                         # reef/train/objectives.py
       name: str
       max_artifact_lag: int | None = 0           # how old a sample may be; None: any age
       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal
       # and the loss, in the form of the backend

``prepare_job`` runs once for each job, before the training. It decides whether the job trains, and what the loss reads.
The default trains every job without advantages.

**Inputs.** ``prepare_job`` changes neither, and reads no model and no GPU:

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Input
     - Type
     - Meaning
   * - ``data``
     - ``JobData``
     - All the samples of the job
   * - ``state``
     - ``Mapping[str, Any]``
     - The ``next_algorithm_state`` of the job before, empty for the first job

**Result.** A ``TrainingSignal`` (`objectives.py <../../../reef/train/objectives.py>`__):

.. list-table::
   :header-rows: 1

   * - Field
     - Value
   * - ``action``
     - ``"train"``, or ``"skip"``: the job trains nothing and saves no checkpoint
   * - ``next_algorithm_state``
     - The state for the next job. A skipped job does not keep it
   * - ``metrics``
     - Values that the job reports
   * - ``advantages``
     - One value for each trajectory, in the order of the job's data, or None for a loss that reads none

**Example.** Use the score of each run as its advantage, and skip a job without a positive score:

.. code:: python

   from collections.abc import Mapping
   from typing import Any

   from reef.core.trajectory.atif import trajectory_reward
   from reef.protocol.samples import TrajectorySample
   from reef.protocol.training import JobData, trajectories
   from reef.train.objectives import TrainingSignal
   from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss


   class ScoredRuns(ImportanceSamplingLoss):
       name = "scored"

       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           rewards = tuple(trajectory_reward(sample) for sample in trajectories(data))
           jobs = state.get("jobs", 0) + 1
           action = "train" if any(reward > 0 for reward in rewards) else "skip"
           return TrainingSignal(action, {"jobs": jobs}, advantages=rewards)


   def run(reward: float) -> TrajectorySample:
       agent = {"name": "agent", "version": "1"}
       steps = [{"step_id": 1, "source": "user", "message": "Fix the parser"}]
       return TrajectorySample(
           {"schema_version": "ATIF-v1.4", "agent": agent, "steps": steps, "extra": {"reef": {"reward": reward}}}
       )


   print(ScoredRuns().prepare_job(JobData("demo:data:1", (run(0.5), run(1.0))), {}))
   print(ScoredRuns().prepare_job(JobData("demo:data:2", (run(0.0),)), {"jobs": 1}).action)

**Output:**

.. code:: text

   TrainingSignal(action='train', next_algorithm_state={'jobs': 1}, metrics={}, advantages=(0.5, 1.0))
   skip

**The loss** depends on the backend:

.. list-table::
   :header-rows: 1

   * - Backend
     - Base class
     - The loss
   * - Slime
     - ``SlimeAlgorithm``
     - ``loss`` names a function on the GPU workers, or ``loss_type`` names a loss of Slime. ``before_train`` can
       name a function that runs before the workers train the job
   * - Tinker, Spindle
     - ``TinkerAlgorithm``
     - ``loss_fn`` names a loss of Tinker, and ``inputs(rows, ...)`` gives the values that it reads

`Write an algorithm <../../developer-guide/write-an-algorithm.rst>`__ lists every member of ``WeightAlgorithm``,
``SlimeAlgorithm`` and ``TinkerAlgorithm``.

**How old a sample may be.** A sample records the artifact that sampled it (``TrajectorySample.artifact_id``), and
whether a model sampled its training turns at all (``TrajectorySample.policy_sampled``). The algorithm decides how old
its data may be:

- ``max_artifact_lag`` is how many artifacts a sample may lag behind the served one. ``0``, the default, trains only
  the data of the served artifact: an on-policy loss. ``None`` trains data of any age.
- ``recipe.algorithm.max-artifact-lag`` of the recipe file sets another bound.
- Control applies the bound when it stores a sample and when the served artifact changes. It marks the
  older samples stale, and no automatic job takes them.
- A sample whose training turns no model sampled, such as an SFT demonstration, and a ``TaskSample`` never go stale.
  A recipe that trains no weights, such as a harness recipe, judges no sample stale.

**Name it in a recipe.** The attribute ``algorithm`` takes the name of a built-in algorithm, one class, or one class for
each backend. The deployment's ``training.backend`` selects the class that runs. A job names a built-in algorithm by its
name, and a class as ``package.module:Class``, so the class must be importable where the backend runs.
``recipe.algorithm`` of the recipe file sets its options, which each job carries as ``algorithm_options``.

**Errors:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Error
     - When
   * - 400 at the mount
     - The recipe has no class for the deployment's backend, or names a built-in algorithm that the backend does not
       have
   * - The job fails
     - ``prepare_job`` raises an exception

**Built-in algorithms.** Name them by their name:

- ``sft`` on both backends: cross-entropy on each reply of the model.
- ``slime_dataset`` on Slime: Slime's own rollouts and loss on a prompt dataset.
- ``sdft``, ``opd`` and ``sdpo`` on Slime: distillation from a teacher's distribution over the student's own reply
  (`SDFT <../../../recipes/sdft/README.md>`__, `OPD <../../../recipes/opd/README.md>`__,
  `SDPO <../../../recipes/sdpo/README.md>`__). A recipe file names one in ``recipe.config.job-parameters.objective``
  and gives its options as ``algorithm_options`` there.
- ``opsd`` on Slime: on-policy self-distillation of scored attempts (`arXiv:2601.18734
  <https://arxiv.org/abs/2601.18734>`__). A sample whose teacher request (``extra.reef.teacher``) holds a hint distils
  the model that reads the hint. A sample without a teacher request distils the weights of the start, with the weight
  ``anchor-weight``, when its score is ``success-reward-threshold`` or more, and has no target below it. The algorithm
  writes no hint: the samples come with it.
- ``tttd`` on both backends: TTT-Discover's adaptive-entropic advantages of each comparison set, with a KL penalty
  to the frozen base model (`TTT-Discover <../../../recipes/tttd/README.md>`__ trains it).
- ``group_mean_baseline`` on Tinker: each trajectory's advantage is its reward minus the mean reward of its group, on
  Tinker's importance-sampling loss. In a task job, the rollouts of one task form one group. The advantage is not
  divided by the group's standard deviation, so rewards that differ a little give small advantages. A job whose
  groups each have equal rewards trains nothing. The algorithm has no options.
- ``openclawrl`` on Slime: OpenClaw-RL's judged reward and distillation toward a frozen teacher that reads a hint
  (`OpenClaw-RL <../../../recipes/openclawrl/README.md>`__ trains it).
- ``sao`` on Slime: SAO's critic beside the policy, which trains on single scored rollouts
  (`SAO <../../../recipes/sao/README.md>`__).

**Base classes to subclass on Tinker:**

- ``ImportanceSamplingLoss`` (`losses.py <../../../reef/train/tinker_backend/objectives/losses.py>`__): the trajectory's
  advantage on each trained token.
- ``ScoreCenteredLoss`` (the same file): Spindle's ``cispo`` loss with score centering.
- ``TinkerCustomLoss`` (`base.py <../../../reef/train/tinker_backend/objectives/base.py>`__): a loss that the Reef host
  computes, with torch.

Harness algorithm
~~~~~~~~~~~~~~~~~

A ``HarnessAlgorithm`` edits the harness tree in each job of a harness recipe. Write one when a method must run as a
training job of Reef. A recipe directory, such as `GEPA <../evolve-your-harness.rst>`__, evolves a harness without one.

.. code:: text

   from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob

   class HarnessAlgorithm:                        # reef/train/harness_backend/contract.py
       def run(self, job: HarnessJob) -> None
       @classmethod
       def check_recipe(cls, config, descriptor, evaluation) -> None   # optional
       @classmethod
       def job_samples(cls, config) -> int | None                      # optional

**Input.** Reef calls ``run`` once for each job. ``job`` has two members:

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - Member
     - Type
     - Meaning
   * - ``workspace``
     - ``Workspace``
     - The directories of the job, new for each job
   * - ``services``
     - ``Services``
     - The models (``models``), the coding agent (``run_agent``), the gateway for images, embeddings, speech and
       decisions (``multimodal``), the check of a tree (``check``) and the evaluation (``evaluate``). Take a model, an
       agent or a gateway only from here

.. list-table::
   :header-rows: 1

   * - Directory of ``job.workspace``
     - Holds
   * - ``harness/``
     - A copy of the tree that serves. What the method leaves here is the candidate
   * - ``material/``
     - The traces and the tasks of the job
   * - ``state/``
     - The method's files from the job before. What it leaves here goes to the next job
   * - ``scratch/``
     - Temporary files. Reef removes them when the job ends
   * - ``output/``
     - The method's summary of the job

**Result.** ``run`` returns nothing. The tree that it leaves in ``harness/`` is the candidate. An unchanged tree skips
the job.

**Rules.** Write only files that a part of the adapter takes: ``workspace.host()["parts"]`` lists them. Wrap trace
text in ``untrusted_text`` before a model reads it. Keep credentials out of the tree.

**Example.** Add a rule after a failed run:

.. code:: python

   from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob


   class AddLesson(HarnessAlgorithm):
       def run(self, job: HarnessJob) -> None:
           failed = [trace for trace in job.workspace.traces() if trace.score == 0]
           if not failed:
               return  # The tree is unchanged, so Reef skips the job.
           rules = job.workspace.harness / "rules.md"
           text = rules.read_text(encoding="utf-8") if rules.is_file() else ""
           if text and not text.endswith("\n"):
               text += "\n"
           rules.write_text(text + "Check the result before you answer.\n", encoding="utf-8")
           job.workspace.write_output(summary=f"Added a lesson from {len(failed)} failed runs.")

After a job with one failed run and the rules ``Be exact.``, the candidate's ``rules.md`` holds:

.. code:: text

   Be exact.
   Check the result before you answer.

A recipe file names the method in ``recipe.config.evolution.method`` (`Harness evolution
<recipe-file.rst#harness-evolution>`__): the built-in one by its name, ``reefine``, and yours by its
``package.module:ClassName``.

**Optional class methods:**

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Method
     - Default
     - Meaning
   * - ``check_recipe``
     - Refuses nothing
     - Runs when the recipe loads, with the method's config, the adapter and the ``evolution.evaluation`` section.
       Raise ``PluginConfigError`` for a recipe that the method cannot run
   * - ``job_samples``
     - None: any number
     - The number of runs that one job of the method reads. The harness recipe gives it to a ``TraceJobData`` job stage,
       and refuses a ``recipe.jobs.job-samples`` or ``recipe.jobs.buffer-size`` of another size

**Errors:**

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Exception
     - When
     - What happens
   * - ``PluginConfigError``
     - ``check_recipe`` refuses the recipe
     - The mount answers 400
   * - Any exception
     - ``run`` raises it
     - The job fails, and Reef keeps none of its changes

Evaluation
----------

An ``Evaluation`` decides whether Reef accepts a version that training made. Write one when a version must earn its
place, for example with a minimum score.

.. code:: text

   from reef.protocol.evaluation import Evaluation, VersionScores

   class Evaluation:
       sides: tuple[str, ...] = ("candidate",)
       def accepts(self, scores: VersionScores) -> bool

``sides`` names the versions whose scores ``accepts`` reads. Before it asks, Reef runs the evaluation tasks with each
side:

.. list-table::
   :header-rows: 1
   :widths: 38 38 24

   * - ``sides``
     - Tasks run with
     - Recipe
   * - ``()``
     - No version: no task runs
     - Weights, harness
   * - ``("candidate",)``, the default
     - The new version
     - Weights, harness
   * - ``("candidate", "current")``
     - The new version and the one that it would replace
     - Harness only

**Input.** ``scores``, a ``VersionScores``:

.. list-table::
   :header-rows: 1

   * - Member
     - Value
   * - ``candidate``
     - The scores of the new version, a ``RolloutScores``: for each task, one ``RolloutScore`` for each run. A
       score's ``value`` is None when the run failed
   * - ``current``
     - The same for the version that the new one would replace
   * - ``mean_score``, ``current_mean_score``
     - Each side's mean over its own scored runs
   * - ``paired_means()``
     - ``candidate_mean`` and ``current_mean`` over the runs that both sides scored, ``paired`` and ``dropped``
       (counts of pairs), and ``difference``. Use it to compare two versions

**Result.** True accepts the version. Decide from ``scores`` alone. Reef builds the class without arguments.

**Example.** Accept a mean score of at least a half:

.. code:: python

   from reef.protocol.evaluation import Evaluation, RolloutScore, RolloutScores, VersionScores


   class PassHalf(Evaluation):
       def accepts(self, scores: VersionScores) -> bool:
           return scores.mean_score is not None and scores.mean_score >= 0.5


   runs = RolloutScores.by_task(["parser", "lexer"], [RolloutScore.scored(1), RolloutScore.scored(0)])
   print(PassHalf().accepts(VersionScores(candidate=runs)))
   print(PassHalf().accepts(VersionScores()))

**Output:**

.. code:: text

   True
   False

**Errors:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Exception
     - When
   * - ``TypeError``, when Python defines the class
     - A weight recipe's ``evaluation`` names the side ``current``
   * - ``ValueError`` from ``paired_means()``
     - The two sides did not run the same tasks the same number of times

**Where the scores of a weight recipe come from.** The evaluation runs the tasks of the scenario's ``eval`` split, as
the scenario's ``artifact_evaluation`` setting sets. Without ``artifact_evaluation``, a class that reads scores lets
no version serve (`Write a recipe <../../developer-guide/write-a-recipe.rst#the-evaluation>`__).

When control asks
~~~~~~~~~~~~~~~~~

For a weight recipe, control asks the class that decides (`Who decides
<../../developer-guide/write-a-recipe.rst#who-decides>`__) at two moments. The method that it calls depends on the
kind of class:

.. list-table::
   :header-rows: 1

   * - Class that decides
     - When a training step publishes a version
     - When an evaluation of the version finishes
   * - ``Evaluation`` with ``sides = ()``
     - ``accepts(VersionScores())``, with empty scores. True: the version serves at once
     - Nothing
   * - ``Evaluation`` with ``sides = ("candidate",)``, such as ``PassingVersions`` of `Write a recipe
       <../../developer-guide/write-a-recipe.rst#the-evaluation>`__
     - Nothing: the version does not serve yet
     - ``accepts(scores)``, with the new version's scores in ``scores.candidate``. True: the version serves
   * - ``ActivationRule``, such as ``always``, ``never`` and ``evaluated``
     - ``activates(made)``. True: the version serves at once
     - ``activates_evaluated(artifact_id, evaluation)``, with the scores in ``evaluation.scores``, a
       ``PolicyEvaluation``. True: the version serves. The default returns False

Control calls the method of the second column after each evaluation of the version: the one that
``artifact_evaluation`` starts, and one that a client asks for. For a weight recipe, control never calls ``accepts``
of an ``ActivationRule``. The inherited ``accepts`` answers as ``activates`` for empty scores, and False for any
scores. So a rule that reads scores decides in ``activates_evaluated``, and overrides ``accepts`` only where
something else calls it, such as a test with ``VersionScores``. Reef refuses to mount a rule that names a side in
``sides`` and does not override ``activates_evaluated``: its evaluations would activate nothing. The contract of a rule is in `Activation rule
<../../developer-guide/production-interfaces.rst#activation-rule>`__.

A harness recipe's training job calls ``accepts(scores)`` of the recipe's ``evaluation`` once, right after the
method, and keeps the tree when it returns True. The activation rule then decides, as in the last row, whether the
kept version serves.

What acceptance changes
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Recipe
     - Accepted
     - Not accepted
     - The tasks
   * - Weights
     - Serves
     - Is stored, and does not serve
     - The scenario's ``eval`` split, run as ``artifact_evaluation`` sets; the evaluation service runs them
   * - Harness
     - Is kept as a new version of the tree
     - Is dropped
     - ``recipe.config.evolution.evaluation``; the training job runs them after the method

Built-in rules
~~~~~~~~~~~~~~

Reef constructs a recipe's ``evaluation`` without arguments. Choose a class that provides defaults for all settings.

.. list-table::
   :header-rows: 1

   * - Class
     - Recipe
     - Sides
     - Accepts
     - Config
   * - ``AlwaysActivate``
     - Weights
     - None
     - Every version. The default of a weight recipe
     - Optional: ``review_kinds``, in the recipe file's ``activation`` section
   * - ``NeverActivate``
     - Weights
     - None
     - No version. A person selects what serves
     - None
   * - ``EvaluatedActivation``
     - Weights
     - Candidate
     - A version whose mean score is at least ``min_mean_score``
     - Required: ``min_mean_score``. Optional: ``min_scored_share``. Not a recipe class's ``evaluation``: the
       recipe fails to load. Name ``evaluated`` in the recipe file's ``activation`` section
   * - ``NoEvaluationPolicy``
     - Harness
     - None
     - Every tree
     - None
   * - ``FloorPolicy``
     - Harness
     - Candidate
     - A tree whose every task reaches ``floor_score``
     - ``recipe.config.evolution.evaluation``; ``floor-score`` is 1.0 and ``min-scored-share`` is 0 by default
   * - ``ComparePolicy``
     - Harness
     - Candidate and current
     - A tree that scores better than the current tree
     - ``recipe.config.evolution.evaluation``; ``statistic``, ``min-margin`` and ``min-scored-share`` have defaults

``AlwaysActivate``, ``NeverActivate`` and ``EvaluatedActivation`` are activation rules (``ActivationRule``):
``Evaluation`` classes that the ``activation`` section of a recipe file names with a config
(`the activation section <recipe-file.rst#the-activation-section>`__). For a weight recipe, that section
replaces the recipe's ``evaluation`` class, and a scenario's ``activation`` setting replaces both.
