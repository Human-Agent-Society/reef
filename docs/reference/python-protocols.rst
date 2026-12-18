Python protocols
================

``reef.protocol`` defines the Python values that a recipe and a learning algorithm share.
A recipe can turn a reported run into a training example, group examples into a job and decide
whether to accept the result. You can test each decision on your laptop.

.. container:: config

   ``reef.protocol.records``
       `Read a model call or a report <#records>`__

   ``reef.protocol.reports``
       `Define the feedback your recipe needs <#reports>`__

   ``reef.protocol.samples``
       `Choose which examples to keep <#samples>`__

   ``reef.protocol.training``
       `Read the inputs to one job <#training>`__

   ``reef.protocol.evaluation``
       `Decide whether to accept a version <#evaluation>`__

   ``reef.protocol.recipe``
       `Schedule training and evaluation <#recipe-programs>`__

Use Python 3.12 or newer in a `Reef checkout <../getting-started/installation.rst#install-reef-on-a-laptop>`__.
Run each example independently from the repository root. The modules use only the Python standard library.
The examples need no server, model or GPU.

Records
-------

An ``AgentRecord`` describes one event. Read ``request_type`` to distinguish a model call
(``RequestType.INFERENCE``) from feedback (``RequestType.REPORT``).

- ``agent_record_id`` is this event's receipt. A report has its own receipt.
  Its ``references`` identify the last call of each trajectory it grades.
- ``payload`` holds the original data. For a report, the recipe can parse it into a typed ``Report``.
- ``artifact_id`` identifies the version that answered a call when known. It can be ``None``.

In a `report-based recipe <../user-guide/recipes/recipe-classes.rst#samples>`__, read the report record
from ``context.report`` and the calls from ``context.inferences``.

Reports
-------

Suppose a coding agent reports whether its tests passed and which suite it ran.
Declare the fields you need on a frozen ``Report`` subclass. Reef reads ``score`` at the top level
and other declared fields under ``metadata``.

.. code:: python

   from dataclasses import dataclass

   from reef.protocol.records import AgentRecord, RequestType
   from reef.protocol.reports import Report


   @dataclass(frozen=True)
   class TestResult(Report):
       score: float
       suite: str


   record = AgentRecord.create(
       scenario="coding",
       request_type=RequestType.REPORT,
       payload={
           "references": ["call-17"],
           "score": 0,
           "metadata": {"suite": "parser"},
       },
   )
   result = TestResult.from_dict(record.payload)
   print(record.references[0], result.suite, result.score)

.. code:: text

   call-17 parser 0.0

Remove ``suite`` and ``from_dict`` raises ``ReportValidationError``. A field without a default is required.
A score of zero is valid feedback. The recipe decides whether to train on it.

Use ``TestResult.json_schema()`` to inspect the accepted fields. Use ``result.to_dict(references=record.references)``
to build a report body. Sending the body requires real receipts from the scenario.
See `report field types and validation <../user-guide/recipes/recipe-classes.rst#report>`__.

Samples
-------

A ``Sample`` is one example. Choose the type by what the algorithm will do with it.

- Use ``TrajectorySample`` to learn from an existing run. Its ``trajectory`` is an ATIF document
  with an ``ATIF-v`` version, an ``agent`` object and nonempty ``steps``.
  Set ``group_id`` when the algorithm compares related runs.
- Use ``TaskSample`` to have the algorithm run a task. Its ``task_path`` points to a Harbor directory.
  ``metadata`` describes the task. ``files`` can identify a stored copy through ``TaskFiles``.
- Both types can carry ``source_agent_record_ids`` to identify the records they came from.

Import the base class for your method from ``reef.samples``. The method determines what you return.

- For one report, implement ``ReportSamples.make_sample(context)``.
  Return one ``Sample`` or use ``SkippedReport(reason)`` from ``reef.samples``.
- For a record set, implement ``Samples.make_samples(record_set)``.
  Pass a nonempty tuple to ``SampleResult.ready(samples)`` or return ``SampleResult.skipped()``.

See `how to skip a valid report <../developer-guide/write-a-recipe.rst#the-samples>`__.
If you `generate tasks <../user-guide/recipes/generated-tasks.rst>`__, import generator types
from ``reef.protocol.samples.generator``. A ``TaskGenerationRequest`` carries the source material.
A ``TaskRollout`` describes one attempt to solve a generated task.

Training
--------

``JobData`` groups the samples for one training job in training order. Its ``data_id`` identifies the
input data. When a user requested the job, ``request`` can carry a ``TrainingRequest`` with the requested
change and parameters. Check for ``None`` before reading it.

For example, a method can ask the model to try a parser task again. This local test builds the input
without opening the task directory or submitting a job.

.. code:: python

   from pathlib import Path

   from reef.protocol.samples import TaskSample
   from reef.protocol.training import JobData, TrainingRequest

   task = TaskSample(Path("tasks/parser"), source_agent_record_ids=("call-17",))
   request = TrainingRequest(text="Handle empty files", session="s1", artifact_id="v1")
   data = JobData("coding:request:1", (task,), request=request)
   print(data.sample_kind, data.sample_count, data.request.text)

.. code:: text

   task 1 Handle empty files

Keep tasks and trajectories in separate jobs. For a trajectory algorithm, ``trajectories(data)``
returns the examples in order and raises ``TypeError`` on a task. ``trajectory_groups(data)``
also requires a ``group_id`` on every example and contiguous rows for each group.

A weight algorithm's `prepare_job <../developer-guide/write-an-algorithm.rst#the-smallest-algorithm>`__
reads ``JobData`` and returns a training signal. After the job ends, ``JobOutcome`` describes its
``finished`` or ``failed`` event and metrics. A failed job also carries a nonempty ``error`` string.

Evaluation
----------

An ``Evaluation`` decides whether to accept a trained version. Implement ``accepts(scores)``
using only the supplied ``VersionScores``. This rule accepts a mean of at least 0.5.

.. code:: python

   from reef.protocol.evaluation import Evaluation, RolloutScore, RolloutScores, VersionScores


   class PassHalf(Evaluation):
       def accepts(self, scores: VersionScores) -> bool:
           mean = scores.mean_score
           return mean is not None and mean >= 0.5


   runs = RolloutScores.by_task(
       ["parser", "lexer", "formatter"],
       [RolloutScore.scored(1), RolloutScore.scored(0), RolloutScore.failed()],
   )
   scores = VersionScores(candidate=runs)
   print(scores.mean_score, PassHalf().accepts(scores))
   print(PassHalf().accepts(VersionScores()))

.. code:: text

   0.5 True
   False

The lexer scored zero, so it counts in the mean. The formatter failed to run, so it contributes
no score. With no scored runs, the mean is ``None`` and this rule declines the version.

A harness recipe can score both the candidate and the current version. Use ``scores.paired_means()``
to compare only runs that scored on both sides. Independent means can cover different tasks.
The two sides must run the same tasks in the same order with the same repeat count.
A mismatch raises ``ValueError``.
See `when Reef calls the rule <../user-guide/recipes/recipe-classes.rst#evaluation>`__.

Recipe programs
---------------

Use ``call`` when one job depends on the result of another. You can inspect a call locally.
This example selects a trajectory set for a named trainer. Building the call submits no work.

.. code:: python

   from reef.protocol.recipe import call
   from reef.protocol.training import TrainingSource

   source = TrainingSource("set", "examples")
   job = call(
       "recipe.run",
       name="fit",
       inputs={"start": "M0", "sets": [source.selector()]},
   )
   print(job.name, job.inputs["start"], job.inputs["sets"])

.. code:: text

   fit M0 [{'name': 'examples'}]

Inside ``async def run(inputs)``, use ``result = await job`` to request the operation.
The child receives only the inputs you supply. Its return value becomes ``result``.
For the weight trainer, use ``result["artifact_id"]`` as the next job's starting point.

See the `two-job program <../user-guide/recipes/recipe-programs.rst#run-a-recipe>`__
for the full function and its configuration. Reef can `replay the function
<../user-guide/recipes/recipe-programs.rst#how-replay-works>`__, so keep decisions deterministic.

Which interface do I need?
--------------------------

- To connect an agent and submit feedback, use `reef-client <../user-guide/connect-an-agent.rst>`__
  or the `HTTP API <http-api.rst>`__.
- To select a recipe or register a program, edit `the recipe file <../user-guide/recipes/recipe-file.rst>`__.
  ``protocol: reef.recipe/v1`` identifies the format of a named entry. Use ``Entry.from_json``
  from ``reef.protocol.recipe`` to check its structure without loading the program.
- To replace a serving runtime, training backend or storage provider, see
  `Production interfaces <../developer-guide/production-interfaces.rst>`__.
