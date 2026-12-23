Python protocols
================

``reef.protocol`` defines the Python values that a recipe and a learning algorithm share: records, reports, samples,
job data and scores. The modules use only the Python standard library, so you can test each decision on your laptop.

.. list-table::
   :header-rows: 1

   * - Module
     - What you do with it
     - Classes and functions
   * - ``reef.protocol.records``
     - `Read a model call or a report <#records>`__
     - `AgentRecord`_, `RequestType`_
   * - ``reef.protocol.reports``
     - `Define the feedback your recipe needs <#reports>`__
     - `Report`_
   * - ``reef.protocol.samples``
     - `Choose which examples to keep <#samples>`__
     - `TrajectorySample`_, `TaskSample`_, `TaskFiles`_, `SampleResult`_
   * - ``reef.protocol.samples.generator``
     - `Generate tasks <#task-generation>`__
     - `TaskGenerationRequest`_, `TaskRollout`_
   * - ``reef.protocol.training``
     - `Read the inputs to one job <#training>`__
     - `JobData`_, `TrainingRequest`_, `trajectories`_, `trajectory_groups`_, `JobOutcome`_, `TrainingSource`_
   * - ``reef.protocol.evaluation``
     - `Decide whether to accept a version <#evaluation>`__
     - `Evaluation class`_, `VersionScores`_, `RolloutScore`_, `RolloutScores`_, `PairedMeans`_

Use Python 3.12 or newer in a `Reef checkout <../getting-started/installation.rst#install-reef-on-a-laptop>`__.
Run each example on its own from the repository root. The examples need no server, model or GPU.

Each class here except ``RequestType``, ``Evaluation`` and ``SampleStatus`` is a frozen dataclass: a constructor
checks its arguments, and code cannot assign a field afterwards. ``MessageError`` of ``reef.protocol.base`` is a
``ValueError``.

Records
-------

A record is one stored event of a scenario: a model call, or a report about one or more runs. Its ID is the receipt
that a client quotes back.

RequestType
~~~~~~~~~~~

Tells a model call from a report. It is a string enum:

.. list-table::
   :header-rows: 1

   * - Member
     - Value
     - The record is
   * - ``RequestType.INFERENCE``
     - ``"inference"``
     - A model call
   * - ``RequestType.REPORT``
     - ``"report"``
     - A report

AgentRecord
~~~~~~~~~~~

Holds one record. In a `report-based recipe <../user-guide/recipes/recipe-classes.rst#samples>`__, Reef gives you the
report's record as ``context.report`` and the model calls as ``context.inferences``. In a test, make one with
``create``.

.. code-block:: python

   AgentRecord.create(*, scenario: str, request_type: RequestType, payload: Mapping[str, Any],
                      agent_record_id: str | None = None, created_at: float | None = None,
                      references: tuple[str, ...] | None = None, artifact_id: str | None = None) -> AgentRecord

.. list-table::
   :header-rows: 1

   * - Argument, and field of the record
     - Type
     - Default of ``create``
     - Meaning
   * - ``scenario``
     - ``str``
     - Required
     - The scenario of the event
   * - ``request_type``
     - ``RequestType``
     - Required
     - A model call or a report
   * - ``payload``
     - ``Mapping[str, Any]``
     - Required
     - The original data. For a report, ``Report.from_dict`` parses it.
   * - ``agent_record_id``
     - ``str``
     - A new random ID
     - The receipt of this event. A report has a receipt of its own.
   * - ``created_at``
     - ``float``
     - Now
     - Seconds since the Unix epoch
   * - ``references``
     - ``tuple[str, ...]``
     - ``payload["references"]``, else ``()``
     - For a report: the receipt of the last call of each run that it scores
   * - ``artifact_id``
     - ``str | None``
     - ``None``
     - The version that answered the call, or ``None`` when it is not known

``record.to_json()`` gives a JSON object with the same seven fields, and ``AgentRecord.from_json(value)`` reads it
back. For an example, see `Report`_.

.. list-table::
   :header-rows: 1

   * - Error
     - Cause
   * - ``ValueError``
     - ``references`` of the payload is not a list of strings, or ``artifact_id`` is empty
   * - ``KeyError``, ``TypeError``, ``ValueError``
     - ``from_json`` reads an object with a missing or a malformed field

Reports
-------

A report is the feedback of a client on its runs. Its type is a class of the recipe, so that Reef can refuse a report
that lacks what the recipe reads.

Report
~~~~~~

The base class of a report type. Declare each field that your recipe needs on a frozen dataclass that subclasses it.

.. list-table::
   :header-rows: 1

   * - Annotation of a field
     - JSON values that it takes
   * - ``float``
     - A finite number, and not a boolean
   * - ``int``
     - A number with an integral value, such as ``2`` or ``2.0``, and not a boolean
   * - ``str``, ``bool``
     - A string, a boolean
   * - ``Mapping[str, str]``
     - An object whose values are strings
   * - One of these followed by ``| None``
     - Also ``null``

The field ``score`` is the top-level ``score`` of the report. Each other field is ``metadata.<field>``. A field
without a default is required.

The methods:

.. code-block:: python

   Report.from_dict(payload: Mapping[str, Any]) -> Report                       # class method
   Report.validate() -> None                                                    # you can override it
   Report.to_dict(*, references: Sequence[str] = (), agent_record_id: str | None = None) -> dict[str, Any]
   Report.json_schema() -> dict[str, Any]                                       # class method

.. list-table::
   :header-rows: 1

   * - Method
     - What it does
     - Result
   * - ``from_dict(payload)``
     - Parses the payload of a report. It ignores each key that the class does not declare.
     - A value of your class
   * - ``validate()``
     - Your rules between fields. It runs on each parse and each construction.
     - Nothing. Raise ``ReportValidationError`` to refuse the report.
   * - ``to_dict(references=..., agent_record_id=...)``
     - Builds the body of ``POST /reef/report``. ``references`` are the receipts that the report scores, and
       ``agent_record_id`` an ID that you choose for the report.
     - The body, without the fields that have their default value
   * - ``json_schema()``
     - Describes the bodies that the type accepts
     - A JSON Schema, draft 2020-12

For example, a coding agent reports whether its tests passed and which suite it ran:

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
   print(result.to_dict(references=record.references))

.. code:: text

   call-17 parser 0.0
   {'score': 0.0, 'metadata': {'suite': 'parser'}, 'references': ['call-17']}

A score of zero is valid feedback. The recipe decides whether to train on it.

.. list-table::
   :header-rows: 1

   * - Error
     - Cause
     - What to do
   * - ``ReportValidationError``
     - A required field is missing, a value has the wrong type, or ``validate`` refuses the report. The message names
       the field, such as ``metadata.suite is required``. Over HTTP, Reef answers 400 with this message.
     - Correct the report
   * - ``TypeError``
     - The class declares a field with an annotation that is not in the table above. The first parse raises it.
     - Correct the class

`Report field types and validation <../user-guide/recipes/recipe-classes.rst#report>`__ says how a recipe names the
class.

Samples
-------

A sample is one example that a job trains. ``Sample`` is ``TrajectorySample | TaskSample``. Choose the type by what
the algorithm will do with it:

- `TrajectorySample`_: the algorithm learns from a run that exists.
- `TaskSample`_: the algorithm runs a task, and learns from the new run.

A samples class makes the samples. Import its base class from ``reef.samples``. The method that you implement
determines what you return:

.. list-table::
   :header-rows: 1

   * - Base class
     - Method
     - Return value
   * - ``ReportSamples``: one sample for each report
     - ``make_sample(context)``
     - One ``Sample``, or ``SkippedReport(reason)`` of ``reef.samples``
   * - ``Samples``: samples from a set of records
     - ``make_samples(record_set)``
     - A `SampleResult`_

`Recipe classes: samples <../user-guide/recipes/recipe-classes.rst#samples>`__ has the methods, and `how to skip a valid
report <../developer-guide/write-a-recipe.rst#the-samples>`__ an example.

TrajectorySample
~~~~~~~~~~~~~~~~

Holds one run, as a document of the Agent Trajectory Interchange Format (ATIF).

.. code-block:: python

   TrajectorySample(trajectory: Mapping[str, Any], group_id: str | None = None,
                    source_agent_record_ids: tuple[str, ...] = ())

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``trajectory``
     - ``Mapping[str, Any]``
     - Required
     - The ATIF document: a ``schema_version`` that starts with ``ATIF-v``, an ``agent`` object, and a list
       ``steps`` that is not empty. Reef's own fields are in ``extra.reef``.
   * - ``group_id``
     - ``str | None``
     - ``None``
     - The comparison group of the run, for an algorithm that compares related runs. ``None`` is a run on its own.
   * - ``source_agent_record_ids``
     - ``tuple[str, ...]``
     - ``()``
     - The IDs of the records that the run came from

.. list-table::
   :header-rows: 1

   * - Member
     - Result
   * - ``metadata``
     - The object ``extra.reef``, such as its ``reward``; empty when the document has none
   * - ``training``
     - The object ``extra.reef.training``: the training fields, such as tokens and the loss mask
   * - ``artifact_id``
     - The version that produced the run, or ``None`` when the document names none
   * - ``policy_sampled``
     - ``False`` when a model did not sample the turns that train, as in a demonstration; else ``True``
   * - ``with_metadata(**fields)``, ``with_training(**fields)``
     - A new sample with these fields set. The old one does not change.

.. code:: python

   from reef.protocol.samples import TrajectorySample

   run = TrajectorySample(
       {
           "schema_version": "ATIF-v1.7",
           "agent": {"name": "coder", "version": "1"},
           "steps": [{"step_id": 1, "source": "user", "message": "Fix the parser"}],
       },
       source_agent_record_ids=("call-17",),
   )
   scored = run.with_metadata(reward=1.0)
   print(scored.metadata, run.metadata)

.. code:: text

   {'reward': 1.0} {}

.. list-table::
   :header-rows: 1

   * - Error
     - Cause
   * - ``ValueError``
     - The document has no ATIF version, no ``agent`` object or no step
   * - ``TypeError``
     - An argument has the wrong type. ``source_agent_record_ids`` must be a tuple of strings that are not empty.

The constructor checks only these parts of the document. The training backend checks the rest.

TaskSample
~~~~~~~~~~

Holds one Harbor task: a directory with an instruction, an environment and a verifier. The constructor reads no file
and starts no rollout.

.. code-block:: python

   TaskSample(task_path: Path, source_agent_record_ids: tuple[str, ...] = (),
              metadata: Mapping[str, Any] = {}, files: TaskFiles | None = None)

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``task_path``
     - ``pathlib.Path``
     - Required
     - The task directory
   * - ``source_agent_record_ids``
     - ``tuple[str, ...]``
     - ``()``
     - The IDs of the records that the task came from
   * - ``metadata``
     - ``Mapping[str, Any]``
     - ``{}``
     - JSON values that describe the task
   * - ``files``
     - ``TaskFiles | None``
     - ``None``
     - The name of the directory in the task file store. A job of a deployment needs it: Reef refuses to write a task
       without it into the job's data.

A wrong type raises ``TypeError``. `JobData`_ has an example.

TaskFiles
~~~~~~~~~

Names one task directory in the task file store: ``TaskFiles(partition: str, digest: str)``. ``partition`` is the
part of the store that keeps the directory, and ``digest`` the digest of its files. An empty value raises
``ValueError``. Reef makes the value; your code passes it on.

SampleResult
~~~~~~~~~~~~

Says what a samples class made of one set of records. ``Samples.make_samples`` returns it.

.. code-block:: python

   SampleResult.ready(samples: tuple[Sample, ...]) -> SampleResult
   SampleResult.skipped() -> SampleResult

.. list-table::
   :header-rows: 1

   * - Call
     - Meaning
   * - ``SampleResult.ready(samples)``
     - The set trains as ``samples``, a tuple that is not empty
   * - ``SampleResult.skipped()``
     - The set cannot train. Reef ends its records.

The result has ``status`` (``SampleStatus.READY`` or ``SampleStatus.SKIPPED``) and ``samples``. ``ready`` with no
sample raises ``ValueError``.

Task generation
~~~~~~~~~~~~~~~

``reef.protocol.samples.generator`` has the values of a recipe that
`generates tasks <../user-guide/recipes/generated-tasks.rst>`__.

TaskGenerationRequest
^^^^^^^^^^^^^^^^^^^^^

Holds the source material of one call to a task generator.

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Default
     - Meaning
   * - ``source_records``
     - ``tuple[AgentRecord, ...]``
     - Required
     - Distinct records of one scenario. ``()`` generates from the description only.
   * - ``description``
     - ``str``
     - Required
     - What to generate. It must not be blank.
   * - ``assets``
     - ``tuple[Path, ...]``
     - ``()``
     - Files or directories on the caller's machine
   * - ``asset_files``
     - ``Mapping[str, str]``
     - ``{}``
     - Relative file names, each with its UTF-8 text. Give ``assets`` or ``asset_files``, not both.
   * - ``generation``
     - ``int``
     - ``0``
     - The number of the request among the requests of the recipe

A wrong value raises ``ValueError`` or ``TypeError``.

TaskRollout
^^^^^^^^^^^

Describes one attempt to solve a generated task. The task runner makes it. A recipe reads these fields:

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Meaning
   * - ``task_path``, ``name``
     - ``Path``, ``str``
     - The task
   * - ``rollout_id``
     - ``str``
     - The attempt
   * - ``reward``
     - ``float | None``
     - The score of the attempt, or ``None`` when it has none. Zero is a score.
   * - ``rewards``
     - ``Mapping[str, float]``
     - The named values that the verifier gave
   * - ``error``
     - ``str``
     - Why the attempt failed; empty when it did not
   * - ``is_infrastructure_failure``
     - ``bool``
     - Whether the attempt has no score and has an error
   * - ``receipts``
     - ``tuple[str, ...]``
     - The IDs of the stored model calls
   * - ``trial_uri``
     - ``str | None``
     - Where Harbor keeps the trial

The docstring of the class (`generator.py <../../reef/protocol/samples/generator.py>`__) has the fields that a
training component reads.

Training
--------

A training job trains the samples of one `JobData`_ value. Reef writes the parameters of the job separately, such as its
``objective``.

JobData
~~~~~~~

Holds the samples of one job, in training order.
A weight algorithm's `prepare_job <../developer-guide/write-an-algorithm.rst#the-smallest-algorithm>`__ reads it.

.. code-block:: python

   JobData(data_id: str, samples: tuple[Sample, ...] = (), *, request: TrainingRequest | None = None)

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``data_id``
     - ``str``
     - Required
     - The ID of the data. Reef assigns it, and a jobs class keeps the ID that it got.
   * - ``samples``
     - ``tuple[Sample, ...]``
     - ``()``
     - The samples. One job trains trajectories or tasks, not both.
   * - ``request``
     - ``TrainingRequest | None``
     - ``None``
     - The request, when a user asked for the job. Check for ``None`` before you read it.

.. list-table::
   :header-rows: 1

   * - Member
     - Result
   * - ``sample_count``
     - The number of samples
   * - ``sample_kind``
     - ``"trajectory"``, ``"task"``, or ``None`` without samples
   * - ``modalities``
     - A ``frozenset`` with ``"text"``, and with ``"image"`` when a trajectory holds an image
   * - ``to_dict()``, ``JobData.from_dict(value)``
     - The value as a JSON object, and back

For example, a method can ask the model to try a parser task again. This test makes the job data. It does not open
the task directory or submit a job.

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

.. list-table::
   :header-rows: 1

   * - Error
     - Cause
   * - ``ValueError``
     - ``data_id`` is empty; ``sample_kind`` reads data with both kinds; ``from_dict`` reads a malformed object
   * - ``TypeError``
     - ``samples`` is not a tuple of samples, or ``request`` is not a ``TrainingRequest``

TrainingRequest
~~~~~~~~~~~~~~~

Holds a change that a user asked for.

.. code-block:: python

   TrainingRequest(text: str, session: str, artifact_id: str, id: str = "", requires: tuple[Mapping[str, str], ...] = (),
                   *, parameters: Mapping[str, Any] = {}, train_from: str | None = None, isolated: bool = False)

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``text``
     - ``str``
     - Required
     - The behavior that the user wants: not blank, and at most 4,000 characters
   * - ``session``
     - ``str``
     - Required
     - The session of the run that the request is about. It can be empty.
   * - ``artifact_id``
     - ``str``
     - Required
     - The version that served that run. It can be empty.
   * - ``id``
     - ``str``
     - ``""``
     - The ID of the request
   * - ``requires``
     - ``tuple[Mapping[str, str], ...]``
     - ``()``
     - What a person must set up for the change, at most 8 items. Each has a ``name`` and a ``kind``
       (``permission``, ``env``, ``service`` or ``binary``), and can have a ``check`` and a ``prompt``.
   * - ``parameters``
     - ``Mapping[str, Any]``
     - ``{}``
     - Job parameters: a JSON object of at most 16,384 bytes
   * - ``train_from``
     - ``str | None``
     - ``None``
     - The version that the job starts from, when it is not the trainer's own start
   * - ``isolated``
     - ``bool``
     - ``False``
     - Whether the job leaves the trainer's own start as it is. It needs ``train_from``.

A wrong value raises ``MessageError``.

trajectories
~~~~~~~~~~~~

Gives the samples of a job to an algorithm that trains on trajectories.

.. code-block:: python

   trajectories(data: JobData) -> tuple[TrajectorySample, ...]

The result keeps the order of the job. A task in ``data`` raises ``TypeError``: the function drops no sample.

trajectory_groups
~~~~~~~~~~~~~~~~~

Gives the samples of a job by comparison group, for an algorithm that compares runs.

.. code-block:: python

   trajectory_groups(data: JobData) -> tuple[tuple[TrajectorySample, ...], ...]

.. code:: python

   from reef.protocol.samples import TrajectorySample
   from reef.protocol.training import JobData, trajectory_groups


   def run(group: str) -> TrajectorySample:
       step = {"step_id": 1, "source": "user", "message": "Fix the parser"}
       return TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {}, "steps": [step]}, group_id=group)


   data = JobData("coding:data:1", (run("a"), run("a"), run("b")))
   print([len(group) for group in trajectory_groups(data)])

.. code:: text

   [2, 1]

.. list-table::
   :header-rows: 1

   * - Error
     - Cause
   * - ``ValueError``
     - A sample has no ``group_id``, or the samples of one group do not follow each other
   * - ``TypeError``
     - ``data`` holds a task

JobOutcome
~~~~~~~~~~

Says how a training job ended. Reef makes it after the job.

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Meaning
   * - ``job_id``
     - ``str``
     - The job
   * - ``backend``
     - ``str``
     - The name of the training backend, such as ``slime``
   * - ``event``
     - ``str``
     - ``finished`` or ``failed``
   * - ``metrics``
     - ``Mapping[str, Any]``
     - The JSON metrics of the whole job
   * - ``error``
     - ``str | None``
     - Why the job failed. ``None`` for a job that finished.

TrainingSource
~~~~~~~~~~~~~~

Selects stored data for a training call: a trajectory set, or a benchmark.

.. code-block:: python

   TrainingSource(kind: str, name: str, scenario: str | None = None, repeat: int | float = 1)

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``kind``
     - ``str``
     - Required
     - ``"set"`` or ``"benchmark"``
   * - ``name``
     - ``str``
     - Required
     - The name of the set or the benchmark
   * - ``scenario``
     - ``str | None``
     - ``None``
     - A set only: the scenario whose trajectories to take
   * - ``repeat``
     - ``int | float``
     - ``1``
     - A set only: how much of it trains, above 0. ``0.5`` trains half of the set once, and ``2.5`` the set twice and
       half of it a third time. Write a whole number as an ``int``.

``source.selector()`` gives the object for the list ``sets`` of a training call:

.. code:: python

   from reef.protocol.training import TrainingSource

   print(TrainingSource("set", "passed", repeat=2).selector())
   print(TrainingSource("benchmark", "parser-tasks").selector())

.. code:: text

   {'name': 'passed', 'repeat': 2}
   {'benchmark': 'parser-tasks'}

A wrong value raises ``MessageError``.

Evaluation
----------

An evaluation runs a new version on tasks, and gives each run a score. An ``Evaluation`` class reads the scores and
decides whether Reef accepts the version. `When Reef calls the rule
<../user-guide/recipes/recipe-classes.rst#evaluation>`__ explains how a recipe names the class.

Evaluation class
~~~~~~~~~~~~~~~~

The base class of a decision. Implement ``accepts``. Reef builds the class without arguments.

.. code-block:: python

   class Evaluation(ABC):
       sides: ClassVar[tuple[str, ...]] = ("candidate",)

       def accepts(self, scores: VersionScores) -> bool: ...    # abstract

.. list-table::
   :header-rows: 1

   * - Member
     - Meaning
   * - ``sides``
     - The versions whose scores the decision reads. ``()``: none, and no task runs. ``("candidate",)``: the new
       version. ``("candidate", "current")``: also the version that it would replace, for a harness recipe only.
   * - ``accepts(scores)``
     - Return ``True`` to accept the version. Decide from ``scores`` alone.

This rule accepts a mean of at least 0.5:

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

The lexer scored zero, so it counts in the mean. The formatter failed to run, so it has no score. With no scored
run, the mean is ``None``, and this rule declines the version.

Another value of ``sides`` raises ``TypeError`` when Python defines the class.

VersionScores
~~~~~~~~~~~~~

Holds what ``accepts`` decides from:
``VersionScores(candidate: RolloutScores | None = None, current: RolloutScores | None = None)``.

.. list-table::
   :header-rows: 1

   * - Member
     - Type
     - Meaning
   * - ``candidate``
     - ``RolloutScores | None``
     - The scores of the new version, or ``None`` when no task ran with it
   * - ``current``
     - ``RolloutScores | None``
     - The scores of the version that it would replace, or ``None`` when that version did not run
   * - ``mean_score``
     - ``float | None``
     - The mean of the scored runs of ``candidate``, or ``None`` when there is none
   * - ``current_mean_score``
     - ``float | None``
     - The same for ``current``
   * - ``paired_means()``
     - ``PairedMeans | None``
     - The comparison of the two sides, or ``None`` when a side is ``None``

To compare two versions, use ``paired_means()``. ``mean_score`` and ``current_mean_score`` can cover different tasks,
because each leaves out the runs that failed on its own side.

``paired_means()`` raises ``ValueError`` when the two sides do not run the same tasks, in the same order, the same
number of times.

RolloutScore
~~~~~~~~~~~~

Holds the score of one run of a task.

.. list-table::
   :header-rows: 1

   * - Member
     - Meaning
   * - ``RolloutScore.scored(value)``
     - The run has this score, a finite number. Another value raises ``ValueError``.
   * - ``RolloutScore.failed()``
     - The environment could not run the task, so the run has no score
   * - ``value``
     - The score as a ``float``, or ``None`` for a run that failed
   * - ``is_failed``
     - Whether the run failed

RolloutScores
~~~~~~~~~~~~~

Holds the scores of an evaluation by task. Each task has the same number of runs.

.. code-block:: python

   RolloutScores.by_task(tasks: Sequence[str], scores: Sequence[RolloutScore]) -> RolloutScores

``scores`` lists the runs of the first task, then the runs of the second, and so on. With two tasks and four scores,
each task has two runs.

.. list-table::
   :header-rows: 1

   * - Member
     - Result
   * - ``tasks``
     - A tuple of ``(task, scores)`` pairs, in run order
   * - ``count``
     - The number of runs of each task
   * - ``rollouts()``
     - Each score, task by task
   * - ``failed_count()``
     - The number of runs that failed
   * - ``scored_share()``
     - The share of the runs that have a score, from 0 to 1

``by_task`` raises ``ValueError`` when there is no task, or when the scores do not divide evenly among the tasks.

PairedMeans
~~~~~~~~~~~

Compares two versions over the runs that have a score on both sides. ``VersionScores.paired_means()`` gives it.

.. list-table::
   :header-rows: 1

   * - Member
     - Type
     - Meaning
   * - ``candidate_mean``, ``current_mean``
     - ``float | None``
     - The mean of each side over these runs, or ``None`` when there is no such run
   * - ``difference``
     - ``float | None``
     - ``candidate_mean - current_mean``, or ``None``
   * - ``paired``
     - ``int``
     - The number of pairs in which both runs have a score
   * - ``dropped``
     - ``int``
     - The number of the other pairs

.. code:: python

   from reef.protocol.evaluation import RolloutScore, RolloutScores, VersionScores

   tasks = ["parser", "lexer"]
   new = RolloutScores.by_task(tasks, [RolloutScore.scored(1), RolloutScore.scored(1)])
   old = RolloutScores.by_task(tasks, [RolloutScore.scored(0), RolloutScore.failed()])
   means = VersionScores(candidate=new, current=old).paired_means()
   print(means.difference, means.paired, means.dropped)

.. code:: text

   1.0 1 1

Which interface do I need?
--------------------------

- To write the script of a recipe directory, use the `Round script API <recipe-script-api.rst>`__.
- To connect an agent and submit feedback, use `reef-client <../user-guide/connect-an-agent.rst>`__
  or the `HTTP API <http-api.rst>`__.
- To select a recipe, edit `the recipe file <../user-guide/recipes/recipe-file.rst>`__.
- To replace a serving runtime, training backend or storage provider, see
  `Production interfaces <../developer-guide/production-interfaces.rst>`__.
