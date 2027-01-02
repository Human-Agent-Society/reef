Python protocols
================

``reef.protocol`` defines the Python values of one training job. The author of a `built-in algorithm
<../developer-guide/write-an-algorithm.rst>`__ reads them: ``prepare_job`` gets a `JobData`_ and turns its samples into
what the loss needs.

.. list-table::
   :header-rows: 1

   * - Module
     - What you do with it
     - Classes and functions
   * - ``reef.protocol.training``
     - `Read the inputs of a job <#training>`__
     - `JobData`_, `TrainingRequest`_, `trajectories`_, `trajectory_groups`_
   * - ``reef.protocol.samples``
     - `Read one sample <#samples>`__
     - `TrajectorySample`_, `TaskSample`_

The script of a recipe does not import this package. It uses ``reef_client.recipe`` (`Recipe script API
<recipe-script-api.rst>`__). `What a script sets, and where the algorithm finds it`_ connects the two.

The modules use only the Python standard library, so you can test an algorithm's decisions without a server, a model or
a GPU. Use Python 3.12 or newer in a `Reef checkout <../contributing/development.rst#setup>`__. Run each example on its
own from the repository root.

Each class here is a frozen dataclass: a constructor checks its arguments, and code cannot assign a field afterwards.
``MessageError`` of ``reef.protocol.base`` is a ``ValueError``.

Training
--------

A training job trains the samples of one `JobData`_ value. The training service reads the parameters of the job
separately, such as its ``objective``.

JobData
~~~~~~~

Holds the samples of one job, in training order. An algorithm's `prepare_job
<../developer-guide/write-an-algorithm.rst#the-smallest-algorithm>`__ reads it.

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
     - The ID of the data. Reef assigns it.
   * - ``samples``
     - ``tuple[Sample, ...]``
     - ``()``
     - The samples. ``Sample`` is ``TrajectorySample | TaskSample``. One job trains trajectories or tasks, not both.
   * - ``request``
     - ``TrainingRequest | None``
     - ``None``
     - The request that asked for the job. Check for ``None`` before you read it.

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

A long run can train as several segments. Each segment is then a sample of its own, after the one before it, and
``training["segment"]`` has its ``index`` and the ``count`` of the run's segments.

For example, this code makes the data of a job of two runs, and computes how much better each run was than their mean:

.. code:: python

   from reef.protocol.samples import TrajectorySample
   from reef.protocol.training import JobData, trajectories


   def run(reward: float) -> TrajectorySample:
       step = {"step_id": 1, "source": "user", "message": "Fix the parser"}
       extra = {"reef": {"reward": reward}}
       return TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {}, "steps": [step], "extra": extra})


   data = JobData("coding:data:1", (run(0.0), run(1.0)))
   rewards = [sample.metadata["reward"] for sample in trajectories(data)]
   mean = sum(rewards) / data.sample_count
   print(data.sample_kind, [reward - mean for reward in rewards])

.. code:: text

   trajectory [-0.5, 0.5]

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

Holds the request that asked for a job: a ``reef.train`` of a script, or a `training request
<http-api-training.rst#post-reef-train>`__ of a client.

.. code-block:: python

   TrainingRequest(text: str, session: str, artifact_id: str, id: str = "",
                   requires: tuple[Mapping[str, str], ...] = (), *, parameters: Mapping[str, Any] = {},
                   train_from: str | None = None, isolated: bool = False)

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``text``
     - ``str``
     - Required
     - What the training is for: not blank, and at most 4,000 characters
   * - ``session``
     - ``str``
     - Required
     - The session of the run that the request is about. It is empty for a request of a script.
   * - ``artifact_id``
     - ``str``
     - Required
     - The version that served that run. It is empty for a request of a script.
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
     - The version that the job starts from, when it is not the training start
   * - ``isolated``
     - ``bool``
     - ``False``
     - Whether the job leaves the training start as it is. It needs ``train_from``.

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

Samples
-------

A sample is one example that a job trains:

- `TrajectorySample`_: the algorithm learns from a run that exists.
- `TaskSample`_: the training backend runs a task, and the algorithm learns from the new runs.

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
     - The IDs of the records that the run came from, when Reef knows them

.. list-table::
   :header-rows: 1

   * - Member
     - Result
   * - ``metadata``
     - The object ``extra.reef``, such as its ``reward``; empty when the document has none
   * - ``training``
     - The object ``extra.reef.training``: the training fields, such as ``tokens`` and ``loss_mask``
   * - ``artifact_id``
     - The version that produced the run, or ``None`` when the document names none
   * - ``policy_sampled``
     - ``False`` when a model did not sample the turns that train, as in a demonstration or a corrected reply; else
       ``True``. When it is ``False``, training renders the text and ignores recorded token IDs.
       Training also ignores the recorded IDs of each call whose conversation was edited in the document.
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

Holds one Harbor task: a directory with an instruction, an environment and a verifier. The training backend reads it
and runs the task. On Tinker and Spindle, ``prepare_job`` then gets the scored runs of the job as trajectories, with one
group for each task. On Slime, Slime's own loop runs and trains the tasks, and ``prepare_job`` is not called.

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
     - The IDs of the records that the task came from, when Reef knows them
   * - ``metadata``
     - ``Mapping[str, Any]``
     - ``{}``
     - JSON values that describe the task
   * - ``files``
     - ``TaskFiles | None``
     - ``None``
     - The name of the directory in the task file store: its ``partition`` and its ``digest``. Reef sets it.

A wrong type raises ``TypeError``. The constructor reads no file and starts no run.

What a script sets, and where the algorithm finds it
----------------------------------------------------

A round's script chooses the data with `register_set <recipe-script-api.rst#register-set>`__ and starts the job with
`train <recipe-script-api.rst#train>`__. ``prepare_job`` finds each value here, where ``sample`` is a
`TrajectorySample`_ and ``data`` the `JobData`_:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - The script sets
     - The algorithm reads
   * - The score of a report, or ``reward`` of a record
     - ``sample.metadata["reward"]``
   * - ``group`` of a record
     - ``sample.group_id``, or all groups with `trajectory_groups`_
   * - ``teacher`` of a record
     - ``sample.metadata["teacher"]``
   * - ``teachers`` of a record
     - ``sample.metadata["teacher_candidates"]``
   * - ``weight`` of a record
     - ``sample.training["distill_sample_weight"]``
   * - ``text``, ``parameters`` and ``train_from`` of ``reef.train``
     - The fields of ``data.request`` with these names. ``parameters`` also holds the ``objective``. On Tinker and
       Spindle, ``data.request`` is ``None`` in a job on tasks.

Next
----

- `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__ shows ``prepare_job`` and the loss in a whole
  class.
- `Production interfaces <../developer-guide/production-interfaces.rst>`__ connects another serving runtime, training
  backend or store.
