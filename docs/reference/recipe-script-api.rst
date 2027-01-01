Recipe script API
=================

``reef_client.recipe`` is the Python API of the scripts of a `recipe directory
<../user-guide/recipes/recipe-directory.rst>`__. A script uses it to read records, train, evaluate and propose the
version that serves. This page defines each method.

`How a recipe talks to Reef <../user-guide/recipes/recipe-protocol.rst>`__ shows the whole protocol on one page. A
script in another language calls the `round routes <http-api-recipe-runs.rst#the-round-routes>`__ instead: each
method below calls one of them.

.. code:: python

   from reef_client.recipe import Reef

   reef = Reef.from_env()
   number = reef.round.round
   chosen = reef.state.get(f"runs-{number}")
   if chosen is None:
       reports = reef.records(request_type="report")
       chosen = [row["agent_record_id"] for row in reports if row["score"] == 1.0][-1000:]
       reef.state.set(f"runs-{number}", chosen or None)
   if not chosen:
       reef.resume_when(new_records=1, request_type="report")
   else:
       runs = reef.register_set(chosen, key=f"runs-{number}")
       reef.train(key=f"job-{number}", sets=[runs], objective="sft")
       training = reef.wait(f"job-{number}")
       if training.state == "finished" and training.artifact_id:
           reef.propose(training.artifact_id)

These lines are a whole round: pick the newest runs that passed, train on them, and propose the result. Without such a
run, the next round opens after a new report. The state keeps the chosen runs, so an attempt that runs again sends the
same ones. The number of the round is in each key, so the next round trains again. The `script of the minimal recipe
<../../recipes/minimal/recipe/src/run.py>`__ also waits for runs, and trains on each run once.

Install the package in the recipe's image with ``pip install "reef-client>=0.19"``. It has no dependencies.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - To
     - Use
   * - Read the round
     - `round`_, `config`_, `round_record`_
   * - Read what clients sent
     - `records`_, `record`_
   * - Make training data
     - `register_set`_, `registered_set`_, `register_tasks`_, `tasks`_, `download_task`_
   * - Train
     - `train`_, `training`_, `wait`_
   * - Evaluate
     - `evaluate`_, `evaluation`_, `wait_evaluation`_, `evaluation_rollout`_
   * - Edit a harness
     - `artifact_tree`_, `import_artifact`_
   * - End the round
     - `propose`_, `decide`_, `resume_when`_, `finish`_
   * - Keep data between rounds
     - `state`_, `tests_state`_
   * - Call the served model
     - `model_url`_, `model_token`_
   * - Call a model outside Reef
     - `REEF_MODELS_URL`_

Rules for every method
----------------------

Keys
~~~~

Each method that starts or writes something takes a ``key``: 1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting
with a letter or a digit. The key names the action for the whole run. The same key with the same arguments returns the
first result and does nothing twice, so an attempt that runs again is safe. The same key with other arguments raises
``ReefClientError`` 409 ``action_conflict``. Put the round's number in the key to act again in the next round.

An attempt that runs again must send the same arguments. New records can arrive between two attempts, so keep the chosen
records in `state`_ before you use them.

Errors
~~~~~~

When Reef refuses a request, a method raises ``reef_client.ReefClientError``. A refused action writes nothing. The error
has the values of the `JSON error body <http-api.rst#errors>`__:

.. container:: config

   ``status`` : ``int``
       The HTTP status.

   ``code`` : ``str | None``
       The name of the failure, such as ``model_not_ready``. Act on ``status`` and ``code``. None when the answer names
       no code.

   ``message`` : ``str``
       What is wrong, for a person. The text can change. It is the whole body when the answer has no message of its own.

   ``retryable`` : ``bool | None``
       Whether the same request can pass later without a change. None when the answer does not say, as for a
       model route and an older Reef.

   ``request_id`` : ``str | None``
       The ID of the failure in Reef's log. None in the same cases as ``retryable``.

   ``body`` : ``str``
       The whole answer as text.

   ``content_type`` : ``str | None``
       The media type of the answer, or None when it names none.

.. code:: python

   import time

   from reef_client import ReefClientError

   try:
       evaluation = reef.evaluate(key="eval-3", model="active", benchmark="demo-tasks-3")
   except ReefClientError as exc:
       if exc.code != "model_not_ready":
           raise
       print(f"the next round tries again: {exc.message}")
       reef.resume_when(at=time.time() + 300)

These errors are common to the methods; each entry lists its own.

.. list-table::
   :header-rows: 1
   :widths: 26 46 28

   * - Status
     - Meaning
     - What to do
   * - 400
     - An argument has a wrong value; ``message`` names it
     - Fix the script
   * - 403 ``round_forbidden``
     - This script may not do it, or ``permissions`` of ``recipe.yml`` does not list it
     - Add the permission, or use the other script
   * - 403 ``round_closed``
     - The round moved on, or the run stopped
     - End the script
   * - 404
     - The scenario has no such record, artifact, task or set, or the script may not reach it
     - Check the ID
   * - 409 ``action_conflict``
     - The key was used with other arguments
     - Use another key

Start
-----

from_env
~~~~~~~~

Build the ``Reef`` object of the running script from the variables that Reef sets.

.. code:: python

   Reef.from_env(*, timeout_s: float = 60.0) -> Reef

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``timeout_s`` : ``float`` : ``60.0``
       The seconds that one HTTP call may take.

**Returns:** a ``Reef``.

.. code:: python

   from reef_client.recipe import Reef

   reef = Reef.from_env()

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``RuntimeError``
     - ``REEF_RECIPE_API_URL``, ``REEF_RECIPE_TOKEN`` or ``REEF_ROUND_FILE`` is not set: the script does not run in a
       round

The examples below use this ``reef``.

Read the round
--------------

round
~~~~~

The context of the round, from ``round.json``. A property.

**Scripts:** src and tests.

**Returns:** a `RoundContext`_.

.. code:: python

   print(reef.round.round, reef.round.attempt, reef.round.serving_artifact)

.. code:: text

   3 1 artifact:base

config
~~~~~~

The recipe's ``config`` with the changes of ``reef recipe run --config``. A property; the same as
``reef.round.config``.

**Scripts:** src and tests.

**Returns:** a ``dict``.

.. code:: python

   print(reef.config["min_score"])

.. code:: text

   1.0

round_record
~~~~~~~~~~~~

Read the round as Reef holds it now. The tests read the candidates of ``src`` here.

.. code:: python

   reef.round_record() -> dict[str, Any]

**Scripts:** src and tests.

**Returns:** a ``dict`` with ``round``, ``attempt``, ``stage`` (``src``, ``tests`` or ``decided``),
``start_artifact`` and ``serving_artifact`` (as in `RoundContext`_), ``candidates`` (artifact IDs, in the order
proposed), ``resume`` (the condition of the next round, None until a script calls `resume_when`_) and ``finish_reason``
(None until a script calls `finish`_).

.. code:: python

   print(reef.round_record()["candidates"])

.. code:: text

   ['artifact:new']

Records
-------

records
~~~~~~~

Go through the scenario's records, oldest first. It reads page by page, so a loop can stop early.

.. code:: python

   reef.records(
       *,
       after_sequence: int = 0,
       request_type: str | None = None,
   ) -> Iterator[dict[str, Any]]

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``after_sequence`` : ``int`` : ``0``
       Only records after this ``sequence``. Keep the last one that you used in the state.

   ``request_type`` : ``str | None`` : ``None``
       ``inference`` for model calls, ``report`` for clients' reports, or None for all.

**Returns:** an iterator of ``dict``, each with ``sequence``, ``agent_record_id``, ``request_type``, ``created_at``,
``references`` (for a report, the IDs of its calls), ``artifact_id`` (the version that answered), ``tags`` and
``parent``, and for a report ``score``.

.. code:: python

   for row in reef.records(after_sequence=40, request_type="report"):
       print(row["sequence"], row["agent_record_id"], row["score"])

.. code:: text

   41 rec-41 1.0
   44 rec-44 0.0

A row has no messages: `record`_ reads them.

record
~~~~~~

Read one record with its content.

.. code:: python

   reef.record(record_id: str) -> dict[str, Any]

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``record_id`` : ``str`` : required
       The ``agent_record_id`` of a record.

**Returns:** a ``dict``: the fields of `records`_, with ``payload``, the stored request and response, or the report. A
model call also has ``call`` (``messages``, ``tools``, ``reply`` and ``reply_message``, or None when the response is
no reply) and ``trajectory``, the calls of the conversation that it ends, oldest first. Each of them has ``record`` (its
ID), ``artifact_id`` and ``kept``. For a call that the scenario no longer keeps, ``kept`` is False and ``artifact_id``
None.

.. code:: python

   report = reef.record("rec-41")
   call = reef.record(report["references"][0])
   print(call["call"]["messages"][-1]["content"], "->", call["call"]["reply"])

.. code:: text

   What is 6 x 7? -> 42

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 404
     - The scenario no longer keeps the record

Trajectory sets
---------------

register_set
~~~~~~~~~~~~

Make a trajectory set, the data of a training job, from records.

.. code:: python

   reef.register_set(
       records: Sequence[str | Mapping[str, Any]],
       *,
       key: str,
       title: str | None = None,
   ) -> TrajectorySet

**Scripts:** src. Permission: ``register_set``.

**Parameters:**

.. container:: config

   ``records`` : ``Sequence[str | Mapping[str, Any]]`` : required
       1 to 1000 distinct records: IDs, or rows of `records`_, each with the optional keys below.

   ``key`` : ``str`` : required
       The name of this action in the run (`Keys`_).

   ``title`` : ``str | None`` : the key
       A title that people see.

**Returns:** a `TrajectorySet`_. A record is in ``skipped`` when Reef no longer keeps it or one of its calls. So check
``trajectory_count`` before you train.

.. code:: python

   rows = list(reef.records(request_type="report"))
   runs = reef.register_set(rows, key="runs-3")
   print(runs.name, runs.trajectory_count, runs.skipped)

.. code:: text

   demo-runs-3 2 ()

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``ValueError``
     - A record that the script wrote itself has an unknown key
   * - 400
     - Two records are the same, ``calls`` are not calls of the scenario with the same tools, or another value below is
       not valid

A model call gives the conversation that it ends. A report gives the conversation of each call that it names, with its
score as the reward. To set more, add keys to a row, such as ``{**row, "weight": 0.5}``:

.. list-table::
   :header-rows: 1
   :widths: 20 26 54

   * - Key of a record
     - Type
     - Meaning
   * - ``reward``
     - ``float``
     - The reward, in place of the report's score
   * - ``weight``
     - ``float``, from 0
     - The weight of the sample in a distillation loss
   * - ``group``
     - ``str``, 1 to 200 characters
     - The group whose rewards a grouped algorithm, such as ``tttd``, compares
   * - ``calls``
     - ``list[str]``
     - For a report: exactly these model calls, in this order, as one trajectory. They must have the same tools. All
       records together name at most 10,000 calls
   * - ``teacher``
     - ``dict``
     - What a distillation teacher reads before the reply: ``messages`` (None for the student's own), and optional
       ``tools``, ``max_prompt_tokens`` and ``max_tokens``
   * - ``teachers``
     - ``list[dict]``, 1 to 16
     - Several ``teacher`` values, each with a ``hint``, the text that it adds. Not together with ``teacher``

A teacher reads one reply. So with ``teacher`` or ``teachers``, a trajectory holds one call: the model call itself, or
each call that the report names, without the calls before it. ``calls`` then names one call.

registered_set
~~~~~~~~~~~~~~

Find the set that this run registered with a key. Use it when an attempt runs again and the records may be gone.

.. code:: python

   reef.registered_set(key: str) -> TrajectorySet | None

**Scripts:** src.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `register_set`_.

**Returns:** a `TrajectorySet`_, or None when the run registered no set with this key.

.. code:: python

   print(reef.registered_set("runs-9"))

.. code:: text

   None

Task sets
---------

register_tasks
~~~~~~~~~~~~~~

Add Harbor tasks to the scenario as a new benchmark.

.. code:: python

   reef.register_tasks(
       *,
       key: str,
       directories: Sequence[str | Path] | None = None,
       tasks: Sequence[str] | None = None,
       split: str | None = None,
       title: str | None = None,
   ) -> TaskSet

**Scripts:** src. Permission: ``register_tasks``.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The name of this action in the run (`Keys`_).

   ``directories`` : ``Sequence[str | Path] | None`` : ``None``
       Harbor task directories. Each becomes a new task with the directory's name.

   ``tasks`` : ``Sequence[str] | None`` : ``None``
       IDs of tasks that exist and that ``src`` may read (`download_task`_). They stay in their other benchmarks. Give
       this or ``directories``, not both.

   ``split`` : ``str | None`` : ``None``
       ``train`` to train on them, ``eval`` to evaluate with them. None only stores them.

   ``title`` : ``str | None`` : the key
       A title that people see.

**Returns:** a `TaskSet`_.

.. code:: python

   made = reef.register_tasks(key="tasks-3", directories=["work/add-numbers"], split="train")
   print(made.name, made.tasks)

.. code:: text

   demo-tasks-3 {'add-numbers': 'task-1'}

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``ValueError``
     - Both or neither of ``directories`` and ``tasks``, two directories of one name, or a link in a directory
   * - 400
     - Harbor cannot load a task, or the scenario uses a task in the other split
   * - 404
     - ``src`` may not read a task of ``tasks``
   * - 413
     - The packed directories are larger than 32 MiB

One call takes at most 1000 tasks. To test new tasks before they train, register them without ``split``. Then register
the good ones by ID with a split, under another key.

tasks
~~~~~

Go through the tasks of a benchmark.

.. code:: python

   reef.tasks(benchmark: str) -> Iterator[dict[str, Any]]

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``benchmark`` : ``str`` : required
       A benchmark that the scenario uses or that this run registered. ``src`` can list a held-out one too, but not
       download its tasks.

**Returns:** an iterator of ``dict``, each with ``id``, ``name`` and ``splits``.

.. code:: python

   for task in reef.tasks("demo-tasks-3"):
       print(task["id"], task["name"], task["splits"])

.. code:: text

   task-1 add-numbers ['train']

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 404
     - Neither the scenario nor the run has this benchmark

download_task
~~~~~~~~~~~~~

Write the files of a task to disk.

.. code:: python

   reef.download_task(item_id: str, target: str | Path) -> Path

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``item_id`` : ``str`` : required
       The ID of the task.

   ``target`` : ``str | Path`` : required
       The directory to write into. It is made when it does not exist.

**Returns:** the ``Path`` of the new directory, ``target/<name of the task>``.

.. code:: python

   path = reef.download_task("task-1", "seeds")
   print(path)

.. code:: text

   seeds/add-numbers

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``FileExistsError``
     - ``target`` holds the task already
   * - 404
     - The script may not read the task. ``src`` reads the tasks of the run and those that the scenario only trains on.
       The tests also read every other task that the scenario uses

Train
-----

train
~~~~~

Start a training job. It returns at once, and the job goes on when the round ends.

.. code:: python

   reef.train(
       *,
       key: str,
       sets: Sequence[str | TrajectorySet | TaskSet | Mapping[str, Any]],
       objective: str | None = None,
       parameters: Mapping[str, Any] | None = None,
       train_from: str | None = None,
       text: str | None = None,
   ) -> Training

**Scripts:** src. Permission: ``train``.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The name of this action in the run (`Keys`_).

   ``sets`` : ``Sequence[str | TrajectorySet | TaskSet | Mapping[str, Any]]`` : required
       What to train on: `TrajectorySet`_ values or their names, or `TaskSet`_ values of the ``train`` split. A
       ``dict`` selects one by its name: ``{"benchmark": name}`` for the scenario's train tasks of a benchmark, or
       ``{"name": name, "repeat": 2}`` to train a trajectory set twice. ``repeat`` is a number above 0: ``0.5`` trains
       half of the set.

   ``objective`` : ``str | None`` : ``None``
       The built-in `algorithm <../user-guide/recipes.rst#algorithms>`__, such as ``sft``. ``permissions.objectives``
       must list it. Give it here or in ``parameters["objective"]``: Reef refuses a job without one.

   ``parameters`` : ``Mapping[str, Any] | None`` : ``None``
       `Job parameters <configuration-training.rst>`__ of the training backend.

   ``train_from`` : ``str | None`` : the training start
       The artifact to start from. The training start is the newest trained artifact, also when it does not serve, until
       a person sets another one with `train-from
       <http-api-training.rst#post-reef-scenarios-scenario-train-from>`__.

   ``text`` : ``str | None`` : the run and the key
       A note on the training request that people see.

**Returns:** a `Training`_, most often ``queued``.

.. code:: python

   training = reef.train(key="job-3", sets=["demo-runs-3"], objective="sft")
   print(training.state)

.. code:: text

   queued

A job whose text is its input, such as one of the harness method ``reefine``, needs no sets. File it with
``reef.request("POST", "/train", body)``, which calls a round route by its path, and leave ``sets`` out of the body
(`Train <http-api-recipe-runs.rst#train>`__). `training`_ then reads the job by its key.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 400
     - The deployment refuses the job, such as for a set with no trajectory
   * - 403 ``round_forbidden``
     - ``permissions`` does not list ``train`` or the objective

training
~~~~~~~~

Read where a training job stands. A later round can read a job of an earlier one.

.. code:: python

   reef.training(key: str) -> Training

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `train`_.

**Returns:** a `Training`_.

.. code:: python

   training = reef.training("job-3")
   print(training.state, training.artifact_id)

.. code:: text

   finished artifact:new

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 404
     - The run started no training with this key

wait
~~~~

Wait until a training job ended.

.. code:: python

   reef.wait(
       key: str,
       *,
       timeout_s: float | None = None,
       poll_s: float = 5.0,
       outage_s: float = 600.0,
   ) -> Training

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `train`_.

   ``timeout_s`` : ``float | None`` : ``None``
       Stop waiting after this many seconds. None waits without limit.

   ``poll_s`` : ``float`` : ``5.0``
       The seconds between two reads.

   ``outage_s`` : ``float`` : ``600.0``
       The seconds for which the wait reads on while no read is answered. Once one read was answered, the wait sits
       out a connection that fails and an answer of 408, 429, 500, 502, 503 or 504, as while Reef restarts. A refusal
       that names ``retryable`` goes by it and not by its status: the wait sits out one that is ``true`` and raises
       one that is ``false``. ``0`` raises the first such failure. reef-client 0.20.0 and later have this parameter;
       an earlier client raises the first read that fails.

**Returns:** a `Training`_ that is ``finished`` or ``failed``. A failed job raises nothing, so check ``state``
first: a failed job can have the ``artifact_id`` of an earlier checkpoint. A finished job without a checkpoint has None.

.. code:: python

   training = reef.wait("job-3", timeout_s=3000)
   if training.state == "failed":
       raise SystemExit(training.error)

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``TimeoutError``
     - The job did not end within ``timeout_s``
   * - ``ReefClientError``, ``OSError``, ``http.client.HTTPException``
     - No read was answered for ``outage_s`` seconds, the first read failed, or Reef refused a read, as with 404.
       ``OSError`` is a connection that failed, and ``http.client.HTTPException`` an answer that was cut short

``src.timeout_sec`` also ends the wait. For a long job, end the round with ``reef.resume_when(done=key)`` and read the
job in the next round.

Evaluate
--------

evaluate
~~~~~~~~

Run an artifact on tasks. It returns at once, and never changes what serves.

.. code:: python

   reef.evaluate(
       *,
       key: str,
       artifact_id: str | None = None,
       component: str | None = None,
       harness: str | None = None,
       harness_kwargs: Mapping[str, Any] | None = None,
       model: str | None = None,
       benchmark: str | TaskSet | None = None,
       collection: str | None = None,
       task_names: Sequence[str] | None = None,
       rollouts_per_task: int = 1,
       max_concurrent_rollouts: int | None = None,
       max_failed_fraction: float | None = None,
   ) -> Evaluation

**Scripts:** src and tests. Permission: ``evaluate``.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The name of this action in the run (`Keys`_).

   ``artifact_id`` : ``str | None`` : ``None``
       The artifact to evaluate. None evaluates the model that serves.

   ``component`` : ``str | None`` : ``None``
       The component of the artifact, such as ``weights``, when the scenario has several.

   ``harness`` : ``str | None`` : ``None``
       The agent that runs the tasks: ``terminus-2``, or ``oracle`` or ``nop`` to check the tasks. Leave it out for a
       harness artifact.

   ``harness_kwargs`` : ``Mapping[str, Any] | None`` : ``None``
       `Options of terminus-2 <http-api-evaluation.rst#options-of-terminus-2>`__, such as ``max_turns``.

   ``model`` : ``str | None`` : ``None``
       ``active`` for the model that serves: with a harness artifact, or with ``terminus-2`` and no artifact.

   ``benchmark`` : ``str | TaskSet | None`` : ``None``
       The tasks, at most 1000. ``src`` must give a benchmark, and must be able to read each of its tasks
       (`download_task`_). The tests use the scenario's ``eval`` split without it.

   ``collection`` : ``str | None`` : ``None``
       Tests only: a named list of benchmarks.

   ``task_names`` : ``Sequence[str] | None`` : ``None``
       Only these task IDs.

   ``rollouts_per_task`` : ``int`` : ``1``
       How often each task runs, 1 to 64.

   ``max_concurrent_rollouts`` : ``int | None`` : ``None``
       The rollouts that run at the same time. None sets no limit beside the deployment's.

   ``max_failed_fraction`` : ``float | None`` : ``None``
       Stop the evaluation when more than this share of its rollouts failed, from 0 to 1. With None, failed rollouts
       do not stop it.

**Returns:** an `Evaluation`_.

Here ``arithmetic`` is a benchmark whose tasks the scenario trains on:

.. code:: python

   evaluation = reef.evaluate(
       key="eval-3", artifact_id="artifact:new", harness="terminus-2", benchmark="arithmetic"
   )
   print(evaluation.state)

.. code:: text

   running

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``ValueError``
     - ``harness_kwargs`` without ``harness``
   * - 400
     - ``src`` gave no ``benchmark``, or gave a ``collection``; or the benchmark does not hold a task of ``task_names``
   * - 404
     - The script may not read a task of the benchmark
   * - 409 ``model_not_ready``
     - The served model still loads. End the round with ``reef.resume_when(at=...)`` and try again in the next one

evaluation
~~~~~~~~~~

Read where an evaluation stands.

.. code:: python

   reef.evaluation(key: str, *, script: str | None = None) -> Evaluation

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `evaluate`_.

   ``script`` : ``str | None`` : the script that asks
       The script that started it, ``src`` or ``tests``. Only the tests read those of the other script.

**Returns:** an `Evaluation`_.

.. code:: python

   evaluation = reef.evaluation("eval-3")
   print(evaluation.state, evaluation.mean_score)
   for task in evaluation.tasks:
       print(task["task"], [rollout["score"] for rollout in task["rollouts"]])

.. code:: text

   finished 0.5
   task-7 [1.0]
   task-8 [0.0]

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 403 ``round_forbidden``
     - ``src`` asks for an evaluation of the tests
   * - 404
     - The script started no evaluation with this key

wait_evaluation
~~~~~~~~~~~~~~~

Wait until an evaluation ended.

.. code:: python

   reef.wait_evaluation(
       key: str,
       *,
       script: str | None = None,
       timeout_s: float | None = None,
       poll_s: float = 5.0,
       outage_s: float = 600.0,
   ) -> Evaluation

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `evaluate`_.

   ``script`` : ``str | None`` : the script that asks
       As for `evaluation`_.

   ``timeout_s`` : ``float | None`` : ``None``
       Stop waiting after this many seconds.

   ``poll_s`` : ``float`` : ``5.0``
       The seconds between two reads.

   ``outage_s`` : ``float`` : ``600.0``
       As for `wait`_.

**Returns:** an `Evaluation`_ that is ``finished`` or ``failed``.

.. code:: python

   print(reef.wait_evaluation("eval-3").mean_score)

.. code:: text

   0.5

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``TimeoutError``
     - The evaluation did not end within ``timeout_s``
   * - ``ReefClientError``, ``OSError``, ``http.client.HTTPException``
     - As for `wait`_

evaluation_rollout
~~~~~~~~~~~~~~~~~~

Read what the agent and the verifier wrote in one rollout, for example to write feedback from it.

.. code:: python

   reef.evaluation_rollout(
       key: str,
       task_index: int,
       repeat: int,
       *,
       script: str | None = None,
       messages: bool = False,
   ) -> dict[str, Any]

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``key`` : ``str`` : required
       The key of `evaluate`_.

   ``task_index`` : ``int`` : required
       The ``task_index`` of the task in ``Evaluation.tasks``.

   ``repeat`` : ``int`` : required
       The number of the rollout of the task, from 0.

   ``script`` : ``str | None`` : the script that asks
       As for `evaluation`_.

   ``messages`` : ``bool`` : ``False``
       True also gives the conversation of the agent.

**Returns:** a ``dict`` with ``task``, ``task_index``, ``repeat``, ``state``, ``score``, ``rewards``, ``error``,
``reply`` (the agent's last reply with text, or None) and ``verifier_calls``. These are the first 16 `model calls that
the task's verifier wrote <http-api-evaluation.rst#calls-that-a-verifier-writes>`__, each with ``label`` and ``reply``,
where either can be None. The texts can come some seconds after the rollout ended.

With ``messages=True``, it also has ``messages`` and ``messages_left_out``. ``messages`` is the conversation of the
agent's last answered call, oldest message first and its reply last, or None without such a call.
``messages_left_out`` is the number of the oldest messages that Reef left out of a long conversation.

.. code:: python

   rollout = reef.evaluation_rollout("eval-3", task_index=1, repeat=0)
   print(rollout["score"], rollout["reply"])

.. code:: text

   0.0 The answer is 41.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 403 ``round_forbidden``
     - ``src`` asks for an evaluation of the tests
   * - 404
     - The script started no evaluation with this key, or the evaluation has no such rollout

Reef shortens long texts and replaces what looks like a credential (`limits
<http-api-recipe-runs.rst#read-a-rollout-of-an-evaluation>`__).

Harness artifacts
-----------------

artifact_tree
~~~~~~~~~~~~~

Read the files of a harness artifact.

.. code:: python

   reef.artifact_tree(artifact_id: str) -> ArtifactTree

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``artifact_id`` : ``str`` : required
       A harness artifact, such as ``reef.round.serving_artifact``.

**Returns:** an `ArtifactTree`_.

.. code:: python

   tree = reef.artifact_tree(reef.round.serving_artifact)
   print(tree.adapter, sorted(tree.files))

.. code:: text

   pi ['rules.md']

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 404
     - The scenario has no such artifact, or no harness

import_artifact
~~~~~~~~~~~~~~~

Store edited harness files as a new artifact. It serves only after `propose`_ and the round's decision.

.. code:: python

   reef.import_artifact(
       files: Mapping[str, str],
       *,
       key: str,
       parent_artifact_id: str,
   ) -> str

**Scripts:** src, in a recipe with ``target: harness``. Permission: ``import_artifact``.

**Parameters:**

.. container:: config

   ``files`` : ``Mapping[str, str]`` : required
       The text of every file by its path. A file that you leave out is not in the new artifact. At most 16 MiB in all.

   ``key`` : ``str`` : required
       The name of this action in the run (`Keys`_).

   ``parent_artifact_id`` : ``str`` : required
       The artifact that you edited.

**Returns:** the ID of the new artifact.

.. code:: python

   files = {**tree.files, "rules.md": "Run the tests before you answer.\n"}
   artifact_id = reef.import_artifact(files, key="rules-3", parent_artifact_id=tree.artifact_id)
   print(artifact_id)

.. code:: text

   artifact:rules

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 400
     - The harness adapter refuses the files, and ``message`` names each problem; or the recipe's ``target`` is not
       ``harness``
   * - 404
     - The scenario has no such parent artifact
   * - 409, without ``action_conflict``
     - A training result waits for its commit: call again later
   * - 413
     - The files are larger than 16 MiB

When a model writes the files, a second attempt writes other files. Put ``reef.round.attempt`` in the key then.

End the round
-------------

propose
~~~~~~~

Make an artifact a candidate of the round. Without tests, the last candidate serves.

.. code:: python

   reef.propose(artifact_id: str) -> dict[str, Any]

**Scripts:** src.

**Parameters:**

.. container:: config

   ``artifact_id`` : ``str`` : required
       The artifact that `wait`_ or `import_artifact`_ gave.

**Returns:** the round, as `round_record`_ gives it.

.. code:: python

   print(reef.propose("artifact:new")["candidates"])

.. code:: text

   ['artifact:new']

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - 400
     - The artifact is of another component than the recipe's ``target``, or the round has 64 candidates
   * - 404
     - The scenario has no such artifact

decide
~~~~~~

End the tests with their decision. It writes ``reward.json`` and ``decision.json``.

.. code:: python

   reef.decide(
       *,
       activate: str | None,
       reason: str,
       reward: float = 0.0,
       metrics: Mapping[str, float] | None = None,
       feedback: Mapping[str, Any] | None = None,
       logs_dir: str | Path = PosixPath(/logs/verifier),
   ) -> None

**Scripts:** tests.

**Parameters:**

.. container:: config

   ``activate`` : ``str | None`` : required
       The candidate that serves, or None to keep the current version.

   ``reason`` : ``str`` : required
       Why. People and later tests read it.

   ``reward`` : ``float`` : ``0.0``
       The score of the round.

   ``metrics`` : ``Mapping[str, float] | None`` : ``None``
       More numbers. Later tests read them.

   ``feedback`` : ``Mapping[str, Any] | None`` : ``None``
       The only part that ``src`` of later rounds reads.

   ``logs_dir`` : ``str | Path`` : ``/logs/verifier``
       Where Harbor reads the files. Change it only in a test.

**Returns:** None.

.. code:: python

   reef.decide(activate="artifact:new", reason="scored 0.5, the best before is 0.4", reward=0.5)

Tests that end without a decision keep the current version.

resume_when
~~~~~~~~~~~

Set when the next round opens. Without it, the next round opens at once. Give exactly one of ``new_records``, ``at``
and ``done``.

.. code:: python

   reef.resume_when(
       *,
       new_records: int | None = None,
       at: float | None = None,
       done: str | None = None,
       after_sequence: int | None = None,
       request_type: str | None = None,
   ) -> None

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``new_records`` : ``int | None`` : ``None``
       Open after this many new records.

   ``at`` : ``float | None`` : ``None``
       Open at this Unix time, in seconds.

   ``done`` : ``str | None`` : ``None``
       Open when the training, or the evaluation of this script, with this key ended, also in failure. When both have
       the key, the round waits for both.

   ``after_sequence`` : ``int | None`` : the newest record now
       With ``new_records``: count from this ``sequence``.

   ``request_type`` : ``str | None`` : ``None``
       With ``new_records``: count only this type, such as ``report``.

**Returns:** None. A later call replaces the condition.

.. code:: python

   reef.resume_when(new_records=10, after_sequence=44, request_type="report")

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Error
     - When
   * - ``ValueError``
     - Not exactly one of the three, or ``after_sequence`` or ``request_type`` without ``new_records``
   * - 400
     - ``done`` names no training and no evaluation of this script

Pass ``after_sequence`` when you count reports. Otherwise reports that came while the round ran do not count.

finish
~~~~~~

End the run after this round.

.. code:: python

   reef.finish(reason: str) -> None

**Scripts:** src and tests.

**Parameters:**

.. container:: config

   ``reason`` : ``str`` : required
       Why, 1 to 1000 characters. ``reef recipe status`` shows it.

**Returns:** None.

.. code:: python

   reef.finish("the score reached 0.95")

Keep data between rounds
------------------------

state
~~~~~

The JSON values that ``src`` keeps for the whole run. A property. The tests can read it.

**Scripts:** src and tests.

**Returns:** a ``ScriptState``.

.. code:: python

   reef.state.set("cursor", 44)
   print(reef.state.get("cursor"), reef.state.get("best", 0.0), reef.state.keys())

.. code:: text

   44 0.0 ['cursor']

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Method
     - What it does
   * - ``get(key, default=None)``
     - The value, or ``default`` when there is none
   * - ``set(key, value)``
     - Keep a JSON value of at most 1 MiB. None removes the key
   * - ``update(**values)``
     - ``set`` for each keyword
   * - ``delete(key)``
     - Remove the key. An unknown key changes nothing
   * - ``keys()``
     - All keys, in increasing order

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Error
     - When
   * - 400
     - The key has not the form of `Keys`_
   * - 403 ``round_forbidden``
     - The tests write the state of ``src``, or ``src`` reads the state of the tests
   * - 413
     - The value is larger than 1 MiB

tests_state
~~~~~~~~~~~

The state of the tests, with the same methods. A property. ``src`` cannot read it.

**Scripts:** tests.

**Returns:** a ``ScriptState``.

.. code:: python

   reef.tests_state.set("best", 0.5)

Call the served model
---------------------

model_url
~~~~~~~~~

The base URL of the model that the scenario serves. An attribute.

**Scripts:** src.

**Returns:** a ``str``, or None in the tests and when the scenario serves no model.

.. code:: python

   from openai import OpenAI

   client = OpenAI(base_url=reef.model_url + "/v1", api_key=reef.model_token)
   messages = [{"role": "user", "content": "What is 6 x 7?"}]
   answer = client.chat.completions.create(model="active", messages=messages)

An Anthropic client takes ``reef.model_url`` without ``/v1``. While the model starts, a call returns 503. Reef does not
record these calls, and they do not stream (`limits <http-api-recipe-runs.rst#call-the-served-model>`__).

model_token
~~~~~~~~~~~

The API key for ``model_url``. A property.

**Scripts:** src.

**Returns:** a ``str``, or None without a ``model_url``.

Call a model outside Reef
-------------------------

REEF_MODELS_URL
~~~~~~~~~~~~~~~

The base URL of the models that `inference.models <configuration-inference.rst#name-models-outside-reef>`__ of the
deployment names. An environment variable, set in every round.

**Scripts:** src.

Add the name of a model. The key is ``REEF_RECIPE_TOKEN``, and Reef adds the provider's own key. This example reads the
name from the recipe's config, where ``active`` means the model that the scenario serves:

.. code:: python

   import os

   from openai import OpenAI

   name = reef.config["model"]
   base = reef.model_url if name == "active" else os.environ["REEF_MODELS_URL"] + "/" + name
   client = OpenAI(base_url=base + "/v1", api_key=os.environ["REEF_RECIPE_TOKEN"])
   messages = [{"role": "user", "content": "What is 6 x 7?"}]
   answer = client.chat.completions.create(model=name, messages=messages)

Reef does not record these calls (`limits <http-api-recipe-runs.rst#call-a-model-outside-reef>`__).

Values
------

The methods return these frozen dataclasses. Import them from ``reef_client.recipe``.

RoundContext
~~~~~~~~~~~~

What `round`_ gives.

.. container:: config

   ``recipe_name`` : ``str``
       ``name`` of ``recipe.yml``.

   ``recipe_version`` : ``str``
       ``version`` of ``recipe.yml``.

   ``round`` : ``int``
       The number of the round, from 0.

   ``attempt`` : ``int``
       The number of the attempt, from 1.

   ``start_artifact`` : ``str | None``
       The training start when the attempt opened: the newest trained artifact, also when it does not serve, or the one
       that a person set with `train-from
       <http-api-training.rst#post-reef-scenarios-scenario-train-from>`__.

   ``training_start`` : ``str | None``
       A property: the value of ``start_artifact`` under a clearer name. A job that finishes in this attempt does not
       change it.

   ``serving_artifact`` : ``str | None``
       The artifact that served when the attempt opened. Like ``start_artifact``, it is None while the runtime has none.

   ``config`` : ``dict[str, Any]``
       As `config`_.

   ``budget`` : ``dict[str, Any]``
       ``limits`` and ``used``.

   ``history`` : ``tuple[RoundSummary, ...]``
       Each earlier decided round, oldest first.

RoundSummary
~~~~~~~~~~~~

One earlier round, in ``history``.

.. container:: config

   ``round`` : ``int``
       Its number.

   ``outcome`` : ``str``
       ``served``, ``kept`` (the version before stays) or ``failed``.

   ``candidates`` : ``tuple[str, ...]``
       What ``src`` proposed.

   ``served_artifact`` : ``str | None``
       The candidate that serves after it. None when the outcome is not ``served``.

   ``feedback`` : ``dict[str, Any]``
       What the tests told ``src``.

   ``metrics`` : ``dict[str, float]``
       The numbers of the tests, with ``reward``. Empty for ``src``.

   ``reason`` : ``str | None``
       The reason of the tests. For a round without tests, Reef writes it, such as ``the round has no tests``. None for
       ``src``.

TrajectorySet
~~~~~~~~~~~~~

What `register_set`_ gives.

.. container:: config

   ``name`` : ``str``
       The name of the set, for `train`_.

   ``records`` : ``int``
       How many records it was made from.

   ``trajectory_count`` : ``int``
       How many trajectories it holds.

   ``skipped`` : ``tuple[str, ...]``
       Records that gave none, because Reef no longer keeps them or one of their calls.

TaskSet
~~~~~~~

What `register_tasks`_ gives.

.. container:: config

   ``name`` : ``str``
       The name of the benchmark, for `train`_, `evaluate`_ and `tasks`_.

   ``tasks`` : ``dict[str, str]``
       The ID of each task by the name of its directory, or by its ID for a task that was given by ID.

Training
~~~~~~~~

What `train`_, `training`_ and `wait`_ give.

.. container:: config

   ``key`` : ``str``
       The key of the action.

   ``request_id`` : ``str``
       The ID of the training request.

   ``state`` : ``str``
       ``queued``, ``running``, ``finished`` or ``failed``.

   ``job_id`` : ``str | None``
       The job, once there is one.

   ``artifact_id`` : ``str | None``
       The newest checkpoint, also of a ``failed`` job. Once ``finished``, the artifact to propose, or None when the job
       saved none.

   ``error`` : ``str | None``
       Why it failed.

   ``metrics`` : ``dict[str, Any] | None``
       What the backend reported, once the job ended. A job on tasks has ``rollout_rewards``: a list of rewards for the
       ID of each task. None for a request that failed without a job.

   ``ended`` : ``bool``
       A property: ``finished`` or ``failed``.

Evaluation
~~~~~~~~~~

What `evaluate`_, `evaluation`_ and `wait_evaluation`_ give.

.. container:: config

   ``key`` : ``str``
       The key of the action.

   ``evaluation_id`` : ``str``
       The ID of the evaluation.

   ``state`` : ``str``
       ``queued``, ``running``, ``finished`` or ``failed``.

   ``error`` : ``str | None``
       Why it failed.

   ``mean_score`` : ``float | None``
       The mean of the scored rollouts, once finished. None when every rollout failed.

   ``script`` : ``str | None``
       The script that started it, when the call named one.

   ``model`` : ``str | None``
       The name of the served model that answered.

   ``model_artifact_id`` : ``str | None``
       The artifact with the weights that answered. Compare it to know whether two evaluations ran the same model.

   ``ended`` : ``bool``
       A property: ``finished`` or ``failed``.

   ``tasks`` : ``tuple[dict[str, Any], ...]``
       A property, read on first use: each task's ``task`` (its ID), ``task_index`` and ``rollouts``, each with
       ``repeat``, ``state`` (``waiting``, ``running``, ``scored`` or ``failed``), ``score``, ``rewards`` and
       ``error``. ``score`` is None unless the rollout is ``scored``, and ``error`` None unless it ``failed``.
       ``rewards`` is None unless it is ``scored``, and also when Reef no longer keeps them.

ArtifactTree
~~~~~~~~~~~~

What `artifact_tree`_ gives.

.. container:: config

   ``artifact_id`` : ``str``
       The artifact.

   ``files`` : ``dict[str, str]``
       The text of each file by its path.

   ``adapter`` : ``str``
       The harness adapter, such as ``pi``.

   ``parts`` : ``dict[str, dict[str, Any]]``
       What the adapter takes, such as ``rules``: its ``path``, ``format``, ``renders`` and ``holds``.

   ``config_targets`` : ``tuple[str, ...]``
       The names that ``{name}`` takes in the path of the ``config`` part.

Next
----

Read a complete script in `Write a recipe <../developer-guide/write-a-recipe.rst#the-round-script>`__, or look up a
file or key in `The recipe format <../user-guide/recipes/recipe-directory.rst>`__.
