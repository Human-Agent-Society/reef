Recipe programs
===============

A recipe program decides what to run next. Use one when a later step needs an earlier result.
For example, train on one set of examples, then start the next job from the artifact the first job produced.

Use a `recipe class <recipe-classes.rst>`__ to define how each job learns. A program can call
the same class several times with different inputs.

Run a recipe
------------

Start with the `isolated trainer <recipe-file.rst#train-one-isolated-candidate>`__.
It registers a trainer named ``fit``. You need a starting artifact and two trajectory sets in the scenario.

Write an async function that takes one JSON object and returns a JSON value.
Import ``call`` from ``reef.protocol.recipe``. Reef runs each operation when the function awaits it.

Save this as ``two_batches.py`` on the Python path of the processes that load and run recipes.

.. code:: python

   from reef.protocol.recipe import call


   async def run(inputs):
       first = await call(
           "recipe.run",
           name="fit",
           inputs={"start": inputs["start"], "sets": inputs["first"]},
       )
       return await call(
           "recipe.run",
           name="fit",
           inputs={"start": first["artifact_id"], "sets": inputs["second"]},
       )

Register the function beside ``fit`` under ``recipes``. Set ``run_policy.entrypoints`` to ``[study]``.
This allows a client to start ``study``, which can call ``fit`` as a child.

.. code:: yaml

   study:
     protocol: reef.recipe/v1
     entrypoint: two_batches:run

Mount the updated recipe file. Send this body to `the command endpoint <../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.
Replace the artifact and set names with resources held by the scenario.

.. code:: json

   {
     "command": "run",
     "arguments": {
       "name": "study",
       "request_id": "study-1",
       "inputs": {
         "start": "M0",
         "first": [{"name": "A"}],
         "second": [{"name": "B"}]
       }
     }
   }

If the first job produces ``M1``, the second job starts from ``M1`` and trains on set ``B``.
`Read the run <../../reference/http-api-scenarios.rst#read-a-recipe-run>`__ to get the second job's
``job_id`` and ``artifact_id``. The initial command starts the run and can return before either job finishes.

What a call can do
------------------

Await one operation at a time. Control checks the entire call tree against the same ``run_policy``.

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Operation
     - Input
     - Result
   * - ``call("recipe.run", name=name, inputs=inputs)``
     - A name from ``recipes``. Each call receives only the inputs you pass. Omit them for an empty object.
     - The value the child returns.
   * - ``call("evaluate", **request)``
     - An `evaluation request <../../reference/http-api-evaluation.rst>`__.
       Give ``artifact_id`` and exactly one of ``harness`` and ``model``. Omit ``start_id``.
     - ``evaluation_id``, ``mean_score`` and ``evaluation`` with each rollout's score.
   * - ``call("process", **request)``
     - The deployment's trajectory processor defines the request. Reef's processor takes ``evaluation_id``,
       a set title ``name`` and optionally ``min_score``. It keeps scored rollouts at or above that score.
     - Reef's processor returns ``set``, ``read``, ``kept`` and ``trajectory_count``.
       One rollout can have several scored conversations.
   * - ``call("train", **request)``
     - A `training request <../../reference/http-api-training.rst#request-training>`__.
       Include ``text``, ``session`` and ``artifact_id``. The last two can be empty strings.
       Use ``sets`` for trajectory sets or benchmarks. Set ``train_from`` to pin the start.
       The run policy controls isolation.
     - ``request_id``, ``job_id``, ``artifact_id`` of the job's last checkpoint, and ``metrics``.
   * - ``call("rollout", **request)``
     - The same request and permission as ``evaluate``. Use separate collection and held-out tasks.
     - The evaluation result. Pass its ``evaluation_id`` to ``process`` to obtain a set.
   * - ``call("command.wait", reason="Choose the next step")``
     - A nonempty reason. A client replies with ``step`` or ``finish``, including ``expected_run_id`` and ``expected_step``.
     - An object with ``command`` and ``arguments``. The program decides which operation to request next.

How replay works
~~~~~~~~~~~~~~~~

When the first job finishes, Reef runs ``run(inputs)`` again from the start. The first ``await``
returns the recorded result. Only the second call requests new work.

- Use only the inputs and earlier results to decide what to call. Replay fails if a previous action or request changes.
- Avoid I/O, clock reads, random sampling and changes to shared state.
- Keep saved state within 4 MiB. Return IDs and scores for large results.
- Change ``run_policy.revision`` when you change installed code.
  See `Recover a run`_ if a step fails.

Compare two updates on held-out tasks
-------------------------------------

The `CLE comparison program <https://github.com/Human-Agent-Society/reef/blob/main/docs/user-guide/recipes/cle_comparison.py>`__
takes two ordered pairs of trajectory set names. It trains once on the first pair. It forks that checkpoint
into two jobs. One uses both new sets. The other replaces the first new set with the last old set.
Only then does it score all four artifacts. It reports task scores and the difference between the branches.
The benchmark defines the scores. A numeric spot check does not establish official CLE success.

Install the file as ``cle_comparison.py``. Use ``entrypoint: cle_comparison:run`` and ``protocol: reef.recipe/v1``.
Allow ``[train, evaluate]`` with ``isolated_training: true`` on an SFT trainer. The following example inputs
use placeholder names. Supply four sets, the initial artifact, your backend's parameters and a fixed
evaluation request with one rollout per task.

.. code:: json

   {"start":"M0","batches":[["A0","A1"],["B0","B1"]],"parameters":{},
    "evaluation":{"task_names":["heldout-1","heldout-2"],"harness":{"name":"terminus-2"},"rollouts_per_task":1}}

A named weight recipe
---------------------

``WeightTrainingRecipe.run`` requests one job. It accepts either form of ``inputs``.

- ``{"start": "M0", "sets": [{"benchmark": "coding"}]}`` selects a benchmark's train tasks.
  An optional ``evaluation`` belongs to the caller.
- ``{"request": {"train_from": "M0", "sets": [{"name": "examples"}]}}`` selects trajectory sets.
  The request can include ``text``, ``session`` and ``artifact_id``.

The recipe supplies its own objective and job parameters for the installed backend. Callers cannot
override them through ``inputs``. Control merges these parameters over the mounted trainer's defaults.
The trainer checks the samples and builds the job. The recipe returns ``job_id`` and ``artifact_id``.

The selectors determine the job kind. A request cannot mix trajectory sets and benchmarks.

Call another recipe
-------------------

``AutoResearcher`` compares named recipes against the same starting artifact. For example, use the
`isolated SFT file <recipe-file.rst#train-one-isolated-candidate>`__ on Tinker. Replace ``recipes``
and ``run_policy`` with the sections below. Choose a task from the scenario's evaluation split,
a supported harness and a training set.

.. code:: yaml

   recipes:
     research:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe.research:AutoResearcher.run
       config:
         candidates: [small, large]
         sets: [{name: examples}]
         target_score: 0.8
         evaluation:
           task_names: [holdout]
           harness: {name: terminus-2}
           rollouts_per_task: 2
     small:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe:WeightTrainingRecipe.run
       config:
         job-parameters: {objective: sft, learning_rate: 0.00001}
     large:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe:WeightTrainingRecipe.run
       config:
         job-parameters: {objective: sft, learning_rate: 0.00002}
   run_policy:
     entrypoints: [research]
     kinds: [evaluate, train]
     isolated_training: true

Mount the file. Mount the updated recipe file. Send this body to `the command endpoint <../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.
Replace ``M0`` with an artifact of the scenario.

.. code:: json

   {"command": "run", "arguments": {"name": "research", "request_id": "study-1", "inputs": {"start": "M0"}}}

#. The parent scores ``M0`` on ``holdout``. If the mean reaches ``target_score``, it finishes immediately.
#. Otherwise ``small`` trains from ``M0``. The parent evaluates the resulting artifact on the same tasks.
#. If the best score is still below the target, ``large`` trains from ``M0`` on the same data.
   The parent scores its artifact. Omit ``target_score`` to try every candidate.

Every requested rollout must have a score. The first run returns the best ``artifact_id``, ``mean_score``,
``evaluation_id`` and ``recipe``, plus all ``results`` in order. Ties keep the earlier entry.
A null ``recipe`` means the baseline won. The comparison reports the winner and leaves selection to you.

To supply sets at start, move ``sets`` from ``research.config`` to the run inputs. To vary data by
candidate, omit the shared sets and use ``reef.control.recipe.research:TrainAndScore.run`` with each
candidate's ``config.sets`` and optional ``config.parameters``. This child trains and scores its own artifact.
The parent supplies the same ``start`` and ``evaluation`` to each child and uses its returned score.

Combine built-in recipes
------------------------

``reef.control.recipe.program:Sequence.run`` calls named recipes in order. Each receives the original inputs.
The sequence returns the last result. A step can also specify ``kind: evaluate``, ``process`` or ``train``
and a fixed ``request``. To use an earlier result in a later request, write a ``run`` method as above.

For example, let a client choose a baseline check before automatic rounds. On the isolated SFT trainer,
replace ``recipes`` and ``run_policy`` with the sections below. Set ``start_artifact_id`` to the artifact
to improve. Use two different task names from the scenario's evaluation split.

.. code:: yaml

   recipes:
     study:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe.program:Sequence.run
       config:
         steps:
           - {kind: recipe, name: review}
           - {kind: recipe, name: improve}
     review:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe.directed:Directed.run
       config: {max_steps: 3, kinds: [evaluate]}
     improve:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe.rounds:Rounds.run
       config:
         start_artifact_id: M0
         harness: {name: terminus-2}
         rollout: {task_names: [practice]}
         score: {task_names: [holdout]}
         training_recipe: fit
         max_rounds: 2
     fit:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe:WeightTrainingRecipe.run
       config:
         job-parameters: {objective: sft}
   run_policy:
     entrypoints: [study]
     kinds: [evaluate, process, train]
     isolated_training: true

Start ``study`` with the ``run`` command. The parent waits for ``review``. Send ``step`` to evaluate an
artifact. Sending ``finish`` or reaching the third step starts ``improve``. It calls ``fit`` once per
training round. To end the entire study, send ``stop``.

Rounds
------

``reef.control.recipe.rounds:Rounds.run`` improves an artifact in rounds. It uses the configured
``start_artifact_id``. If you pass ``inputs.start``, the two IDs must agree.

#. Round 0 scores the start artifact on the scoring tasks.
#. Each later round evaluates its artifact on the rollout tasks. The rollouts are the round's data.
#. The deployment's trajectory processor turns the rollouts into a trajectory set.
#. The round trains a new artifact, either directly or through a named recipe.
#. An evaluation scores the new artifact on the scoring tasks. The round improved when its score is more than
   ``min_improvement`` above the best score before it.

The named call returns a ``rounds`` list. Each entry summarizes a round
(its evaluations, its set, its training request and job, its new artifact, its score). ``best`` identifies the
highest scoring round by number.

.. list-table::
   :header-rows: 1
   :widths: 26 58 16

   * - Config key
     - Meaning
     - Default
   * - ``start_artifact_id``
     - The artifact that round 0 scores and round 1 starts from.
     - required
   * - ``rollout``, ``score``
     - ``{task_names, rollouts_per_task}``: the tasks of the rollouts and of the scoring, among the scenario's
       evaluation tasks. The two lists share no task. Without ``score``, the rounds score on the rollout tasks
       (below).
     - ``rollout`` required; 1 rollout for each task
   * - ``harness``
     - The ``harness`` of each evaluation request.
     - required
   * - ``process``
     - The keys of each request to the trajectory processor. The round adds ``evaluation_id`` and ``name``, a name
       for the set that the run writes. The processor must return ``set`` and ``kept``.
     - ``{}``
   * - ``set_prefix``
     - A named run requests ``<set_prefix> round <number> <run_id>``. The ID stays the same on restart.
       An older single-recipe file omits it.
     - ``rounds``
   * - ``data_policy``
     - ``all_rounds`` trains each round from the start artifact on the sets of every round. ``this_round`` trains
       from the round's artifact on the round's set.
     - ``all_rounds``
   * - ``rollout_with``
     - The artifact of a round's rollouts: the ``best`` one so far, or the ``newest``.
     - ``best``
   * - ``parameters``
     - Job parameters for a direct training request. Omit when using ``training_recipe``.
     - none
   * - ``training_recipe``
     - Child name in ``recipes``. The child receives ``inputs.request`` with ``train_from`` and ``sets``.
       It supplies its own parameters and returns ``job_id`` and ``artifact_id``.
     - none
   * - ``max_concurrent_rollouts``
     - The limit of each evaluation.
     - the deployment's
   * - ``max_rounds``
     - The rounds after round 0, from 1 to 20.
     - 3
   * - ``patience``
     - Finish after this many rounds in a row without improvement.
     - never
   * - ``min_improvement``
     - From 0 to 1.
     - 0
   * - ``min_samples``
     - Finish when ``trajectory_count`` is below this number. A custom processor that omits ``trajectory_count``
       must give the trajectory count in ``kept``.
     - 1
   * - ``min_scored_fraction``
     - The fraction of an evaluation's scheduled rollouts that must have a score for the evaluation to score an
       artifact; above 0, at most 1.
     - 1

An evaluation scores an artifact only when at least ``min_scored_fraction`` of its scheduled rollouts has a score.
Otherwise the run pauses. Missing scores indicate infrastructure failures.

**Rounds on one set of tasks.** Leave ``score`` out, and set ``rollout_with: newest``, to raise the score on the
rollout tasks themselves. The rollouts of a round then also score the artifact that made them, so a round has one
evaluation. Round 1 uses the starting artifact and gives the score of round 0. Later rounds use the previous
round's artifact. A final evaluation scores the last artifact. These scores measure only the rollout tasks.

Directed
--------

``reef.control.recipe.directed:Directed.run`` waits for a client to choose each step. It can be a child
such as ``review`` above or a separate entrypoint. For a client that also processes trajectories and
trains, use these sections on the same SFT trainer.

.. code:: yaml

   recipes:
     guide:
       protocol: reef.recipe/v1
       entrypoint: reef.control.recipe.directed:Directed.run
       config: {max_steps: 4, max_iterations: 1}
   run_policy:
     entrypoints: [guide]
     kinds: [evaluate, process, train]
     isolated_training: true

Send the following bodies to `the command endpoint <../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.
Start a run and read ``status.procedure`` in the response.

.. code:: json

   {"command": "run", "arguments": {"name": "guide", "request_id": "guide-1"}}

Send ``step`` only while ``available_commands`` includes it. Check ``step_options.kinds``.
Replace ``R`` with ``procedure.active_run_id`` and the example step numbers with the current ``number``.
Both guards are optional. They prevent a delayed command from acting on a different run or step.
Use the artifact and task IDs of your scenario.

.. code:: json

   {"command": "step", "arguments": {
     "expected_run_id": "R", "expected_step": 1, "kind": "evaluate",
     "request": {"artifact_id": "M0", "harness": {"name": "terminus-2"}, "task_names": ["practice"]}
   }}

Poll `the client contract <../../reference/http-api-scenarios.rst#read-the-client-contract>`__ after each step.
While the run is active, ``status.procedure.procedure.steps`` lists the request and result summaries.
When the next step is available, pass the returned ``evaluation_id`` to Reef's processor.

.. code:: json

   {"command": "step", "arguments": {
     "expected_run_id": "R", "expected_step": 2, "kind": "process",
     "request": {"evaluation_id": "e1", "name": "practice rollouts"}
   }}

If ``trajectory_count`` is positive, train on the returned ``set``. Then evaluate the new ``artifact_id``
as in the first step, using the current step number. To end ``Directed`` early, send ``finish`` with a
``reason``. A step can include a ``note``. Each text field takes 1 to 4,000 characters.

.. code:: json

   {"command": "step", "arguments": {
     "expected_run_id": "R", "expected_step": 3, "kind": "train",
     "request": {"text": "Train on practice", "session": "", "artifact_id": "",
                 "sets": [{"name": "s1"}], "train_from": "M0"}
   }}

.. list-table::
   :header-rows: 1
   :widths: 26 58 16

   * - Config key
     - Meaning
     - Default
   * - ``max_steps``
     - Finish after this many steps, even if the last artifact has no score.
     - none
   * - ``deadline``
     - Absolute cutoff with time zone, for example ``"2030-04-30T18:00:00Z"``.
     - none
   * - ``max_iterations``
     - Take at most this many training steps. Finish when the last iteration ends.
     - none
   * - ``kinds``
     - The step kinds a client can give, subject to ``run_policy.kinds``.
     - all three
   * - ``max_concurrent_rollouts``
     - The highest limit of an evaluation step. A step that names no limit gets this one.
     - none

Choose a deadline or count limits. With a deadline, the client can choose how many experiments to run.
The cutoff also applies while waiting for commands, during a child call and after recovery. At expiry the
runner refuses new work and retries. On the next clock event it stops the run and requests cancellation of
outstanding training and evaluation calls. A custom trajectory processor can implement ``cancel`` for work
already running. Resource release is asynchronous. Restarting the runner does not extend the deadline.

For count limits, set ``max_steps``, ``max_iterations`` or both to positive integers. Only ``max_steps`` bounds the total number of
steps. It is required if ``kinds`` excludes ``train``. A retry is another attempt at the same step.

Each iteration has at most one training step. It ends when an evaluation of the new artifact returns a
non-null ``mean_score``, including zero. Scoring another artifact leaves the iteration open. Starting another
training step starts the next iteration, even if the previous artifact has no score. When ``kinds`` excludes
``evaluate``, the training step ends the iteration.

``Directed`` counts a rejected candidate or a skipped job as a completed training step. Either ends the
iteration immediately. A failed step or a cancelled training request pauses the run. A command refused
before the step starts leaves the run waiting. For example, if an evaluation request lacks both
``harness`` and ``model``, correct it and send it again.

The finished call's ``result.steps`` gives each step's ``iteration`` (from 1), ``note``, request and result summary.
It replaces ``task_names`` with ``task_count``. Read the full evaluation or job by the ID in the result.

Save progress between steps
---------------------------

For a long run, a configured method can keep a short JSON summary in ``ctx.state``.
Return ``Checkpoint(action, state)`` from ``run(self, ctx)``. Import ``Checkpoint`` from
``reef.control.recipe`` and ``Step``, ``RunRecipe`` and ``Await`` from ``reef.protocol.recipe``.
Choose checkpointing or replay for the entire call. Reef cannot mix the two.

- ``Step(kind, request)`` asks for an external step. Reef resumes the recipe with ``ctx.state``,
  ``ctx.completed`` and ``ctx.result``.
- ``RunRecipe(name, inputs)`` calls a child. Reef supplies its return value in ``ctx.child_result``.
- ``Await(reason)`` waits for a command from the recipe's ``commands``. Reef supplies ``ctx.command`` and
  ``ctx.arguments``. Raise ``ValueError`` to reject a command. The optional ``step_options(state)``
  describes the steps available while waiting.
- ``Finish(reason)`` returns the saved state as the result of the named call.

The default ``Recipe.run`` supports existing ``next_step(state, step, result)`` and
``command(state, name, arguments)`` implementations. Each returns the next action and the new state.
The first ``next_step`` call receives three null values. ``Directed`` and ``Rounds`` checkpoint the same calls
that module functions await. This keeps a compact summary instead of the full replay history.

Run independent steps together
------------------------------

A named checkpoint recipe with a ``step`` command can override ``allows_parallel_steps(state)``.
Return True only when the recipe can accept independent work. The default is False.
Concurrent training requires isolated training and an explicit ``train_from``.

A backend can publish capacity limits through ``TrainingBackendFacts.recipe_resources()``.
Read these public limits in ``ctx.resources``. An empty mapping means no limits were supplied.
On each submission, validate dependencies and reserve capacity in the checkpoint before returning a
``Step``. Check the total resources of all pending attempts, including those awaiting cancellation.
Store ``ctx.step_number`` with each request. Reef supplies the same number on completion, even after
a retry or restart. Apply each result to the latest checkpoint and release only that step's capacity.
Results can arrive in any order. Return a checkpoint with ``Await`` while other attempts remain.
A failed attempt keeps its reservation and blocks new steps. Other attempts keep running.
After fixing the cause, retry the paused step with its run ID, step number and attempt number.
The retry uses the saved request and reservation. It does not add a step.
Drain concurrent steps before reverting to a version that only reads single-step state.

Recover a run
-------------

Reef stores the current step with the scenario. When control restarts, it resumes pending work with
the same call ID. A client can `read the run <../../reference/http-api-scenarios.rst#read-a-recipe-run>`__
using an ID from the parent or any child.

- A named recipe can override ``can_stop_early(state, step)`` to return True for a training or evaluation
  step that it can end early. The default is False. For training, control must first accept the request.
  The client can then send ``early_stop`` with the run, step and attempt guards and a reason.
  Control saves the intent and cancels the same call on recovery. After confirmed cancellation,
  ``ctx.result`` has ``outcome="early_stopped"``, ``reason`` and the ``evaluation_id`` or ``request_id``
  (also ``job_id`` if a job ended). It has no final score or artifact. Count the trial against its limits.
  A worker can take time to release its resources.
- An external failure, a direct cancellation or a step rejected with ``StepRejectedError`` pauses
  the affected step. Fix the cause and send ``retry`` for a new attempt. Use ``stop`` only to end the whole run.
- A job that produces no artifact normally pauses the runner. Set ``accepts_unpublished_training = True``
  to handle a rejected candidate or skipped job. Its result has a null ``artifact_id``, an ``outcome``
  of ``rejected`` or ``skipped`` and a ``reason``. Other failures still pause the runner.
- An exception in named recipe code ends the active calls as ``failed``. Read their ``error`` before
  starting again with a new request ID.
- ``stop`` ends all active calls. Cancel jobs that already started separately. ``restart`` makes a stopped
  runner wait for another start. A trigger can start work on the next poll.
