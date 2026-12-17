Recipe classes
==============

Reef uses one ``Recipe`` class for the recipe a scenario mounts and for recipes called by name.
A mounted training recipe selects the classes that turn records into jobs and decide whether new artifacts serve.
The table shows when Reef uses each class. For a walkthrough, see
`Write a recipe <../../developer-guide/write-a-recipe.rst>`__.

.. list-table::
   :header-rows: 1

   * - Attribute
     - Base class
     - Called by
     - Called
   * - ``report``
     - ``Report``
     - control
     - For each ``POST /reef/report``, before the report is stored
   * - ``samples``
     - ``ReportSamples``
     - samples service
     - Once for each stored report
   * - ``jobs``
     - ``Jobs``
     - control
     - When ``recipe.jobs.job-samples`` samples wait
   * - ``algorithm``
     - ``WeightAlgorithm`` or ``HarnessAlgorithm``
     - training service
     - Once for each job
   * - ``evaluation``
     - ``Evaluation``
     - control
     - When training publishes a new version, or when its evaluation finishes
       (`When control asks`_)

When a client, trigger or parent calls a recipe, its entrypoint decides which steps to take and what to return.
See `Run a recipe`_ for training, evaluation and calls to other recipes.

Report
------

.. code:: text

   @dataclass(frozen=True)
   class Report:                                  # reef/protocol/reports.py
       def validate(self) -> None                 # optional: rules between fields

A subclass is a frozen dataclass. Each field is one field of the report body:

- The field ``score`` is the body's top-level ``score``. Every other field is ``metadata.<field>``.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``. A
  ``float`` takes any JSON number. An ``int`` takes a number with an integral value. Neither takes a boolean.
- A field without a default is required. ``null`` passes only for a ``| None`` field.
- ``validate()`` raises ``ReportValidationError`` for a rule between fields.

Control answers 400 for a body that does not parse, and the message names the field. Every report also passes two
checks of Reef, with or without a report class: its ``score`` is a finite number, and its ``references`` name stored
calls.

**Classes that Reef has** (`reef/core/reports/ <../../../reef/core/reports/__init__.py>`__):

- ``ScoredRolloutReport``: a required ``score``.
- ``TeacherContextReport``: an optional ``teacher_context``, the text that a distillation teacher reads beyond the
  student's request, and an optional ``score``.
- ``GridRolloutReport``: the fields of ``TeacherContextReport``, and the required ``step``, ``group`` and
  ``rollout`` of the rollout in its sampling grid, each at least 0.

Samples
-------

.. code:: text

   class ReportSamples:                           # reef/samples/reports.py
       settings_type: type = NoSettings           # the dataclass that recipe.samples fills
       settings: settings_type
       def make_sample(self, context: ReportContext) -> Sample | SkippedReport
       def make_grouping(self) -> ReportGrouping  # optional: which reports train together

``make_sample`` makes one sample of one report:

- It returns a ``Sample``, or ``SkippedReport(reason)`` for a valid report that trains nothing.
- It raises ``ValueError`` for a report that breaks the recipe's contract. The item of the report fails.
- It makes no network call and no model call.
- The default returns the report's calls as one ``TrajectorySample``, with the report's ``score`` and its
  ``feedback`` (`make_trajectory <../../../reef/core/trajectory/atif.py>`__).

``ReportContext`` (`reports.py <../../../reef/samples/reports.py>`__):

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

``Sample`` is ``TrajectorySample | TaskSample`` (`samples <../../../reef/protocol/samples/__init__.py>`__):

.. list-table::
   :header-rows: 1

   * - Field
     - Value
   * - ``TrajectorySample.trajectory``
     - An ATIF document: ``schema_version`` ``ATIF-v…``, an ``agent`` object and a non-empty ``steps`` list. Reef's
       fields are in ``extra.reef``. The training backend renders the tokens
   * - ``TrajectorySample.group_id``
     - The comparison group of the sample in the job, or None
   * - ``TrajectorySample.source_agent_record_ids``
     - The calls that the sample came from
   * - ``TaskSample.task_path``
     - A task directory, for a training backend that rolls the task out
   * - ``TaskSample.metadata``, ``TaskSample.files``
     - The task's metadata, and its files in the task file store

Samples without a report
~~~~~~~~~~~~~~~~~~~~~~~~

A method that learns from the recorded traffic alone subclasses ``TrajectorySamples``
(`trajectories.py <../../../reef/samples/trajectories.py>`__):

.. code:: text

   class TrajectorySamples:                       # reef/samples/trajectories.py
       def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None
       def trajectory_sample(self, run: TrajectorySet) -> TrajectorySample | None

- Control links the calls into conversations, and cuts each conversation into runs. A run is the calls
  after the last cut, up to the call where it ends. A later call of the conversation starts the next run.
- ``run_ends_after`` is the end condition: the seconds after ``last_call`` at which a run ends there, or None when
  none ends there. ``next_call`` is the first later call that continued or retried ``last_call``. The default ends a
  run when nothing continued its last call for ``recipe.samples.trajectory-idle-seconds`` (300).
- A run whose end condition returns ``0`` ends as its call arrives. Any other run ends when control next looks after its
  end time.
- ``trajectory_sample`` makes the run's sample, or returns None for a run that trains nothing. The default is the
  run's calls as one trajectory, without a reward.

.. list-table::
   :header-rows: 1

   * - Class
     - Its runs
   * - ``TrajectorySamples``
     - A conversation, after it is idle
   * - ``InferenceSamples`` (`traces.py <../../../reef/samples/traces.py>`__)
     - Each call by itself, at once: one unscored trace of each call
   * - ``FinishedRunSamples`` (`traces.py <../../../reef/samples/traces.py>`__)
     - Each call by itself; only a call that ends with a final reply trains

A class can also:

- admit only some calls as calls of a conversation (``admits``), such as an agent's main turns and not its side
  calls;
- name the call that a call follows when its messages do not continue it (``follows``), such as by a session tag;
- name the call after a run that its sample reads (``next_state``), such as the next state that a judge reads: the
  set carries it in ``TrajectorySet.next_call``.

A class whose sample calls a model, as a judge does, sets ``model_call_concurrency`` to the number of samples that
may call it at once. Control then sends its record sets to the samples service in every deployment, so a trainer
never waits for the model, and the samples service makes that many samples of one item at once, each on its own
thread. ``make_samples`` of such a class may block; it must be safe to call from several threads at once.

OpenClaw-RL uses all three (`samples.py <../../../recipes/openclawrl/samples.py>`__): a turn ends when its next turn
arrives, and a judge scores it by that next turn.

Jobs
----

.. code:: text

   class Jobs:                                    # reef/train/jobs/base.py
       def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData

- ``samples`` are the samples of the job, oldest first. The job uses up every one of them, also one that the result
  leaves out.
- ``data_id`` is the ID that control gives the job: ``<scenario>:data:<number>`` for a job that starts when enough
  samples wait, and ``<scenario>:request:<request id>`` for a job of a training request.
- The result has the ID ``data_id``. Its ``samples`` are the samples that the job trains, in training order.
- The default of a weight recipe, ``DistillJobData``, holds the samples as they come
  (`distill.py <../../../reef/train/jobs/distill.py>`__).
- A jobs class's name ends in ``JobData`` by convention, such as ``SFTJobData``.
- Its ``settings_type`` subclasses ``JobsSettings``, which holds ``job-samples`` and ``buffer-size``. Settings that
  subclass only ``PluginSettings`` refuse ``recipe.jobs.job-samples`` as an unknown field.
- ``recipe.jobs.job-samples`` sets how many samples start a job.

Import ``JobData`` and ``TrainingRequest`` from ``reef.protocol.training``.

``JobData`` (`job_data.py <../../../reef/protocol/training/job_data.py>`__): ``data_id``, the job's ID, and ``samples``, the samples
that the job trains.

Algorithm
---------

A weight recipe's algorithm subclasses the class of its training backend: ``SlimeAlgorithm`` or
``TinkerAlgorithm``. Both are a ``WeightAlgorithm``.

.. code:: text

   class WeightAlgorithm:                         # reef/train/objectives.py
       name: str
       max_artifact_lag: int | None = 0           # how old a sample may be; None: any age
       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal
       # and the loss, in the form of the backend

- ``prepare_job`` runs once for each job, before the training. It gets all the samples of the job. The default
  trains every job without advantages.
- ``prepare_job`` changes neither argument, and reads no model and no GPU.
- ``state`` is the ``next_algorithm_state`` of the job before, empty for the first job.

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

``TrainingSignal`` (`objectives.py <../../../reef/train/objectives.py>`__):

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

The loss depends on the backend:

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

The attribute ``algorithm`` takes the name of a built-in algorithm, one class, or one class for each backend. The
deployment's ``training.backend`` selects the class that runs. Reef refuses to mount a recipe that has no class for
that backend, or that names a built-in algorithm that the backend does not have (400). A job names a built-in
algorithm by its name, and a class as ``package.module:Class``, so the class must be importable where the backend
runs. ``recipe.algorithm`` of the recipe file sets its options, which each job carries as ``algorithm_options``.

**Classes that Reef has.**

- ``sft`` on both backends: cross-entropy on each reply of the model.
- ``slime_dataset`` on Slime: Slime's own rollouts and loss on a prompt dataset.
- ``sdft``, ``opd`` and ``sdpo`` on Slime: distillation from a teacher's distribution over the student's own reply
  (`SDFT <../../../recipes/sdft/README.md>`__, `OPD <../../../recipes/opd/README.md>`__,
  `SDPO <../../../recipes/sdpo/README.md>`__). A recipe file names one in ``recipe.config.job-parameters.objective``
  and gives its options as ``algorithm_options`` there.
- ``tttd`` on both backends: TTT-Discover's adaptive-entropic advantages of each comparison set, with a KL penalty
  to the frozen base model (`TTT-Discover <../../../recipes/tttd/README.md>`__ and CORAL name it).
- ``openclawrl`` on Slime: OpenClaw-RL's judged reward and distillation toward a frozen teacher that reads a hint
  (`OpenClaw-RL <../../../recipes/openclawrl/README.md>`__ names it).
- ``sao`` on Slime: SAO's critic beside the policy, which trains on single scored rollouts
  (`SAO <../../../recipes/sao/README.md>`__).
- Base classes to subclass on Tinker (`losses.py <../../../reef/train/tinker_backend/objectives/losses.py>`__):
  ``ImportanceSamplingLoss`` (the trajectory's advantage on each trained token) and ``ScoreCenteredLoss``
  (Spindle's ``cispo`` loss with score centering). ``TinkerCustomLoss``
  (`base.py <../../../reef/train/tinker_backend/objectives/base.py>`__) computes a loss on the Reef host, with torch.

`Write an algorithm <../../developer-guide/write-an-algorithm.rst>`__ lists every member of ``WeightAlgorithm``,
``SlimeAlgorithm`` and ``TinkerAlgorithm``.

Harness algorithm
~~~~~~~~~~~~~~~~~

.. code:: text

   class HarnessAlgorithm:                        # reef/train/harness_backend/contract.py
       def run(self, job: HarnessJob) -> None
       @classmethod
       def check_recipe(cls, config, descriptor, evaluation) -> None   # optional
       @classmethod
       def job_samples(cls, config) -> int | None                     # optional

- ``run`` is called once for each job, in a new workspace.
- ``check_recipe`` runs when the recipe loads. It gets the method's config, the adapter and the
  ``evolution.evaluation`` section, and raises ``PluginConfigError`` for a recipe that the method cannot run. The
  default refuses nothing.
- ``job_samples`` is the number of runs that one job of the method reads, or None for any number. The harness recipe
  gives it to a ``TraceJobData`` job stage, and refuses a ``recipe.jobs.job-samples`` or ``recipe.jobs.buffer-size``
  of another size.
- Reef's built-in methods are ``ace``, ``gepa``, ``meta_harness``, ``reasoning_bank`` and ``reefine``
  (`reef/train/harness_backend/methods/ <../../../reef/train/harness_backend/methods/__init__.py>`__). A recipe names
  one by its name in ``evolution.method``, and any other method by its ``package.module:ClassName``.
- Write only files that a part of the adapter takes: ``workspace.host()["parts"]`` lists them.
- An unchanged tree skips the job. An exception fails the job, and Reef keeps none of its changes.
- Take the models and the coding agent from ``job.services``. Wrap trace text in ``untrusted_text``. Keep
  credentials out of the tree.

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
   * - ``output/``
     - The method's summary of the job

Evaluation
----------

.. code:: text

   class Evaluation:                              # reef/protocol/evaluation/selection.py
       sides: tuple[str, ...] = ("candidate",)
       def accepts(self, scores: VersionScores) -> bool

- ``accepts`` returns True to accept the version. It decides from ``scores`` alone. Reef builds the class without
  arguments.
- ``sides`` is ``()``, ``("candidate",)`` or ``("candidate", "current")``. Before it asks, Reef runs the evaluation
  tasks with each side. With ``()``, no task runs.
- Only a harness recipe can compare with the current version. A weight recipe scores only the new version: a weight
  recipe whose ``evaluation`` names the side ``current`` raises ``TypeError`` when Python defines the recipe class.
- For a weight recipe, control asks when a training step publishes the version, or when an evaluation of the
  version finishes (`When control asks`_). The evaluation runs the tasks of the scenario's ``eval`` split, as the
  scenario's ``artifact_evaluation`` setting sets. Without ``artifact_evaluation``, a class that reads scores lets no
  version serve (`Write a recipe <../../developer-guide/write-a-recipe.rst#the-evaluation>`__).
- For a weight recipe, the recipe file's ``activation`` section replaces the class, and a scenario's ``activation``
  setting replaces both (`Who decides <../../developer-guide/write-a-recipe.rst#who-decides>`__).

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
something else calls it, such as a test with ``VersionScores``. The contract of a rule is in `Activation rule
<../../developer-guide/production-interfaces.rst#activation-rule>`__.

A harness recipe's training job calls ``accepts(scores)`` of the recipe's ``evaluation`` once, right after the
method, and keeps the tree when it returns True. The activation rule then decides, as in the last row, whether the
kept version serves.

``VersionScores`` (`selection.py <../../../reef/protocol/evaluation/selection.py>`__):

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

What an accepted version is:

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

**Classes that Reef has.** A recipe class names its ``evaluation`` without config, so it can name only a class
whose config has defaults. The "Config" column says where each class gets its values.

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

Run a recipe
------------

Write an installed Python module with one asynchronous function. It receives the JSON object supplied
when the run starts. It can request work with ``await call(...)`` and return a JSON value. The same
function can run as a parent, as a child, or both.

Save this as ``two_batches.py`` on the Python path of the processes that load and run recipes.
It calls a named trainer twice. The second job starts from the first job's artifact.

.. code:: python

   from reef.protocol.recipe import call


   async def run(inputs):
       first = await call("recipe.run", name="fit", inputs={"start": inputs["start"], "sets": inputs["first"]})
       return await call("recipe.run", name="fit", inputs={"start": first["artifact_id"], "sets": inputs["second"]})

Add the following entry beside ``fit`` under ``recipes`` in
`the isolated training example <recipe-file.rst#train-one-isolated-candidate>`__.
Set ``run_policy.entrypoints`` to ``[study]``. The trainer can still call ``fit`` as a child.

.. code:: yaml

   study:
     protocol: reef.recipe/v1
     entrypoint: two_batches:run

Send this body to `the command endpoint <../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.
Replace the artifact and set names with resources held by the scenario.

.. code:: json

   {"command":"run","arguments":{"name":"study","request_id":"study-1","inputs":{
     "start":"M0","first":[{"name":"A"}],"second":[{"name":"B"}]}}}

What a call can do
~~~~~~~~~~~~~~~~~~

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
       Use ``train_from`` to pin the start. The run policy controls isolation.
     - ``request_id``, ``job_id``, ``artifact_id`` of the job's last checkpoint, and ``metrics``.
   * - ``call("rollout", **request)``
     - The same request and permission as ``evaluate``. Use separate collection and held-out tasks.
     - The evaluation result. Pass its ``evaluation_id`` to ``process`` to obtain a set.
   * - ``call("command.wait", reason="Choose the next step")``
     - A nonempty reason. A client replies with ``step`` or ``finish``, including ``expected_run_id`` and ``expected_step``.
     - An object with ``command`` and ``arguments``. The program decides which operation to request next.

Reef replays ``run`` from the beginning with recorded results until the next action. Use only protocol calls
and deterministic calculations. Avoid I/O, clock reads, random sampling and changes to shared state.
Replay fails if an earlier action's kind or request changes. Keep the saved state within 4 MiB.
Return IDs and scores for large results. Change ``run_policy.revision`` when you change installed code.

Compare two updates on held-out tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~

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

Mount the file. Send this body to `the command endpoint <../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.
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
~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~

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
~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A configured method that keeps a short summary can return ``Checkpoint(action, state)``
from ``run(self, ctx)``. Control supplies the invocation state in ``ctx``. The ``state`` is JSON. Choose this form for the entire call. Reef cannot mix it with
replaying earlier ``await`` operations in that call.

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~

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
