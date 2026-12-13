Recipe classes
==============

A recipe names three classes, ``report``, ``samples`` and ``evaluation``, its ``algorithm``, which is a built-in
name of the training backend or a class, and the ``jobs`` class that belongs to the samples and has a default. This page gives the full contract of each base class: its methods, the rules that a subclass follows, the types that it reads and returns,
and the classes that Reef has. To learn how the classes fit together, read
`Write a recipe <../../developer-guide/write-a-recipe.rst>`__ first.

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

A recipe file can also name a ``procedure``: a class that decides the steps that Reef takes for a scenario, one after
the other (`Procedure`_).

Report
------

.. code:: text

   @dataclass(frozen=True)
   class Report:                                  # reef/core/reports/base.py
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

``Sample`` is ``TrajectorySample | TaskSample`` (`job_data.py <../../../reef/core/job_data.py>`__):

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

``JobData`` (`job_data.py <../../../reef/core/job_data.py>`__): ``data_id``, the job's ID, and ``samples``, the samples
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

   class Evaluation:                              # reef/core/evaluation.py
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

``VersionScores`` (`evaluation.py <../../../reef/core/evaluation.py>`__):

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
     - Required: ``min_mean_score``. Not a recipe class's ``evaluation``: the recipe fails to load. Name
       ``evaluated`` in the recipe file's ``activation`` section
   * - ``NoEvaluationPolicy``
     - Harness
     - None
     - Every tree
     - None
   * - ``FloorPolicy``
     - Harness
     - Candidate
     - A tree whose every task reaches ``floor_score``
     - ``recipe.config.evolution.evaluation``; ``floor-score`` is 1.0 by default
   * - ``ComparePolicy``
     - Harness
     - Candidate and current
     - A tree that scores better than the current tree
     - ``recipe.config.evolution.evaluation``; ``statistic`` and ``min-margin`` have defaults

``AlwaysActivate``, ``NeverActivate`` and ``EvaluatedActivation`` are activation rules (``ActivationRule``):
``Evaluation`` classes that the ``activation`` section of a recipe file names with a config
(`the activation section <recipe-file.rst#the-activation-section>`__). For a weight recipe, that section
replaces the recipe's ``evaluation`` class, and a scenario's ``activation`` setting replaces both.

Procedure
---------

A procedure decides what a scenario does next: evaluate an artifact, process the trajectories of an evaluation, or
train. Use one for a method that takes its own steps in a fixed or a changing order, such as rounds of rollouts,
training and scoring. A recipe without a procedure trains from the records that arrive, as the other sections of this
page describe. A recipe file names the class in ``pipeline.procedure``
(`The recipe file <recipe-file.rst#a-procedure>`__).

.. code:: text

   class Procedure:                               # reef/control/recipe/procedure.py
       commands: frozenset[str] = frozenset()
       accepts_unpublished_training: bool = False
       @classmethod
       def from_config(cls, config: Mapping[str, Any]) -> Self
       def next_step(self, state, step, result) -> tuple[Step | Finish | Await, state]
       def step_options(self, state) -> dict[str, JsonValue] | None
       def command(self, state, name, arguments) -> tuple[Step | Finish | Await, state]

- ``from_config`` builds the procedure from ``pipeline.procedure.config``. Raise ``PluginConfigError`` for a config
  that the procedure refuses.
- Control calls ``next_step`` when the procedure starts and each time a step ends.

  - ``state`` is the state that the last call returned, a JSON value. It is ``None`` at the first call.
  - ``step`` is the step that just ended, and ``result`` its result. Both are ``None`` at the first call.
  - The result is the next step, ``Finish(reason)`` or ``Await(reason)``, and the new state.

- Keep nothing in the object. The state is all that Reef keeps over a restart of control, so the procedure reads
  only its arguments.
- The procedure gets only the steps that ended well. A step that fails pauses the procedure (`A paused procedure`_).
- ``Await(reason)`` makes the procedure wait for a client. ``commands`` names the commands that it then takes, and
  Reef calls ``command`` with the command's name and its ``arguments``. ``command`` returns what ``next_step``
  returns. It raises ``ValueError`` for a command that it refuses, and the client gets the message
  (`A procedure that a client drives`_).
- For a ``step`` command, ``step_options`` can return a JSON object describing the options while the procedure
  waits. Reef then checks and removes any ``expected_step`` before calling ``command``. The default returns ``None``.

A ``Step`` has a ``kind`` and a ``request``:

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - ``kind``
     - ``request``
     - ``result``
   * - ``evaluate``
     - The body of an evaluation request of the scenario
       (`Evaluations <../../reference/http-api-evaluation.rst>`__). Name the ``artifact_id`` and exactly one of
       ``harness`` and ``model``. Omit ``start_id``.
     - ``evaluation_id``, ``mean_score`` and ``evaluation``, the score of each rollout.
   * - ``process``
     - The request of the deployment's trajectory processor. Reef's own processor takes ``evaluation_id``, an ended
       evaluation of the scenario, ``name``, the title of the trajectory set that it writes, and optionally
       ``min_score``. It keeps the scored rollouts with at least that score, or every scored rollout. A deployment
       can have another processor, with a request of its own.
     - Reef's processor returns the set name (``set``), scored rollouts read (``read``) and kept (``kept``), and
       trajectories written (``trajectory_count``). One rollout can have several scored conversations.
   * - ``train``
     - The body of a `training request <../../reference/http-api-training.rst#request-training>`__.
       Include ``text``, ``session`` and ``artifact_id``. The last two can be empty strings. Use ``train_from`` to
       choose the starting artifact.
     - ``request_id``, ``job_id``, ``artifact_id``, the artifact of the job's last checkpoint, and the job's
       ``metrics``.

By default, a job that produces no artifact pauses the procedure. Set ``accepts_unpublished_training = True``
to receive a result when selection rejects the candidate or the job skips training. The result has a null
``artifact_id``, an ``outcome`` of ``rejected`` or ``skipped``, and a ``reason``. A failed job always pauses the
procedure.

This procedure evaluates the artifact of its config once, and then finishes:

.. code:: python

   class EvaluateOnce(Procedure):
       def __init__(self, artifact_id: str) -> None:
           self.artifact_id = artifact_id

       @classmethod
       def from_config(cls, config):
           return cls(config["artifact_id"])

       def next_step(self, state, step, result):
           if step is None:
               request = {"artifact_id": self.artifact_id, "harness": {"name": "terminus-2"}}
               return Step("evaluate", request), {"scores": []}
           return Finish("the artifact has its score"), {"scores": [result["mean_score"]]}

- ``next_step`` raises ``StepRejectedError`` for a result that the procedure cannot go on from, such as an evaluation
  whose rollouts have no score. The procedure then pauses, and a retry runs the step again.

Call another recipe
~~~~~~~~~~~~~~~~~~~

Use ``reef.control.recipe.runs:RecipeRuns`` to run named programs on one trainer. Each call creates a run.
The same program can start directly or run inside another program. Only a run has a parent. The caller waits
for the result before it continues. All programs use the current scenario's samples, jobs and activation rule.

**Compare two training settings.** Start with a weight recipe in manual training mode. Keep its samples class
and jobs class. Set the top-level ``activation`` and the ``procedure`` in ``pipeline`` as shown here. Replace
``holdout``, the harness, sample IDs and backend parameters with ones your scenario supports.

.. code:: yaml

   activation:
     module: never
   pipeline:
     procedure:
       module: reef.control.recipe.runs:RecipeRuns
       config:
         revision: v1
         entrypoints: [research]
         kinds: [evaluate, train]
         live_training: true
         recipes:
           research:
             module: reef.control.recipe.research:AutoResearcher
             config:
               candidates: [small, large]
               target_score: 0.8
               evaluation:
                 task_names: [holdout]
                 harness: {name: terminus-2}
                 rollouts_per_task: 1
           small:
             module: reef.control.recipe.research:TrainAndScore
             config: {samples: [sample-1], parameters: {learning_rate: 0.00001}}
           large:
             module: reef.control.recipe.research:TrainAndScore
             config: {samples: [sample-1], parameters: {learning_rate: 0.00002}}

Training requires both ``train`` in ``kinds`` and ``live_training: true``. These jobs write checkpoints and
count samples as trained. The ``never`` activation rule keeps the served artifact in place. Use a separate
scenario if the comparison must leave the training history unchanged.

Send this body to ``POST /reef/scenarios/{scenario}/recipe/commands``. Replace ``M0`` with a starting artifact
ID from the scenario. Reuse ``request_id`` only when resending the same request. A resend returns the current
status without starting another run.

.. code:: json

   {"command": "run", "arguments": {"name": "research", "request_id": "study-1", "inputs": {"start": "M0"}}}

``AutoResearcher`` scores the starting artifact. It then calls each candidate in order with that same start and
evaluation. Each ``TrainAndScore`` trains once and scores the new artifact. Every requested rollout must have a
score. The comparison stops when the best score reaches the optional ``target_score`` or all candidates finish.
The first run returns the best artifact, its mean score and evaluation ID, and all results in order. Ties keep the
earlier entry. A null ``recipe`` in the result means the starting artifact won.

The procedure returns to ``waiting`` after the comparison. Its own state shows the latest ``runs``, each with
``run_id``, ``parent_run_id``, ``name``, ``status``, ``result`` and ``error``. A new start replaces that view.
A failed external step pauses the procedure for ``retry`` or ``stop``. An error in program code ends the active
runs as ``failed``. A new start needs a new request ID.

**Choose how to start.** One trainer runs one tree of calls at a time. A manual start while busy is refused.
``entrypoints`` lists the programs a command or trigger can start. It defaults to all names in ``recipes``.
Programs can call any configured name. To start automatically, set one ``trigger`` in the procedure config.

- ``{name: research, interval_seconds: 3600, inputs: {start: M0}}`` starts on the first idle poll and then
  at most once per hour. Missed intervals produce one start.
- ``{name: fit, new_samples: 32}`` starts a program named ``fit`` when 32 fresh training samples are available.
  Write that program to read the selected IDs from ``ctx.inputs["sample_ids"]``. The trigger waits while a job
  runs and tracks at most 10,000 offered sample IDs that still await training.

**Write a program.** Install a trusted subclass of ``RecipeProgram`` in the recipe host. Implement
``from_config`` and ``async def run(self, ctx)``. For example, this program calls a configured program twice,
starting the second call from the artifact returned by the first.

.. code:: python

   from reef.control.recipe import RecipeProgram

   class TwoRounds(RecipeProgram):
       @classmethod
       def from_config(cls, config):
           return cls()

       async def run(self, ctx):
           first = await ctx.run_recipe("fit", {"start": ctx.inputs["start"]})
           return await ctx.run_recipe("fit", {"start": first["artifact_id"]})

Use only JSON inputs and results. Await ``ctx.run_recipe(name, inputs)``, ``ctx.evaluate(request)``,
``ctx.process(request)`` or ``ctx.train(request)``. The last three take the step requests described above.
Reef reruns the program from its beginning and supplies recorded results at each await. Keep the code
deterministic. Do no I/O, clock reads or random sampling in the program. Change ``revision`` when you change
the program code. A changed config stops an unfinished run on restore. A replay that requests a different
action fails the active runs.

The entire tree shares ``kinds`` (default ``[evaluate, process]``), ``max_depth`` (8), ``max_runs`` (32)
and ``max_actions`` (128). Depth and run count include the first run. Actions include calls to other programs
and explicit retries. Keep replay state under 4 MiB. Return artifact IDs and scores instead of large data.

Rounds
~~~~~~

``reef.control.recipe.rounds:Rounds`` improves an artifact in rounds:

#. Round 0 scores the start artifact on the scoring tasks.
#. Each later round evaluates its artifact on the rollout tasks. The rollouts are the round's data.
#. The deployment's trajectory processor turns the rollouts into a trajectory set.
#. A training request trains a new artifact.
#. An evaluation scores the new artifact on the scoring tasks. The round improved when its score is more than
   ``min_improvement`` above the best score before it.

To let a person serve the best artifact, set ``activation.module`` to ``never``. The procedure's state holds each round
(its evaluations, its set, its training request and job, its new artifact, its score) and ``best``, the number of the
round with the highest score.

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
     - The name that a round gives its set is ``<set_prefix> round <number>``.
     - ``rounds``
   * - ``data_policy``
     - ``all_rounds`` trains each round from the start artifact on the sets of every round. ``this_round`` trains
       from the round's artifact on the round's set.
     - ``all_rounds``
   * - ``rollout_with``
     - The artifact of a round's rollouts: the ``best`` one so far, or the ``newest``.
     - ``best``
   * - ``parameters``
     - The ``parameters`` of each training request.
     - none
   * - ``max_concurrent_rollouts``
     - The limit of each evaluation.
     - the deployment's
   * - ``max_rounds``
     - The rounds after round 0, from 1 to 20.
     - 3
   * - ``patience``
     - The procedure finishes after this many rounds in a row without improvement.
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
Otherwise the procedure pauses: the rollouts without a score are failures of the infrastructure, not results.

**Rounds on one set of tasks.** Leave ``score`` out, and set ``rollout_with: newest``, to raise the score on the
rollout tasks themselves. The rollouts of a round then also score the artifact that made them, so a round has one
evaluation: round 1 makes its rollouts with the start artifact, which gives the score of round 0, and each later
round makes them with the artifact of the round before. The score of such rounds says nothing of other tasks.

A procedure that a client drives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``reef.control.recipe.directed:Directed`` lets a client, such as an agent, read each result and choose the next
step. Check ``pipeline.procedure`` in the scenario's entry of ``GET /reef/status``. When its ``status`` is
``waiting``, `give the recipe a command
<../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__.

- ``step`` takes ``kind`` and ``request`` as in the table above. Optionally give a ``note`` explaining the step.
- ``finish`` ends the procedure with a required ``reason``. Both ``note`` and ``reason`` take 1 to 4,000 characters.

The optional integer ``arguments.expected_step`` guards against a delayed or repeated ``step``. It must match the
waiting procedure's ``number``. Read the number again after ``restart``. It advances even though the step history
starts over.

For example, evaluate artifact ``a0`` on task ``add``. Replace the example IDs and task name with your own.

.. code:: json

   {"command": "step", "arguments": {"kind": "evaluate", "expected_step": 0,
     "request": {"artifact_id": "a0", "harness": {"name": "terminus-2"}, "task_names": ["add"]}}}

Check the status after each step. Once the procedure waits again, pass the evaluation's ``evaluation_id`` to
Reef's processor.

.. code:: json

   {"command": "step", "arguments": {"kind": "process", "expected_step": 1,
     "request": {"evaluation_id": "e1", "name": "add rollouts"}}}

If ``trajectory_count`` is positive, train on the returned ``set`` (here ``s1``). Then evaluate the new ``artifact_id``
if the job made one.

.. code:: json

   {"command": "step", "arguments": {"kind": "train", "expected_step": 2,
     "request": {"text": "Train on add", "session": "", "artifact_id": "", "sets": [{"name": "s1"}],
       "train_from": "a0"}}}

.. list-table::
   :header-rows: 1
   :widths: 26 58 16

   * - Config key
     - Meaning
     - Default
   * - ``max_steps``
     - Finish after this many steps, even if the last artifact has no score.
     - none
   * - ``max_iterations``
     - Take at most this many training steps. Finish when the last iteration ends.
     - none
   * - ``kinds``
     - The step kinds that a client can give.
     - all three
   * - ``max_concurrent_rollouts``
     - The highest limit of an evaluation step. A step that names no limit gets this one.
     - none

Set ``max_steps``, ``max_iterations`` or both to positive integers. Only ``max_steps`` bounds the total number of
steps. It is required if ``kinds`` excludes ``train``. A retry is another attempt at the same step. If a new
recipe lowers a limit to or below the number of completed steps or iterations, finish or restart the waiting run.

Each iteration has at most one training step. It ends when an evaluation of the new artifact returns a
non-null ``mean_score``, including zero. Scoring another artifact leaves the iteration open. Starting another
training step starts the next iteration, even if the previous artifact has no score. When ``kinds`` excludes
``evaluate``, the training step ends the iteration.

``Directed`` counts a rejected candidate or a skipped job as a completed training step. Either ends the
iteration immediately. A failed step or a cancelled training request pauses the procedure. A command refused
before the step starts leaves the procedure waiting. For example, if an evaluation request lacks both
``harness`` and ``model``, correct it and send it again.

The procedure's ``steps`` history gives each step's ``iteration`` (from 1), ``note``, request and result summary.
It replaces ``task_names`` with ``task_count``. Read the full evaluation or job by the ID in the result.

A paused procedure
~~~~~~~~~~~~~~~~~~

Reef stores the procedure's state and its current step with the scenario. After a restart of control, the procedure
goes on with the same step, and Reef does the step's work once.

In the scenario's entry of ``GET /reef/status``, read ``pipeline.procedure`` or, for a composite,
``components.<name>.pipeline.procedure``. It holds the ``status`` (``running``, ``waiting``, ``paused``, ``finished``
or ``stopped``), the ``reason`` when it does not run, the current ``step``, its ``number`` and the procedure's state.

A step that fails pauses the procedure, with the failure as the reason. A paused procedure takes no step until a
client gives the recipe a command (`Give the recipe a command
<../../reference/http-api-scenarios.rst#give-the-recipe-a-command>`__):

- ``retry`` runs the step again, as a new attempt: Reef starts a new evaluation, run or training request.
- ``stop`` ends the procedure, including all active calls. Cancel jobs that already started separately.
- For ``RecipeRuns``, ``restart`` makes a stopped procedure wait for a new run. It keeps the last run and the
  trigger cursor. An automatic trigger can start work on the next poll.
- For other procedures, ``restart`` starts the procedure again from its first step, with no state, when no step runs: after a new recipe
  changed the procedure or its config, or to run it once more. Reef gives the new steps new call IDs, so it does
  their work again.
