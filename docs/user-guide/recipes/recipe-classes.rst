Recipe classes
==============

A training recipe selects the classes that turn feedback into jobs and decide which versions to accept.
Use this reference to find the method you need to implement. For a complete example, `write a recipe
<../../developer-guide/write-a-recipe.rst>`__. For the values these methods exchange, see
`Python protocols <../../reference/python-protocols.rst>`__.

.. list-table::
   :header-rows: 1

   * - Attribute
     - What you supply
     - What Reef does with it
   * - `report <#report>`__
     - A ``Report`` subclass
     - Checks the fields of each incoming report
   * - `samples <#samples>`__
     - A samples class such as ``ReportSamples``
     - Converts records into examples or skips them
   * - `jobs <#jobs>`__
     - A ``Jobs`` subclass
     - Orders the samples for one job
   * - `algorithm <#algorithm>`__
     - An algorithm name or class reference
     - Runs the selected algorithm on the training backend
   * - `evaluation <#evaluation>`__
     - An ``Evaluation`` subclass
     - Decides whether to accept a candidate version

To run a sequence of jobs, `choose a recipe program <#run-a-recipe>`__.

Report
------

Import ``Report`` and ``ReportValidationError`` from ``reef.protocol.reports``.
Define a frozen dataclass and optionally override ``validate(self)`` for checks across fields.

- The field ``score`` is the body's top-level ``score``. Every other field is ``metadata.<field>``.
- A field has the type ``float``, ``int``, ``str``, ``bool`` or ``Mapping[str, str]``, optionally ``| None``. A
  ``float`` takes any JSON number. An ``int`` takes a number with an integral value. Neither takes a boolean.
- A field without a default is required. ``null`` passes only for a ``| None`` field.
- ``validate()`` raises ``ReportValidationError`` for a rule between fields.

Reef returns HTTP 400 for an invalid field. A supplied score must be finite.
The report's ``references`` must identify stored calls.
See `a working report <../../reference/python-protocols.rst#reports>`__.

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

Return a ``TrajectorySample`` for an existing run or a ``TaskSample`` for a task to run.
See `sample fields and return types <../../reference/python-protocols.rst#samples>`__.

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

Use ``JobData`` from ``reef.protocol.training``. See `training inputs <../../reference/python-protocols.rst#training>`__
for the optional request, sample kinds and grouping rules.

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
- ``opsd`` on Slime: on-policy self-distillation of scored attempts (`arXiv:2601.18734 <https://arxiv.org/abs/2601.18734>`__).
  A sample whose teacher request (``extra.reef.teacher``) holds a hint distils the model that reads the hint. A
  sample without a teacher request distils the weights of the start, with the weight ``anchor-weight``, when its
  score is ``success-reward-threshold`` or more, and has no target below it. The algorithm writes no hint: the
  samples come with it.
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

Import ``Evaluation`` and ``VersionScores`` from ``reef.protocol.evaluation``.
See `a rule you can run locally <../../reference/python-protocols.rst#evaluation>`__.

.. code:: text

   class Evaluation:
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

Read the following fields on ``VersionScores`` when you implement ``accepts``.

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

Run a recipe
------------

Use a `recipe program <recipe-programs.rst>`__ to decide which jobs to run and how to use their results.

- .. _what-a-call-can-do:

  `Choose an operation <recipe-programs.rst#what-a-call-can-do>`__ to train, evaluate or call another recipe.
- .. _a-named-weight-recipe:

  `Run a weight recipe <recipe-programs.rst#a-named-weight-recipe>`__ on a set or benchmark.
- .. _compare-two-updates-on-held-out-tasks:

  `Compare two updates <recipe-programs.rst#compare-two-updates-on-held-out-tasks>`__ on held-out tasks.
- .. _call-another-recipe:

  `Try several recipes <recipe-programs.rst#call-another-recipe>`__ from the same artifact.
- .. _combine-built-in-recipes:

  `Chain a fixed list of steps <recipe-programs.rst#combine-built-in-recipes>`__ with ``Sequence``.
- .. _rounds:

  `Repeat training and evaluation <recipe-programs.rst#rounds>`__ with ``Rounds``.
- .. _directed:

  `Let a client choose each step <recipe-programs.rst#directed>`__ with ``Directed``.
- .. _save-progress-between-steps:

  `Save a summary <recipe-programs.rst#save-progress-between-steps>`__ with ``Checkpoint``.
- .. _run-independent-steps-together:

  `Run independent steps together <recipe-programs.rst#run-independent-steps-together>`__.
- .. _recover-a-run:

  `Resume a run <recipe-programs.rst#recover-a-run>`__ after a failure.
