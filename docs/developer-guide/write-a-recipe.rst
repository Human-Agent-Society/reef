Write a recipe
==============

A recipe tells Reef how to learn from your agent's runs. This page writes a whole recipe, ``minimal``, tests it in
memory and mounts it on a scenario. Copy it to start your own.

- **You will:** write the classes of a recipe, test them without a server or a GPU, and mount the recipe.
- **You need:** a Reef source checkout with its development environment
  (`Development <../contributing/development.rst>`__). To mount the recipe: a running deployment that trains
  weights (`Use Reef <../user-guide/use-reef.rst>`__).

``minimal`` (`recipes/minimal/ <../../recipes/minimal/recipe.py>`__) fine-tunes the model on each agent run that
passes your check. Each section below adds one class, in the same order: when Reef calls the class, what it gets,
what it returns, and the code. The full contract of each class is in
`Recipe classes <../user-guide/recipes/recipe-classes.rst>`__.

Where to import extension types
-------------------------------

``reef.protocol`` ships with ``reef-infra``. Its modules load with the Python standard library alone.
Use the same types in a local test and in the code that Reef runs.

- For an async recipe, import ``call`` from ``reef.protocol.recipe``. For a configured recipe class
  such as ``minimal``, subclass ``WeightTrainingRecipe`` from ``reef.control.recipe``.
- Define feedback with ``reef.protocol.reports.Report``. For an agent that sends feedback over HTTP,
  use the standalone ``reef_client`` package described in `Connect an agent <../user-guide/connect-an-agent.rst>`__.
- Return samples from ``reef.protocol.samples`` and job inputs from ``reef.protocol.training.job_data``.
  A backend that runs these jobs implements ``reef.train.component.TrainingComponent`` and reports
  ``JobStatus`` and ``SavedCheckpoint`` from ``reef.protocol.training.jobs``.
- Write an acceptance rule with ``reef.protocol.evaluation.selection.Evaluation``.
  An engine integration implements ``reef.protocol.inference.InferenceBackend`` and loads
  ``WeightFiles`` from ``reef.protocol.weights``.

How Reef runs a recipe
----------------------

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The parts of a recipe at their steps of the loop. Control parses each report with the class report. The samples service calls make_sample of the class samples. A jobs class may arrange the samples of a job. The training service trains the job with the algorithm that the recipe names, such as objective sft: a built-in of the training backend. If the evaluation class reads scores, the evaluation service scores the new version on tasks. Control calls accepts of the class evaluation, which decides whether the new version serves.

Your harness calls the model through Reef, and Reef stores each call. When a run ends, your harness reports how
good the run was. Control receives the report and puts the next piece of work in a queue. The samples, training and
evaluation services each take work from their queue, do it, and give the result back to control. Control and these
services are four of the seven services of a deployment (`Services <../reference/services.rst>`__).

A mounted training recipe names four parts for this loop. These are the report, the samples, the algorithm and the
evaluation. You usually write two of them, the report and the samples. The algorithm is usually a built-in of the
training backend, which the recipe names by its name, such as ``sft``, and the evaluation is a class that Reef has.
One more class, ``jobs``, belongs to the samples: it builds the data of one job, and its default takes the samples as
they come.

Control mounts the recipe on the scenario and stores it. Control reads the records and groups them, and sends the
samples service the records of each group with the samples class that the recipe names. The samples service makes
the samples with that class, and loads no recipe. The training service does not load the recipe either: each job
gives it only the algorithm's name. The
evaluation service does not load the recipe either. When the evaluation class reads scores, control queues an
evaluation of the new version, the evaluation service runs the tasks and scores them, and control then asks the class.

.. code:: text

   # control, for each POST /reef/report
   report = recipe.report.from_dict(body)                # the report: check what the client sent

   # samples service, for each stored report
   sample = recipe.samples.make_sample(context)          # the samples: turn a report into training data

   # control, when enough samples wait
   data = recipe.jobs.make_job_data(samples, data_id)    # the jobs: one job of the samples; the default takes them as they come

   # control, for each job
   start_job(data, objective=recipe.algorithm)           # the algorithm: only its name, such as "sft"

   # training service, for each job
   algorithm = backend.algorithm(job.objective)          # a built-in of the training backend
   signal = algorithm.prepare_job(data, state)           # how the job trains; state is what the job before returned
   checkpoint = backend.train(data, signal)

   # evaluation service, for each new version, only when the evaluation class reads scores
   scores = run_and_score(tasks, version)

   # control, for each new version: when training publishes it, or when its evaluation finishes
   if recipe.evaluation.accepts(scores):                 # the evaluation: whether the version serves
       serve(version)

The last step is simplified. Which method control calls at each moment depends on the kind of class:
`When control asks <../user-guide/recipes/recipe-classes.rst#when-control-asks>`__.

The recipe class names one class for each step. This is the whole recipe class of ``minimal``
(`recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   from __future__ import annotations

   from dataclasses import dataclass

   from recipes.minimal.report import RunReport
   from recipes.minimal.samples import PassedRuns
   from reef.control.recipe import WeightTrainingRecipe
   from reef.evaluation.activation import AlwaysActivate


   @dataclass(frozen=True, kw_only=True)
   class MinimalRecipe(WeightTrainingRecipe):
       """Fine-tune the served model on each agent run that passes the client's check.

       Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
       Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. A client reports every run with
       the score of its check (``RunReport``). Each run that scores at least ``min_score`` becomes one trajectory sample
       (``PassedRuns``), and each job trains the built-in ``sft`` algorithm on its samples.
       """

       name: str = "minimal"

       # control: what a report holds. Control refuses a report that this type does not parse.
       report = RunReport
       # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
       samples = PassedRuns
       # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
       algorithm = "sft"
       # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
       evaluation = AlwaysActivate

``minimal`` writes two classes, ``RunReport`` and ``PassedRuns``. It names the built-in ``sft`` algorithm and
``AlwaysActivate``, and it keeps the default ``jobs`` class of a weight recipe, ``DistillJobData``. Despite its
name, that class distils nothing: it takes the samples as they come. The recipe class is a frozen, keyword-only dataclass.
It subclasses ``WeightTrainingRecipe`` because it trains model weights. A recipe that evolves a harness subclasses
``HarnessEvolutionRecipe`` (`A recipe that evolves a harness`_).

The report
----------

When a run ends, your harness sends a report to ``POST /reef/report``. Control parses the report with your report
class before it stores the report.

The class is a frozen dataclass that subclasses ``Report``. Each field is one field of the report. The field
``score`` comes from the body's ``score``, and every other field comes from ``metadata.<field>``. A field without a
default is required.

``minimal`` needs one thing from the client: the score that your check gave the run
(`report.py <../../recipes/minimal/report.py>`__):

.. code:: python

   from __future__ import annotations

   from dataclasses import dataclass

   from reef.protocol.reports import Report


   @dataclass(frozen=True)
   class RunReport(Report):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

A report without a score now gets 400 with the message ``score is required``. A report also names the receipts of
the model calls that it is about, in ``references``. Reef reads them itself, so the class has no field for them. The
allowed field types, and rules between fields, are in `Recipe classes <../user-guide/recipes/recipe-classes.rst#report>`__.

The samples
-----------

After control stores a report, the samples service calls ``make_sample(context)`` of your samples class once for
that report. ``context`` holds the report and the model calls of the runs that it is about:

- ``context.parsed_report`` is the report, parsed with your report class. ``context.score`` is its score.
- ``context.inferences`` holds every model call of those runs, oldest first. In each call, ``payload["messages"]``
  is the request and ``payload["response"]`` is the model's answer, in the form of the API that the client called
  (Chat Completions, Responses or Messages).
- ``context.ends`` holds the last call of each run. For a run of several calls, its request holds the whole run.
- To read the text of a reply, use ``recorded_response(call.payload)`` from ``reef.samples.samples``: on Slime and
  Tinker, Reef records the reply in one form, whatever API the client called. A rule on the replies of a run reads
  every call, such as ``max(len(recorded_response(call.payload)) for call in context.inferences)``.

The other members of ``context`` are in `Recipe classes <../user-guide/recipes/recipe-classes.rst#samples>`__.

``make_sample`` returns one ``Sample``: one piece of training data. For a report that should not train, it returns
``SkippedReport(reason)``. The base class ``ReportSamples`` already returns a useful sample: the run's calls as one
trajectory, in which each reply of the model is a step that trains. So ``minimal`` only decides which runs train
(`samples.py <../../recipes/minimal/samples.py>`__):

.. code:: python

   from __future__ import annotations

   from dataclasses import dataclass

   from reef.core.config import config_option
   from reef.core.plugins import PluginSettings
   from reef.protocol.samples import Sample
   from reef.samples import ReportContext, ReportSamples, SkippedReport


   @dataclass(frozen=True)
   class PassedRunsSettings(PluginSettings):
       """The settings of ``PassedRuns``, which a deployment sets under ``recipe.samples``."""

       min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


   class PassedRuns(ReportSamples):
       """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
       in the run. A run with a lower score trains nothing."""

       settings_type = PassedRunsSettings
       settings: PassedRunsSettings

       def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
           if context.score is None or context.score < self.settings.min_score:
               return SkippedReport(f"the score {context.score} is below min_score {self.settings.min_score}")
           # The default sample: the run's calls as one trajectory, in which each reply of the model is a trained step.
           return super().make_sample(context)

A run below ``min_score`` trains nothing, and every other run becomes one trajectory.

To give a class a setting:

#. Declare a frozen dataclass that subclasses the settings of the base class: ``PluginSettings`` for a samples
   class, ``JobsSettings`` (``from reef.train.jobs import JobsSettings``) for a jobs class. ``JobsSettings``
   holds ``job-samples`` and ``buffer-size``: a jobs class whose settings subclass only ``PluginSettings`` fails on
   ``recipe.jobs.job-samples`` as an unknown field.
#. Give each field a default and a help text with ``config_option(default, help=...)``.
#. Name the dataclass in the class attribute ``settings_type``. The class reads the values in ``self.settings``.

The recipe file sets ``min_score`` as ``recipe.samples.min-score`` (`Run the recipe`_). ``make_sample`` must not
call the network or a model. A class that needs a model judge, groups of reports, or samples without a report uses
another base class (`Recipe classes <../user-guide/recipes/recipe-classes.rst#samples>`__).

The job
-------

The samples wait in the sample store. When enough samples wait, control makes one training job of them. The recipe
file sets how many: ``recipe.jobs.job-samples``. By default the job takes the samples as they come, so ``minimal``
writes nothing for this step.

The job's data is a ``JobData``: an ID, ``data_id``, and the samples that the job trains, in order. Control gives
each job its ID. A job that control starts when enough samples wait has the ID ``<scenario>:data:<number>``, where
the number counts the jobs of the scenario. A job that a training request starts has the ID
``<scenario>:request:<request id>``. The training service and the job's records use this ID.

A recipe that must arrange the samples of a job names a jobs class in the attribute ``jobs``: a subclass of ``Jobs``
(``from reef.train.jobs import Jobs``). Name the class after the data that it makes, such as TTT-Discover's
``TTTDJobData``. Its ``make_job_data(samples, data_id)`` gets the waiting samples, oldest first, and the ID that
control chose. It returns a ``JobData`` with that same ID and the samples in the order to train them. For example,
TTT-Discover arranges one step as groups of rollouts (`jobs.py <../../recipes/tttd/jobs.py>`__). A harness method
that reads a fixed number of runs in each job, such as GEPA's minibatch, names the number with
``HarnessAlgorithm.job_samples``, and the harness recipe gives it to its jobs class.

The algorithm
-------------

The training service trains each job with the algorithm that the recipe names. An algorithm has two parts:

- ``prepare_job(data, state)`` runs once for each job, before the training. It gets all the samples of the job and
  ``state``, what ``prepare_job`` of the job before returned (empty for the first job). It returns a
  ``TrainingSignal``: whether the job trains, the next state, and optionally one advantage for each trajectory, in
  the order of the job's data.
- The loss runs at each optimizer step, on the training backend, where the model is.

A job names its algorithm in its ``objective`` parameter: a built-in name such as ``sft``, or a reference
``package.module:Class``. Control sets it from the recipe's ``algorithm``.

``minimal`` names ``"sft"``, an algorithm that Reef has. On Slime, the name selects the class ``SftAlgorithm``
(`sft.py <../../reef/train/slime_backend/objectives/sft.py>`__; it subclasses ``SlimeAlgorithm`` of
``reef.train.slime_backend.objectives.base``). This is the start of the class. It also overrides
``shape_sample_row``, which gives the reward 0 to a trajectory that records no reward:

.. code:: python

   class SftAlgorithm(SlimeAlgorithm):
       """Train each response token that the loss mask selects, with the same weight. Rollout log probs are not necessary."""

       name = "sft"
       loss_type = "sft_loss"
       advantages = "forbidden"
       # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
       supports_multiple_epochs = True
       forbidden_advantages_message = (
           "sft ignores advantages: Slime's sft_loss trains each response token with the same weight. "
           "It would silently discard the advantages of the payload. For a reward-weighted objective, "
           "use a loss family that reads advantages."
       )

       def validate_specific_args(self, args: Namespace, source: str) -> None:
           return None

- ``name`` is the name that a recipe writes in ``algorithm``.
- ``loss_type`` selects Slime's own ``sft_loss``: the cross-entropy on each token of the model's replies.
- ``advantages = "forbidden"`` fails a job whose ``prepare_job`` returns advantages, because this loss would ignore
  them. The class keeps the default ``prepare_job``, so every job trains.
- ``validate_specific_args`` is required on Slime. It checks the backend's arguments, and here it accepts all.

On Tinker, the same name selects a cross-entropy loss of Tinker. Most recipes start with ``"sft"``.

A loss of its own is an algorithm class for a training backend. Reef's built-in ``sdft`` algorithm is such a class: it
subclasses ``DistillAlgorithm`` of ``reef.train.slime_backend.objectives.distill``, which holds the rest of the Slime
contract. It keeps the default ``prepare_job`` and names two functions that run on the GPU workers
(`sdft/algorithm.py <../../reef/train/slime_backend/objectives/sdft/algorithm.py>`__):

.. code:: python

   class SdftAlgorithm(DistillAlgorithm):
       """The ``sdft`` algorithm: a per-token divergence between the model and its self-teacher.

       Values: the attributes of ``DistillAlgorithm``; ``name`` is ``sdft`` and the settings are ``SdftSettings``.
       ``before_train`` and ``loss`` name the two functions of ``worker.py``. A job trains its data once: the teacher
       is the policy at the start of the job, so a second pass over the data would distil a teacher that the first
       pass already moved away from.
       Purpose: a job's ``objective`` parameter ``sdft`` selects it (``BUILTIN_ALGORITHMS``). Each worker imports the
       two functions when it starts.
       """

       name = "sdft"
       settings_type = SdftSettings
       # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
       before_train = "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train"
       # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
       loss = "reef.train.slime_backend.objectives.sdft.worker:sdft_loss"

A new loss is a new algorithm, and it belongs to the training backend, not to the recipe: add it to the backend as a
built-in, and name it in the recipe by its name. A Tinker algorithm gives its loss in another form, so a built-in that
both backends hold, such as ``tttd``, has one class on each. `Write an algorithm <write-an-algorithm.rst>`__ explains
both forms and how to test an algorithm. `Evolve a model <../user-guide/evolve-your-model.rst>`__ writes the SDFT loss
in full.

The evaluation
--------------

Each job makes a new version of the model. The recipe's ``evaluation`` class decides whether the version serves,
unless a rule replaces it (`Who decides`_). It subclasses ``Evaluation`` (``from reef.protocol.evaluation.selection import Evaluation, VersionScores``) and has two members:

- ``sides``: which scores the decision reads. ``()`` reads none, and ``("candidate",)``, the default, reads the
  scores of the new version.
- ``accepts(scores)``: True when the version serves. It decides from ``scores`` alone.

``sides`` sets when control calls ``accepts``: with ``()``, when a training step publishes the version, with empty
scores; with ``("candidate",)``, when an evaluation of the version finishes, with its scores. `When control asks
<../user-guide/recipes/recipe-classes.rst#when-control-asks>`__ gives both cases, and those of an activation rule.

The evaluation of a new version runs the tasks of the scenario's ``eval`` split
(`HTTP API: evaluation <../reference/http-api-evaluation.rst>`__). Import them first:
`upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ with
an ``eval`` assignment.

The scenario's ``artifact_evaluation`` setting sets how to run the tasks: the agent, the runs of each task, and
optionally a subset of the tasks. Without it, no evaluation runs, and a class that reads scores never lets a version
serve. Only a runtime that answers from any version can evaluate one, such as Tinker: on Slime with SGLang, Reef
refuses ``artifact_evaluation``, so a Slime recipe uses a class that reads no scores, or the activation rule
``never``. Set it on the scenario, for example with Terminus 2 as the agent and two runs of each task:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"artifact_evaluation": {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2}}' \
     http://127.0.0.1:8900/reef/scenarios/demo/update

The keys of ``artifact_evaluation`` are those of an evaluation request without ``artifact_id``
(`POST .../evaluations <../reference/http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__).

``minimal`` uses ``AlwaysActivate``, an activation rule that reads no scores, so each new version serves at once. A recipe that wants a minimum quality reads the scores of the new version. This class accepts a version whose
mean score is at least a half (`test_evaluation.py <../../tests/recipes/minimal/test_evaluation.py>`__):

.. code:: python

   class PassingVersions(Evaluation):
       """Accept a new version when its mean score on the evaluation tasks is at least a half."""

       # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
       sides = ("candidate",)

       def accepts(self, scores: VersionScores) -> bool:
           return scores.mean_score is not None and scores.mean_score >= 0.5

A version that is not accepted is stored, and does not serve. A weight recipe cannot compare the new version with
the current one: Reef scores only the new version, and a weight recipe whose class names the side ``current`` fails
when Python defines the class (``TypeError``).

Who decides
~~~~~~~~~~~

For a weight recipe, the recipe class's ``evaluation`` decides, unless a rule replaces it:

#. A scenario's ``activation`` setting, a built-in rule (`Scenario updates
   <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__), replaces everything below it.
#. Else the recipe file's ``activation`` section, a rule with its config
   (`The activation section <../user-guide/recipes/recipe-file.rst#the-activation-section>`__), replaces the class.
#. Else the recipe class's ``evaluation`` decides.

An `activation rule <../reference/glossary.rst#activation-rule>`__ (``ActivationRule``) subclasses ``Evaluation``
and can take a config. Reef has three: ``always`` (``AlwaysActivate``), ``never`` (``NeverActivate``) and
``evaluated`` (``EvaluatedActivation``). The recipe class builds its ``evaluation`` without config, so it can name
``AlwaysActivate`` or ``NeverActivate``, but not ``EvaluatedActivation``: that rule needs ``min_mean_score``, and the
recipe fails to load. Name ``evaluated`` in the recipe file's ``activation`` section instead.

For your recipe's own decision, write an ``Evaluation``: ``sides`` and ``accepts``. Write an ``ActivationRule`` only
for a rule that recipe files name with a config (`Activation rule <production-interfaces.rst#activation-rule>`__).
Control asks a rule with ``activates`` and ``activates_evaluated``, not with ``accepts``
(`When control asks <../user-guide/recipes/recipe-classes.rst#when-control-asks>`__). The other classes that Reef has are in
`Recipe classes <../user-guide/recipes/recipe-classes.rst#evaluation>`__.

Start your own recipe
---------------------

Start from a copy of ``minimal`` in your Reef checkout, and change one class at a time. Run these steps from the
root of the checkout, with the name of your recipe, a Python identifier such as ``strict``, in place of ``<name>``.

.. container:: steps

   #. Copy the recipe, and the test template of `Write the test`_:

      .. code:: bash

         cp -R recipes/minimal recipes/<name>
         mkdir -p tests/recipes/<name>
         touch tests/recipes/<name>/__init__.py
         cp tests/recipes/minimal/test_recipe.py tests/recipes/<name>/

   #. Change each ``recipes.minimal`` and ``recipes/minimal`` to your package. The copy still imports
      ``recipes.minimal``: until you change it, Python runs the classes of ``minimal``, not yours, and the test still
      passes. The command changes the imports of ``__init__.py`` and ``recipe.py``, the ``implementation`` of
      ``examples/slime/recipe.yaml``, ``examples/tinker/recipe.yaml`` and ``examples/tinker/recipe-manual.yaml``,
      and the paths in comments:

      .. code:: bash

         grep -rlE --exclude-dir=__pycache__ 'recipes[./]minimal' recipes/<name> |
           xargs perl -pi -e 's{recipes([./])minimal}{recipes$1<name>}g'

   #. Rename the rest by hand:

      - The class ``MinimalRecipe`` in ``recipe.py``, ``__init__.py`` and each ``implementation`` value in the YAML files.
      - ``name: str = "minimal"`` in ``recipe.py``: the name of your recipe.
      - ``"minimal"`` in ``EXAMPLE`` of ``tests/recipes/<name>/test_recipe.py``, so that the test reads your recipe
        files.
      - ``REEF_MINIMAL_STATE_DIR`` in the two ``serve.yaml`` files and in the test, and the word "minimal" in the
        docstrings.

      This command must then print nothing. It skips ``README.md``, which you rewrite in the last step:

      .. code:: bash

         grep -rn --exclude-dir=__pycache__ --exclude=README.md -e MinimalRecipe -e '"minimal"' \
           -e 'recipes[./]minimal' recipes/<name> tests/recipes/<name>

   #. Change your classes, one at a time. After each change, change the runs and the assertions of the test to
      match it, and run the test (`Write the test`_).

   #. Write ``recipes/<name>/README.md`` for your recipe (template: `recipes/AGENTS.md <../../recipes/AGENTS.md>`__).
      Add the two deployment files of ``examples/`` to the expected set of
      ``test_user_facing_example_deployments_are_discovered`` in
      `test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__.

The last test finds every YAML file with a ``reef:`` section under ``recipes/`` and ``tutorials/``, and fails when
the set differs. It then loads each one with its recipe file. The module skips where ``torch`` is not installed, and
CI installs it: a file that you leave out passes on a machine without torch and fails in CI.

The files of a recipe package:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class
     report.py            the report class
     samples.py           the samples class and its settings
     jobs.py              a jobs class, when the recipe arranges a job
     evaluation.py        the evaluation class
     examples/            serve.yaml (the deployment), recipe.yaml (the recipe file), and optionally run.sh or a client script
   tests/recipes/<name>/  the recipe's tests

Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required. A beta recipe goes in ``recipes/beta/<name>/``.
The package holds no algorithm: the algorithm that the recipe names is a built-in of the training backend, in
``reef/train/<backend>/`` (`Write an algorithm <write-an-algorithm.rst>`__).

Where the package can be
~~~~~~~~~~~~~~~~~~~~~~~~

Python imports only one package named ``recipes``: the first that it finds on the import path. In a Reef checkout,
that is the cookbook of the checkout, so:

- **Inside the checkout**, put the recipe in ``recipes/<name>/``. ``reef serve`` and
  ``OfflinePipeline.from_deployment`` find the cookbook from the deployment file: the nearest directory above it
  with a ``pyproject.toml`` and a ``recipes/__init__.py``.
- **Outside the checkout**, give the recipe its own top-level package, such as ``my_recipes/<name>/``, and name it
  as ``my_recipes.<name>.recipe:MyRecipe``. Install the package, or put its parent directory on ``PYTHONPATH``. Do
  not name it ``recipes``: when the cookbook of a checkout comes first on the import path, such as when you run
  from the checkout, ``recipes.<name>`` fails with ``No module named``.

`Choose the implementation <../user-guide/recipes/recipe-file.rst#choose-the-implementation>`__ gives the rule.

Write the test
--------------

Test the classes before you mount the recipe. ``reef.testing.OfflinePipeline`` runs a recipe in memory, with no
server, no GPU and no model:

- ``OfflinePipeline.from_deployment(serve, recipe)`` loads a deployment file and a recipe file, as ``reef serve``
  and ``reef scenario mount`` load them. ``OfflinePipeline(recipe, backend="slime")`` takes a recipe object instead.
- ``call(messages, reply)`` stores one model call and returns its receipt.
- ``report(references, score=..., metadata=...)`` checks and stores one report. It raises
  ``ReportValidationError`` where control answers 400.
- ``samples()`` returns the samples that the next job takes, oldest first. These are the first samples that wait,
  at most ``recipe.jobs.buffer-size`` of them, which is ``job-samples`` by default.
- ``next_job()`` returns the next job, or None while fewer than ``job-samples`` samples wait.
- ``prepare(job)`` returns the result of the algorithm's ``prepare_job`` for that job.

``samples()`` stops at the size of a job, so the number of samples alone does not test your samples class. Five
runs that all pass also give four. Check which runs became samples, as this test of ``minimal`` does. It sends five
runs, the first of which fails, and checks that the job holds the four runs that pass. A samples class that trained
every run would fail it. Your copy is ``tests/recipes/<name>/test_recipe.py`` (`Start your own recipe`_):

.. code:: python

   """The minimal recipe in memory, with the public test tool ``reef.testing.OfflinePipeline``."""

   from pathlib import Path

   import pytest

   from reef.protocol.reports import ReportValidationError
   from reef.testing import OfflinePipeline

   EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples" / "tinker"


   @pytest.fixture
   def pipeline(monkeypatch, tmp_path):
       # The variables that serve.yaml reads. Nothing starts, so the values are placeholders.
       monkeypatch.setenv("REEF_TOKEN", "test-token")
       monkeypatch.setenv("TINKER_API_KEY", "test-key")
       monkeypatch.setenv("REEF_MINIMAL_STATE_DIR", str(tmp_path))
       return OfflinePipeline.from_deployment(EXAMPLE / "serve.yaml", EXAMPLE / "recipe.yaml")


   @pytest.mark.unit
   def test_only_the_runs_that_pass_train(pipeline):
       # Five runs. The first one fails its check, and the other four pass.
       questions = [f"What is {run} + 2?" for run in range(5)]
       for run, question in enumerate(questions):
           receipt = pipeline.call([{"role": "user", "content": question}], str(run + 2))
           pipeline.report([receipt], score=0.0 if run == 0 else 1.0)

       # The next job takes the first four samples (job-samples: 4). The run that failed made no sample, so they are
       # the four runs that passed. A samples class that trained every run would give the first four runs.
       trained = [sample.trajectory["steps"][0]["message"] for sample in pipeline.samples()]
       assert trained == questions[1:]
       job = pipeline.next_job()
       assert job is not None and len(job.data.samples) == 4
       # The job trains the built-in sft algorithm, and no samples wait after it.
       assert job.parameters == {"objective": "sft"}
       assert pipeline.prepare(job).action == "train"
       assert pipeline.next_job() is None

       # Control refuses a report without a score, as RunReport requires one.
       with pytest.raises(ReportValidationError, match="score is required"):
           pipeline.report([receipt])

A sample of ``minimal`` is a trajectory: its first step is the run's first message, so ``trained`` holds the
question of each run that became a sample. For your own rule, put a run that the rule refuses before the runs that
it accepts, and check the list. Test the boundary values too, such as a score just under and just at your minimum,
and a run of several calls if your rule reads more than one.

``OfflinePipeline`` never asks the evaluation class. Test it on its own: build the ``VersionScores`` that Reef
gives it, and call ``accepts`` (`test_evaluation.py <../../tests/recipes/minimal/test_evaluation.py>`__):

.. code:: python

   @pytest.mark.unit
   def test_a_version_serves_when_its_mean_score_is_at_least_a_half():
       # Two evaluation tasks with two runs each: the scores are given task by task.
       tasks = ["add", "subtract"]
       three_of_four = [RolloutScore.scored(value) for value in (1.0, 0.0, 1.0, 1.0)]
       one_of_four = [RolloutScore.scored(value) for value in (0.0, 0.0, 1.0, 0.0)]
       assert PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, three_of_four)))
       assert not PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, one_of_four)))
       # A run that the sandbox could not run has no score. When no run has a score, the mean is None.
       no_run = [RolloutScore.failed()] * 4
       assert not PassingVersions().accepts(VersionScores(candidate=RolloutScores.by_task(tasks, no_run)))

The test imports ``RolloutScore`` from ``reef.protocol.evaluation``, ``RolloutScores`` from
``reef.protocol.evaluation.scores`` and both ``Evaluation`` and ``VersionScores`` from
``reef.protocol.evaluation.selection``. Run the tests from the root of the checkout:

.. code:: bash

   python -m pytest tests/recipes/<name> -q

Keep the tests under ``tests/`` of the checkout. pytest then reads the settings of the checkout's
``pyproject.toml``, which declare the ``unit`` mark and set ``--import-mode=importlib``. A test outside the checkout
runs without them, and pytest warns that ``unit`` is an unknown mark.

The test reads the deployment file of the Tinker example, so it needs no GPU and no Tinker account. Its jobs are for
the Tinker backend. A recipe whose algorithm is a class reads a deployment file of the backend that the class
subclasses (`Write an algorithm <write-an-algorithm.rst#test-it>`__).

Run the recipe
--------------

A scenario runs a recipe when you mount a recipe file on it. The recipe file (``recipe.yaml``) names the recipe
class and sets the settings of its classes (`recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     config:
       job-parameters:
         # Slime's training hyperparameters of each job; the deployment file sets the rest of Slime's flags.
         options:
           num-rollout: 100000000
           rollout-batch-size: 4
           global-batch-size: 4
           n-samples-per-prompt: 1
           rollout-max-response-len: 256
           optimizer: adam
           lr: 1e-5
           lr-decay-style: constant
           weight-decay: 0.0
           clip-grad: 1.0
           # The sft loss reads no advantages: Slime's advantage pass stays off.
           disable-compute-advantages-and-returns: true
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step of global-batch-size above.
       job-samples: 4

- ``recipe.samples`` fills the settings of the samples class: ``min-score`` becomes ``min_score`` of
  ``PassedRunsSettings``. The recipe file writes keys with hyphens.
- ``recipe.config.job-parameters`` holds the parameters of each job. On Slime, its ``options`` are the job's
  training hyperparameters (`Set Slime's options <../reference/configuration-training.rst#set-slime-s-options>`__).
- ``recipe.jobs.job-samples`` is the number of samples of one job. On Slime, one job is one optimizer step here, so
  ``global-batch-size`` is the same number.

`The recipe file <../user-guide/recipes/recipe-file.rst>`__ lists every section. Mount the file on a scenario of a
running deployment:

.. code:: bash

   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

Reef checks the recipe and answers 400 for a recipe that fails a check, such as an algorithm that the training
backend cannot run. After a mount, the command prints the recipe that the scenario now runs:

.. code:: text

   {
     "scenario": "demo",
     "recipe": {
       "implementation": "recipes.minimal.recipe:MinimalRecipe",
       "config": {
         "job-parameters": {
           "options": {
             "num-rollout": 100000000,
             "rollout-batch-size": 4,
             "global-batch-size": 4,
             "n-samples-per-prompt": 1,
             "rollout-max-response-len": 256,
             "optimizer": "adam",
             "lr": "1e-5",
             "lr-decay-style": "constant",
             "weight-decay": 0.0,
             "clip-grad": 1.0,
             "disable-compute-advantages-and-returns": true
           }
         }
       },
       "samples": {
         "min-score": 1.0
       },
       "jobs": {
         "job-samples": 4
       }
     }
   }

Then let your agent call and report runs, such as with the example client
(`client.py <../../recipes/minimal/examples/client.py>`__). Read the samples that wait for the next job:

.. code:: bash

   curl -sS -H "Authorization: Bearer $REEF_TOKEN" http://127.0.0.1:8900/reef/scenarios/demo/next-job

After three runs that scored 1 and one that scored 0, three samples wait. The run that failed made none:

.. code:: text

   {"scenario": "demo", "component": null, "training_mode": "auto", "samples": [
     {"sample_id": "demo.9d986613bd87404faacf1f2da55f531f:0", "kind": "trajectory", "group": null, "component": "", "train_count": 0},
     {"sample_id": "demo.670f0421a32148b6a70a32b16694bb9c:0", "kind": "trajectory", "group": null, "component": "", "train_count": 0},
     {"sample_id": "demo.b37f834ac8b14aeb84aa91676b37849d:0", "kind": "trajectory", "group": null, "component": "", "train_count": 0}]}

When the fourth sample arrives, control starts a job and the list is empty again. ``GET .../samples`` lists every
stored sample (`Samples and jobs <../reference/http-api-training.rst>`__). `Use Reef <../user-guide/use-reef.rst>`__
runs ``minimal`` from the first call to a served version.

You can mount another recipe at any time: a running job finishes, and the next job uses the new recipe.

Call the recipe by name
-----------------------

The example above starts a job when enough samples wait. To choose the start and samples for each job,
register ``MinimalRecipe`` in ``recipes``. Its base class, ``WeightTrainingRecipe``, already implements
``run(ctx)`` for one training job. You can keep the same Python class.

Use a scenario with one weight trainer and durable commit history. For the Tinker example, mount
`recipe-manual.yaml <../../recipes/minimal/examples/tinker/recipe-manual.yaml>`__ instead of ``recipe.yaml``.
To adapt your own file, set ``recipe.config.training-mode`` to ``manual`` and add these sections beside ``recipe``.

.. code:: yaml

   recipes:
     fit:
       protocol: reef.recipe/v1
       entrypoint: recipes.minimal.recipe:MinimalRecipe.run
   run_policy:
     entrypoints: [fit]
     kinds: [train]
     isolated_training: true

After mounting the file, send the ``run`` command with ``name: fit``, a new ``request_id`` and ``inputs``
containing ``start`` and ``samples``. Choose a starting artifact and four passing samples for this example.
`Train one isolated candidate <../user-guide/recipes/recipe-file.rst#train-one-isolated-candidate>`__
shows the full request and how to find the resulting artifact.

To make decisions between jobs, subclass ``Recipe`` and implement ``async def run(self, ctx)``.
A parent can ``await call("recipe.run", name="fit", inputs=inputs)`` and use the resulting artifact ID for its next
evaluation or training job. See `Run a recipe <../user-guide/recipes/recipe-classes.rst#run-a-recipe>`__
for a complete two-batch example and the replay rules.

A recipe that evolves a harness
-------------------------------

A harness is the text that an agent runs with: its rules, skills and prompts. A harness recipe improves that text
instead of the weights. A version is a tree of text files. The recipe subclasses ``HarnessEvolutionRecipe``, and the
same classes fill the same steps. Two of them work differently:

- The algorithm is a ``HarnessAlgorithm``. Its ``run(job)`` gets a workspace with a copy of the tree that serves
  (``harness/``) and the traces of the job (``material/``). It edits the tree in place.
- The evaluation runs inside the same training job, right after ``run``. An accepted tree becomes the new version, and
  one that is not accepted is dropped. The activation rule then decides whether the new version serves.

The base recipe already names a report class and a samples class: each reported run becomes one trace, and one trace
starts one job. So a harness method often needs no recipe class of its own: a recipe file names it in
``recipe.config.evolution.method`` with ``reef.control.recipe.harness:HarnessEvolutionRecipe``, a built-in method by
its name, such as ``gepa``, or your class by its ``package.module:ClassName``. A new method that Reef ships is a
built-in of the harness backend, in ``reef/train/harness_backend/methods/``. `Evolve a harness
<../user-guide/evolve-your-harness.rst>`__ writes GEPA in full, and `its memory example
<../user-guide/evolve-your-harness-memory.rst>`__ writes ReasoningBank. The rules of ``run`` are in `Recipe classes
<../user-guide/recipes/recipe-classes.rst#harness-algorithm>`__.

Where to go next
----------------

- `Evolve a model <../user-guide/evolve-your-model.rst>`__: a weight algorithm with its own samples and loss, SDFT.
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__: a harness method, GEPA.
- `Recipe classes <../user-guide/recipes/recipe-classes.rst>`__: the full contract of each class, and the classes that Reef has.
- `Write an algorithm <write-an-algorithm.rst>`__: every member of an algorithm on Slime and Tinker.
- `Recipes <../user-guide/recipes.rst>`__: the recipes and the algorithms that come with Reef.
- `Combine built-in recipes <../user-guide/recipes/recipe-classes.rst#combine-built-in-recipes>`__
  to let a client choose an evaluation before running rounds of training and scoring.
- Less common parts: a recipe for each component (``CompositeRecipe``), a task generator
  (`Generated tasks <../user-guide/recipes/generated-tasks.rst>`__), and the task scorer and collector of a
  harness recipe (`The recipe file <../user-guide/recipes/recipe-file.rst>`__).
