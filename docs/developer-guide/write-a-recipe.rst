Write a recipe
==============

A recipe decides how a scenario learns: which runs train, when a job starts, and which version serves. This page
builds the ``minimal`` recipe, which fine-tunes a model on the runs that pass your own check.

- **You will have:** a recipe directory with a manifest, an image and a script, which trains and serves a new version
  after four runs that pass.
- **You need, to write and test it:** a `development checkout <../contributing/development.rst#setup>`__. No GPU, no
  Docker and no model.
- **You need, to run it:** Docker on the host of Reef, and two GPUs or a Tinker account
  (`the recipe's README <../../recipes/minimal/README.md>`__).

The steps:

#. Write `The manifest`_, `The image`_ and `The round script`_.
#. `Test the recipe`_.
#. `Run the recipe`_ on a scenario.
#. Change a copy of it: `Start your own recipe`_.

This page explains one recipe. `The recipe directory <../user-guide/recipes/recipe-directory.rst>`__ defines the
format: every file, key, path and variable. An older form, the recipe class, names Python classes that Reef loads when
a scenario mounts a recipe file. Write a new recipe as a recipe directory, unless it needs an algorithm of your own: a
recipe directory trains only the built-in ones. `Recipe classes`_ describes the older form.

How a round runs
----------------

Reef runs a recipe directory on a scenario round by round. Each round runs the script ``src`` in a container of the
recipe's image. With ``minimal``, five runs that score 0, 1, 1, 1 and 1 go like this:

.. container:: flow

   Reports
       Scores 0, 1, 1, 1, 1

   **A round**
       Register runs 2 to 5 and train ``sft``

   **The next round**
       Propose the trained artifact

   Serving
       The new version serves

A recipe can also have tests: a second script that runs after ``src`` and decides whether a candidate serves.
``minimal`` has none, so the last candidate of a round serves. `How a round runs
<../user-guide/recipes/recipe-directory.rst#how-a-round-runs>`__ defines the stages.

The recipe directory
--------------------

In the cookbook, each recipe keeps its recipe directory in ``recipe/``, beside its README and examples. So ``reef
recipe run`` uploads the recipe alone:

.. code:: text

   recipes/minimal/
     recipe/              the recipe directory: what reef recipe run uploads, and nothing else
       recipe.yml         the manifest: the script, the config, and what the script may do
       environment/
         Dockerfile       the image of each round
       src/
         run.py           the script of each round
       tests/             optional: the script that decides which candidate serves
     examples/            deployment files and a client; Reef does not upload them
     README.md            what the recipe trains and how to run it

The manifest
~~~~~~~~~~~~

``recipe.yml`` names the script, gives the config that the script reads, and says what the script may do
(`recipe.yml <../../recipes/minimal/recipe/recipe.yml>`__):

.. code:: yaml

   schema: reef.recipe/1
   name: minimal
   version: "1"
   target: weights
   src:
     entry: src/run.py
     # A round waits for its training job only as long as Reef keeps no other round open; the job runs on after it.
     timeout_sec: 600
   config:
     # A run trains when its check scores it at least min_score.
     min_score: 1.0
     # A job starts when job_samples runs that passed wait.
     job_samples: 4
     # The parameters of each training job, which the training backend checks, such as Slime's options.
     job_parameters: {}
   permissions:
     actions: [register_set, train]
     objectives: [sft]

- ``target`` is the component that the recipe trains, here the model's weights.
- Harbor stops ``src.entry`` after ``src.timeout_sec`` seconds.
- ``config`` is what the script reads. A run can replace its keys (`Run the recipe`_).
- ``permissions`` lists the actions that the script may take and the objectives that it may train. Reef refuses any
  other one (403).

`recipe.yml <../user-guide/recipes/recipe-directory.rst#recipe-yml>`__ lists every key with its default.

When a run starts, Reef checks the manifest against the deployment, and imports nothing from the directory. The
target must be a component of the deployment, and each objective a built-in of the backend that trains the target.
Else the start answers 400.

The image
~~~~~~~~~

Each round runs in a container of the image of ``environment/Dockerfile``. The image holds what the script needs:
for ``minimal``, Python and ``reef-client``, whose ``reef_client.recipe`` the script imports
(`Dockerfile <../../recipes/minimal/recipe/environment/Dockerfile>`__):

.. code:: dockerfile

   FROM python:3.12-slim
   RUN pip install --no-cache-dir "reef-client>=0.9"

Install every package of the script in the image. `Network and secrets
<../user-guide/recipes/recipe-directory.rst#network-and-secrets>`__ says which hosts a script can reach.

The round script
~~~~~~~~~~~~~~~~

The script uses ``Reef`` of ``reef_client.recipe`` (`Round script API <../reference/recipe-script-api.rst>`__ defines
each method). ``Reef.from_env()`` reads the round from the environment of the container. ``reef.config`` is the run's
config, and ``reef.round.round`` the number of the round, from 0
(`run.py <../../recipes/minimal/recipe/src/run.py>`__):

.. code:: python

   from reef_client.recipe import Reef

   #: The most records that one register_set takes.
   SET_RECORDS = 1000

   reef = Reef.from_env()
   config = reef.config
   min_score = float(config.get("min_score", 1.0))
   job_samples = int(config.get("job_samples", 4))
   job_parameters = dict(config.get("job_parameters", {}))
   number = reef.round.round

The script keeps its state from one round to the next in ``reef.state``: here the key of the last training job,
and a cursor, ``through``, the sequence number of the last report that a job took. It keeps no record ID: retention
may remove records, and each round reads what the scenario still keeps. ``make_plan`` decides what the round does. A
job that finished gives its artifact to propose. The reports after the cursor give the runs that passed:

.. code:: python

   def make_plan() -> dict:
       """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
       ``through``, the sequence of the last report that a job took."""
       plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
       training_key = reef.state.get("training")
       if training_key is not None:
           training = reef.training(training_key)
           if not training.ended:
               # The next round opens when the job ends; this one only waits on.
               return {**plan, "wait": training_key}
           if training.state == "finished" and training.artifact_id is not None:
               plan["propose"] = training.artifact_id
       passed: list[str] = []
       # The last report read: a round without a job waits for reports after it.
       plan["read"] = plan["through"]
       for report in reef.records(after_sequence=plan["through"], request_type="report"):
           plan["read"] = report["sequence"]
           if (report.get("score") or 0) >= min_score:
               passed.append(report["agent_record_id"])
           if len(passed) == job_samples:
               # The job takes these runs: the cursor moves past the last one, and the next round reads on from it.
               plan["train"], plan["through"] = passed, plan["read"]
               return plan
       plan["missing"] = job_samples - len(passed)
       return plan

Then the round carries out the plan. It proposes the finished job's artifact. With ``job_samples`` runs that passed,
it registers them as a trajectory set, trains ``sft`` on it, and moves the cursor past the last of them.
``register_set`` takes at most 1000 records, so a larger job registers several sets and trains on all of them.
``register_set`` skips a record that the scenario no longer keeps (``made.skipped``), so a set may have no
trajectory. Last, the round sets when the next round opens: when the job ends, or when a report came after the last
one read for each run that is missing. That round reads again from the cursor:

.. code:: python

   if plan["propose"] is not None:
       reef.propose(plan["propose"])
   sets = []
   if plan["train"] is not None:
       # register_set takes at most SET_RECORDS records: a larger job registers several sets.
       for start in range(0, len(plan["train"]), SET_RECORDS):
           runs = plan["train"][start : start + SET_RECORDS]
           sets.append(reef.register_set(runs, key=f"round-{number}-runs-{start // SET_RECORDS}"))
   trained = [made for made in sets if made.trajectory_count > 0]
   if plan["train"] is None:
       reef.state.update(training=None, through=plan["through"])
       # The next round opens once a report came after the last one read for each run that is missing, and reads again
       # from the cursor.
       reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
   elif not trained:
       # Retention removed the runs since this round read them: the cursor moves past them all the same.
       reef.state.update(training=None, through=plan["through"])
       reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
   else:
       reef.train(key=f"round-{number}-job", sets=trained, objective="sft", parameters=job_parameters)
       reef.state.update(training=f"round-{number}-job", through=plan["through"])
       reef.resume_when(done=f"round-{number}-job")

A round that fails runs again as its next attempt, up to three attempts. So each action that writes takes a ``key``:
the same key with the same request finds what the first call wrote, and writes nothing new. ``minimal`` keeps the
plan of a round in its state the first time, so an attempt repeats the same calls with the same keys.

A training job runs on after the round that started it. So this script does not wait for the job: the next round opens
when the job ends, and proposes its artifact.

Test the recipe
---------------

Two test modules need no Docker, no GPU and no server that you start. Run them from the repository root:

.. code:: bash

   python -m pytest tests/recipes/minimal/test_minimal_recipe.py tests/recipes/minimal/test_minimal_round_script.py -q

Expect every test to pass. ``test_minimal_recipe.py`` reads the recipe directory as ``reef recipe run`` and Reef read
it, and loads the example deployments. ``test_minimal_round_script.py`` runs the script against a Reef server in the
test, for a job larger than one trajectory set and for a round with too few reports.

``test_minimal_rounds.py`` runs the rounds for real: Harbor runs each round in Docker against a Reef server with a
stub trainer. It checks that the runs that passed train, and that the next round serves the new version. It needs
Docker, Harbor and ``uv``, and runs only when you ask for it:

.. code:: bash

   REEF_HARBOR_E2E=1 python -m pytest tests/recipes/minimal/test_minimal_rounds.py -q

Run the recipe
--------------

A deployment runs recipe directories when it has a service token, keeps their sources, and gives the rounds an address
of Reef. The example deployment files set all three
(`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__):

.. code:: yaml

   tokens: ["${REEF_TOKEN:?}"]
   # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
   recipe-sources:
     module: reef.plugins.recipe_host:DirectorySources
     config:
       path: ${REEF_MINIMAL_STATE_DIR:?}/recipe-sources
   # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
   recipe-api-url: http://host.docker.internal:8900

Clients send a token of ``tokens``, and Reef makes the token of each round from it.

``host.docker.internal`` is the host's name in Docker Desktop. On Linux, Docker does not give it by default, and a
container does not reach a Reef that listens on ``127.0.0.1``. So the command below has two flags for Linux:
``--reef.host`` makes Reef listen on every address of the host, and ``--reef.recipe-api-url`` gives the rounds the
usual address of Docker's bridge. With Docker Desktop, leave both flags out.

With ``--reef.host 0.0.0.0``, other machines can reach Reef too, and its token opens every route. So the commands make
a random token once, in a file that only you can read, and read it in each terminal.

.. container:: steps

   #. Make the token, set the two variables that ``serve.yaml`` reads, and start the deployment inside the Reef GPU
      image:

      .. code:: bash

         touch ~/.reef-token && chmod 600 ~/.reef-token
         [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
         export REEF_TOKEN=$(cat ~/.reef-token)
         export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
         reef serve -c recipes/minimal/examples/slime/serve.yaml \
           --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

      Wait until ``http://127.0.0.1:8900/healthz`` answers.

   #. In a second terminal, start the recipe directory on a scenario:

      .. code:: bash

         export REEF_TOKEN=$(cat ~/.reef-token)
         reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
           --config @recipes/minimal/examples/slime/config.json

      The command checks ``recipe.yml``, uploads the directory, creates the scenario with the model of ``--model``
      when it does not exist, and starts a run. It prints the run: its ``run_id``, its ``config``, and the state
      ``running``. ``--config`` takes a JSON object, or ``@PATH`` of a JSON file, and merges it into the manifest's
      ``config``, key by key. Here it gives the Slime job parameters
      (`config.json <../../recipes/minimal/examples/slime/config.json>`__).

   #. Send runs and reports with the example client
      (`client.py <../../recipes/minimal/examples/client.py>`__):

      .. code:: bash

         python recipes/minimal/examples/client.py

      After four runs that pass, the recipe trains. The client then prints a line that starts with
      ``a new version serves:``, and an answer of that version.

   #. Read the runs of the scenario, and stop the run when you no longer need it:

      .. code:: bash

         reef recipe status demo
         reef recipe stop demo RUN_ID

For Tinker, use ``examples/tinker/serve.yaml`` and start the run with ``--model Qwen/Qwen3-8B`` and without
``--config`` (`README <../../recipes/minimal/README.md>`__).

A run ends as ``finished`` when a script finishes it or its deadline passes, ``stopped`` when you stop it, and
``failed`` when a round fails three times. ``reason`` says why.

When a step fails:

.. list-table::
   :header-rows: 1

   * - What you see
     - Cause
     - What to do
   * - ``reef recipe run`` answers 400
     - A key of ``recipe.yml`` is wrong, or the deployment has no such ``target`` or built-in objective. The message
       names it. Reef does not run the script to check it.
     - Correct the manifest, or use a deployment whose backend has the objective
   * - ``reef recipe run`` answers 409
     - The scenario already runs a recipe
     - Stop that run first
   * - The script gets 403
     - ``permissions`` does not list the action or the objective
     - Add it to ``recipe.yml``, and start a new run
   * - The run is ``failed``
     - The script failed in three attempts of one round, for example because the container does not reach
       ``reef.recipe-api-url``
     - Read ``reason`` in ``reef recipe status demo``
   * - The run stays ``running``, and nothing trains
     - Fewer than ``job_samples`` reports scored ``min_score`` or more since the last job
     - Send more runs. A report needs ``score`` and ``references``

Start your own recipe
---------------------

Start from a copy of ``minimal`` in your Reef checkout. Run these steps from the root of the checkout, with the name
of your recipe, a lower case name such as ``strict``, in place of ``<name>``.

.. container:: steps

   #. Copy the recipe with its README and examples. The recipe directory is ``recipe/`` in the copy:

      .. code:: bash

         cp -R recipes/minimal recipes/<name>

   #. Change ``name`` in ``recipes/<name>/recipe/recipe.yml`` to ``<name>``. Change ``REEF_MINIMAL_STATE_DIR`` in the two
      ``serve.yaml`` files of ``examples/``, and the paths ``recipes/minimal`` in the comments of all files.

   #. Change ``recipe/src/run.py``, and ``config`` and ``permissions`` of ``recipe/recipe.yml`` with it. Install
      each new package of the script in ``recipe/environment/Dockerfile``.

   #. Add the tests of your recipe in ``tests/recipes/<name>/``, such as a copy of ``test_minimal_recipe.py`` that
      checks your manifest.

   #. Write ``recipes/<name>/README.md`` for your recipe (template: `recipes/AGENTS.md <../../recipes/AGENTS.md>`__).
      Add the two deployment files of ``examples/`` to the expected set of
      ``test_user_facing_example_deployments_are_discovered`` in
      `test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__.

The last test finds every YAML file with a ``reef:`` section under ``recipes/`` and ``tutorials/``, and fails when
the set differs. It then loads each one. The module skips where ``torch`` is not installed, and CI installs it: a
file that you leave out passes on a machine without torch and fails in CI.

Recipe classes
--------------

This section describes the older form. A scenario mounts a recipe file that names a recipe class (`The recipe file
<../user-guide/recipes/recipe-file.rst>`__). In the cookbook, only `Reefine <../../recipes/beta/reefine/README.md>`__
has a recipe class of its own. The recipe files of some examples name Reef's generic class, ``WeightTrainingRecipe``.

A recipe class names one class for each step of learning, by the service that runs it:

- ``report``: what a report holds. Control parses each report with it.
- ``samples``: what a report becomes. The samples service makes the training samples with it.
- ``jobs``: which samples one job trains, in which order. The default keeps the order of arrival.
- ``algorithm``: the training algorithm of each job, such as the built-in ``sft``.
- ``evaluation``: whether a new version serves.

Where to import extension types
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``reef.plugins.samples.WeightTrainingRecipe`` for the class that ties the steps together. Write the report class
and the samples class beside it. `Python protocols <../reference/python-protocols.rst>`__ shows the values they
exchange. `Recipe classes <../user-guide/recipes/recipe-classes.rst>`__ lists the methods you can override.

The report
~~~~~~~~~~

When a run ends, your harness sends a report to ``POST /reef/report``. Control parses the report with your report
class before it stores the report.

The class is a frozen dataclass that subclasses ``Report``. Each field is one field of the report. The field
``score`` comes from the body's ``score``, and every other field comes from ``metadata.<field>``. A field without a
default is required.

This report class needs one thing from the client: the score that your check gave the run
(`scored_runs.py <../../tests/support/scored_runs.py>`__, the example classes of Reef's tests):

.. code:: python

   @dataclass(frozen=True)
   class ScoreReport(Report):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassingRuns`` reads it.
       """

       score: float

A report without a score gets 400 with the message ``score is required``. A report also names the receipts of the
model calls that it is about, in ``references``. Reef reads them itself, so the class has no field for them. The
allowed field types, and rules between fields, are in `Recipe classes <../user-guide/recipes/recipe-classes.rst#report>`__.

The samples
~~~~~~~~~~~

After control stores a report, the samples service calls ``make_sample(context)`` of your samples class once for
that report. ``context`` holds the report and the model calls of the runs that it is about:

- ``context.parsed_report`` is the report, parsed with your report class. ``context.score`` is its score.
- ``context.inferences`` holds every model call of those runs, oldest first. In each call, ``payload["messages"]``
  is the request and ``payload["response"]`` is the model's answer, in the form of the API that the client called
  (Chat Completions, Responses or Messages).
- ``context.ends`` holds the last call of each run. For a run of several calls, its request holds the whole run.
- To read the text of a reply, use ``recorded_response(call.payload)`` from ``reef.plugins.samples``: on Slime and
  Tinker, Reef records the reply in one form, whatever API the client called. A rule on the replies of a run reads
  every call, such as ``max(len(recorded_response(call.payload)) for call in context.inferences)``.

The other members of ``context`` are in `Recipe classes <../user-guide/recipes/recipe-classes.rst#samples>`__.

``make_sample`` returns one ``Sample``: one piece of training data. For a report that should not train, it returns
``SkippedReport(reason)``: the reports after it train, and Reef logs the reason as a warning. Do not raise an error
for what one report holds, because it stops the reports after it too. The base class ``ReportSamples`` already returns a useful sample: the run's calls as one
trajectory, in which each reply of the model is a step that trains. So this samples class only decides which runs
train (`scored_runs.py <../../tests/support/scored_runs.py>`__):

.. code:: python

   @dataclass(frozen=True)
   class PassingRunsSettings(PluginSettings):
       """The settings of ``PassingRuns``, which a recipe file sets under ``recipe.samples``."""

       min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


   class PassingRuns(ReportSamples):
       """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
       in the run. A run with a lower score trains nothing."""

       settings_type = PassingRunsSettings
       settings: PassingRunsSettings

       def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
           if context.score is None or context.score < self.settings.min_score:
               return SkippedReport(f"the score {context.score} is below min_score {self.settings.min_score}")
           # The default sample: the run's calls as one trajectory, in which each reply of the model is a trained step.
           return super().make_sample(context)

A run below ``min_score`` trains nothing, and every other run becomes one trajectory.

To give a class a setting:

#. Declare a frozen dataclass that subclasses the settings of the base class: ``PluginSettings`` for a samples
   class, ``JobsSettings`` (``from reef.plugins.samples import JobsSettings``) for a jobs class. ``JobsSettings``
   holds ``job-samples`` and ``buffer-size``: a jobs class whose settings subclass only ``PluginSettings`` fails on
   ``recipe.jobs.job-samples`` as an unknown field.
#. Give each field a default and a help text with ``config_option(default, help=...)`` of ``reef.core.config``.
#. Name the dataclass in the class attribute ``settings_type``. The class reads the values in ``self.settings``.

The recipe file sets ``min_score`` as ``recipe.samples.min-score`` (`Mount a recipe class`_). ``make_sample`` must
not call the network or a model. A class that needs a model judge, groups of reports, or samples without a report
uses another base class (`Recipe classes <../user-guide/recipes/recipe-classes.rst#samples>`__).

The job
~~~~~~~

Set ``recipe.jobs.job-samples`` to the number of samples that start a job in automatic mode. Skipped reports do not
count.

The default ``DistillJobData`` keeps samples in arrival order. To reorder or group them, implement
`Jobs.make_job_data <../user-guide/recipes/recipe-classes.rst#jobs>`__.
Keep the supplied data ID when you return `JobData <../reference/python-protocols.rst#training>`__.

Reef passes backend options separately as `job parameters <../user-guide/recipes/recipe-file.rst#the-recipe-section>`__.
For example, ``objective`` selects the training algorithm.

The algorithm
~~~~~~~~~~~~~

Set ``algorithm = "sft"`` to train on the selected responses with cross-entropy.
Slime and Tinker each provide an implementation. With the samples class above, the score determines **which runs
train**. A higher score does not give a selected response more weight.

To weight responses by score, `write an algorithm <write-an-algorithm.rst>`__.
To train with a teacher, name the built-in ``sdft`` or ``opd`` (`Algorithms <../user-guide/recipes.rst#algorithms>`__).

The evaluation
~~~~~~~~~~~~~~

By default, ``AlwaysActivate`` serves each new version as soon as training publishes it.
To check the version first, implement an acceptance rule. The recipe file or scenario can override
your choice (`Who decides`_).

Import ``Evaluation`` and ``VersionScores`` from ``reef.protocol.evaluation``.
A rule has two members.

- ``sides`` specifies which scores to read. Use ``()`` for no scores.
  The default, ``("candidate",)``, requests scores for the new version.
- ``accepts(scores)`` returns True to accept the version. Decide from ``scores`` alone.

With no scores, Reef calls ``accepts`` at publication. With candidate scores, it waits for evaluation.
See `how failed runs affect the mean <../reference/python-protocols.rst#evaluation>`__.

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
and ``benchmark`` (`POST .../evaluations
<../reference/http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__), and ``supersede_older``.

This class accepts a version whose mean score is at
least a half (`test_evaluation.py <../../tests/recipes/minimal/test_evaluation.py>`__):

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
^^^^^^^^^^^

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

Where the package can be
~~~~~~~~~~~~~~~~~~~~~~~~

A recipe class is in a Python package: ``README.md``, ``__init__.py``, ``recipe.py`` with the recipe class, a module
for each class of its own, and ``examples/`` with a deployment file and a recipe file. Python imports only one
package named ``recipes``: the first that it finds on the import path. In a Reef checkout, that is the cookbook of
the checkout, so:

- **Inside the checkout**, put the recipe in ``recipes/<name>/``. ``reef serve`` and
  ``OfflinePipeline.from_deployment`` find the cookbook from the deployment file: the nearest directory above it
  with a ``pyproject.toml`` and a ``recipes/__init__.py``.
- **Outside the checkout**, give the recipe its own top-level package, such as ``my_recipes/<name>/``, and name it
  as ``my_recipes.<name>.recipe:MyRecipe``. Install the package, or put its parent directory on ``PYTHONPATH``. Do
  not name it ``recipes``: when the cookbook of a checkout comes first on the import path, such as when you run
  from the checkout, ``recipes.<name>`` fails with ``No module named``.

`Choose the implementation <../user-guide/recipes/recipe-file.rst#choose-the-implementation>`__ gives the rule.

Test a recipe class
~~~~~~~~~~~~~~~~~~~

``reef.testing.OfflinePipeline`` runs a recipe class in memory, with no server, no GPU and no model:

- ``OfflinePipeline.from_deployment(serve, recipe)`` loads a deployment file and a recipe file, as ``reef serve``
  and ``reef scenario mount`` load them. ``OfflinePipeline(recipe, backend="slime")`` takes a recipe object instead.
- ``call(messages, reply)`` stores one model call and returns its receipt.
- ``report(references, score=..., metadata=...)`` checks and stores one report. It raises
  ``ReportValidationError`` where control answers 400.
- ``samples()`` returns the samples that the next job takes, oldest first. These are the first samples that wait,
  at most ``recipe.jobs.buffer-size`` of them, which is ``job-samples`` by default.
- ``next_job()`` returns the next job, or None while fewer than ``job-samples`` samples wait.
- ``prepare(job)`` returns the result of the algorithm's ``prepare_job`` for that job.

``samples()`` stops at the size of a job, so the number of samples alone does not test your samples class. Check
which runs became samples: put a run that your rule refuses before the runs that it accepts, and check the list.
Test the boundary values too, such as a score just under and just at your minimum, and a run of several calls if
your rule reads more than one. `Write an algorithm <write-an-algorithm.rst#the-smallest-algorithm>`__ shows a whole
test with ``OfflinePipeline``.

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

The test imports ``RolloutScore``, ``RolloutScores``, ``Evaluation`` and ``VersionScores`` from
``reef.protocol.evaluation``. Keep the tests under ``tests/`` of the checkout. pytest then reads the settings of the
checkout's ``pyproject.toml``, which declare the ``unit`` mark and set ``--import-mode=importlib``. A test outside
the checkout runs without them, and pytest warns that ``unit`` is an unknown mark.

Mount a recipe class
~~~~~~~~~~~~~~~~~~~~

A scenario runs a recipe class when you mount a recipe file on it. The recipe file (``recipe.yaml``) names the
recipe class and sets the settings of its classes. ``recipe.samples`` fills the settings of the samples class: the
key ``min-score`` becomes ``min_score``, as the recipe file writes keys with hyphens. ``recipe.jobs.job-samples`` is
the number of samples of one job. ``recipe.config.job-parameters`` holds the parameters of each job. On Slime, its
``options`` are the job's training hyperparameters
(`Set Slime's options <../reference/configuration-training.rst#set-slime-s-options>`__).

`The recipe file <../user-guide/recipes/recipe-file.rst>`__ lists every section. Mount the file on a scenario of a
running deployment:

.. code:: bash

   reef scenario mount demo recipe.yaml

Reef checks the recipe and answers 400 for a recipe that fails a check, such as an algorithm that the training
backend cannot run. After a mount, the command prints the recipe that the scenario now runs. ``GET
/reef/scenarios/demo/next-job`` lists the samples that wait for the next job, and ``GET .../samples`` every stored
sample (`Samples and jobs <../reference/http-api-training.rst>`__). You can mount another recipe at any time: a
running job finishes, and the next job uses the new recipe.

A recipe that evolves a harness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A harness is the text that an agent runs with: its rules, skills and prompts. A harness recipe improves that text
instead of the weights. A version is a tree of text files. The recipe subclasses ``HarnessEvolutionRecipe``, and the
same classes fill the same steps. Two of them work differently:

- The algorithm is a ``HarnessAlgorithm``. Its ``run(job)`` gets a workspace with a copy of the tree that serves
  (``harness/``) and the traces of the job (``material/``). It edits the tree in place.
- The evaluation runs inside the same training job, right after ``run``. An accepted tree becomes the new version, and
  one that is not accepted is dropped. The activation rule then decides whether the new version serves.

The base recipe already names a report class and a samples class: each reported run becomes one trace, and one trace
starts one job. So a harness method often needs no recipe class of its own: a recipe file names it in
``recipe.config.evolution.method`` with ``reef.plugins.recipe_host:HarnessEvolutionRecipe``, a built-in method by
its name, such as ``reefine``, or your class by its ``package.module:ClassName``. The rules of ``run`` are in
`Recipe classes <../user-guide/recipes/recipe-classes.rst#harness-algorithm>`__.

A recipe directory can also evolve a harness, with no training job: its script imports a new harness, asks Reef to
evaluate it, and proposes it. `Evolve a harness <../user-guide/evolve-your-harness.rst>`__ explains GEPA, which works
so.

Where to go next
----------------

- `HTTP API: recipe runs <../reference/http-api-recipe-runs.rst>`__ for every route of the round API.
- `Write an algorithm <write-an-algorithm.rst>`__ to change how each example contributes to training.
- `Compare existing recipes <../user-guide/recipes.rst>`__ by feedback, backend and compute needs.
- `Generate tasks <../user-guide/recipes/generated-tasks.rst>`__ to train on fresh rollouts.
- `Configure a composite recipe <../user-guide/recipes/recipe-file.rst#composite-recipes>`__
  to train more than one component.
