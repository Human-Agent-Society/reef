Write a recipe
==============

A recipe tells Reef how to learn from your agent's runs. Reef runs the same loop for every recipe. A recipe fills in
four steps of that loop, with one class for each step.

This page writes a whole recipe, ``minimal`` (`recipes/minimal/ <../../recipes/minimal/recipe.py>`__). It fine-tunes
the model on each agent run that passes your check. Each section adds one class. Each section answers the same
questions in the same order: when Reef calls the class, what the class gets, what it returns, and the code. The full
contract of each class is in `Recipe classes <../reference/recipe-classes.rst>`__.

How Reef runs a recipe
----------------------

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: The four classes of a recipe at their steps of the loop. Control parses each report with the class report. The samples service calls make_sample of the class samples. The training service calls the class algorithm. Control calls accepts of the class evaluation, which decides whether the new version serves.

Your agent calls the model through Reef, and Reef stores each call. When a run ends, your agent reports how good the
run was. From there, the work moves through Reef's services. Control receives the report and puts the next piece of
work in a queue. The samples, training and evaluation services each take the work from their queue, do it, and give
the result back to control. The four classes of a recipe run inside this flow:

.. code:: text

   # control, for each POST /reef/report
   report = recipe.report.from_dict(body)                # the report: check what the client sent

   # samples service, for each stored report
   sample = recipe.samples.make_sample(context)          # the samples: turn a report into training data

   # control, when enough samples wait
   data = recipe.jobs.make_job_data(samples, data_id)    # one job of the samples; the default takes them as they come

   # training service, for each job
   signal = recipe.algorithm.prepare_job(data, state)    # the algorithm: how the job trains
   checkpoint = backend.train(data, signal)

   # control, for each new version
   if recipe.evaluation.accepts(scores):                 # the evaluation: whether the version serves
       serve(version)

The recipe class names one class for each step. You write a class yourself, or you name one that Reef has. This is
the recipe class of ``minimal`` (`recipe.py <../../recipes/minimal/recipe.py>`__):

.. code:: python

   name: str = "minimal"

   # control: what a report holds. Control refuses a report that this type does not parse.
   report = RunReport
   # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
   samples = PassedRuns
   # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
   algorithm = "sft"
   # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
   evaluation = AlwaysActivate

``minimal`` writes two classes, ``RunReport`` and ``PassedRuns``, and uses two that Reef has. The recipe class
subclasses ``WeightTrainingRecipe`` because it trains model weights. A recipe that evolves a harness subclasses
``HarnessEvolutionRecipe`` (`A recipe that evolves a harness`_).

The report
----------

When a run ends, your agent sends a report to ``POST /reef/report``. Control parses the report with your report
class before it stores the report. The class is a frozen dataclass that subclasses ``Report``, and each field is
one field of the report. The field ``score`` comes from the body's ``score``, and every other field comes from
``metadata.<field>``. A field without a default is required.

``minimal`` needs one thing from the client: the score that your check gave the run
(`report.py <../../recipes/minimal/report.py>`__):

.. code:: python

   class RunReport(Report):
       """The report of one agent run.

       Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
       Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
       """

       score: float

A report without a score now gets 400 with the message ``score is required``. A report also names the receipts of
the model calls that it is about, in ``references``. Reef reads them itself, so the class has no field for them. The
allowed field types, and rules between fields, are in `Recipe classes <../reference/recipe-classes.rst#report>`__.

The samples
-----------

After control stores a report, the samples service calls ``make_sample(context)`` of your samples class once for
that report. ``context`` holds the report and the model calls of the runs that it is about:

- ``context.parsed_report`` is the report, parsed with your report class. ``context.score`` is its score.
- ``context.inferences`` holds every model call of those runs, oldest first. In each call, ``payload["messages"]``
  is the request and ``payload["response"]`` is the model's answer.

``make_sample`` returns one ``Sample``: one piece of training data. For a report that should not train, it returns
``SkippedReport(reason)``. The base class ``ReportSamples`` already returns a useful sample: the run's calls as one
trajectory, in which each reply of the model is a step that trains. So ``minimal`` only decides which runs train
(`samples.py <../../recipes/minimal/samples.py>`__):

.. code:: python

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

A run below ``min_score`` trains nothing, and every other run becomes one trajectory. ``min_score`` is a setting of
the class: ``PassedRunsSettings`` declares it, and the recipe file sets it (`Run the recipe`_). ``make_sample`` must
not call the network or a model. A class that needs a model judge, groups of reports, or samples without a report
uses another base class (`Recipe classes <../reference/recipe-classes.rst#samples>`__).

The job
-------

The samples wait in the sample store. When enough samples wait, control makes one training job of them. The recipe
file sets how many: ``recipe.jobs.job-samples``. By default the job takes the samples as they come, so ``minimal``
writes nothing for this step.

The job's data is a ``JobData``: an ID, ``data_id``, and the samples that the job trains, in order. Control gives
each job its ID. A job that control starts when enough samples wait has the ID ``<scenario>:data:<number>``, where
the number counts the jobs of the scenario. A job that a training request starts has the ID
``<scenario>:request:<request id>``. The training service and the job's records use this ID.

A recipe that must arrange the samples of a job names a ``Jobs`` class in the attribute ``jobs``. Its
``make_job_data(samples, data_id)`` gets the waiting samples, oldest first, and the ID that control chose. It returns
a ``JobData`` with that same ID and the samples in the order to train them. For example,
TTT-Discover arranges one step as groups of rollouts (`jobs.py <../../recipes/tttd/jobs.py>`__), and GEPA makes each
job one minibatch (`jobs.py <../../recipes/gepa/jobs.py>`__).

The algorithm
-------------

The training service trains each job with your algorithm. An algorithm has two parts. ``prepare_job(data, state)``
runs once for each job, before the training. It gets all the samples of the job and returns a ``TrainingSignal``:
whether the job trains, and optionally one advantage for each sample. The loss runs at each optimizer step, on the
training backend, where the model is.

``minimal`` names ``"sft"``, an algorithm that Reef has. On Slime, the name selects this class
(`sft.py <../../reef/train/slime_backend/objectives/sft.py>`__):

.. code:: python

   class SftAlgorithm(SlimeAlgorithm):
       """Train each response token that the loss mask selects, with the same weight. Rollout log probs are not necessary."""

       name = "sft"
       loss_type = "sft_loss"
       advantages = "forbidden"
       # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
       supports_multiple_epochs = True

``name`` is the name that a recipe writes in ``algorithm``. ``loss_type`` selects Slime's own ``sft_loss``: the
cross-entropy on each token of the model's replies. The class keeps the default ``prepare_job``, so every job trains.
``advantages = "forbidden"`` fails a job whose ``prepare_job`` returns advantages, because this loss would ignore
them. On
Tinker, the same name selects a cross-entropy loss of Tinker. Most recipes start with ``"sft"``.

A recipe with its own loss writes a class for its training backend. SDFT's class subclasses ``SlimeAlgorithm``. It
keeps the default ``prepare_job`` and names two functions that run on the GPU workers
(`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

A Tinker algorithm gives its loss in another form, so a recipe that supports both backends names one class for each.
`Write an algorithm <write-an-algorithm.rst>`__ explains both forms, and `Evolve a model
<../user-guide/evolve-your-model.rst>`__ writes the SDFT loss in full.

The evaluation
--------------

Each job makes a new version of the model. Control then asks your evaluation class whether the version serves:
``accepts(scores)`` returns True or False. The class attribute ``sides`` says which scores the decision needs.
Before it asks, Reef runs the evaluation tasks with those versions, so ``scores`` holds the score of each run.

``minimal`` uses ``AlwaysActivate``. It needs no scores and accepts every version, so each new version serves at
once and no task runs. A recipe that wants a minimum quality reads the scores of the new version. This class accepts
a version whose mean score is at least a half
(`test_recipe_declaration.py <../../tests/recipe/test_recipe_declaration.py>`__):

.. code:: python

   class PassingVersions(Evaluation):
       """Accept a new version when its mean score on the evaluation tasks is at least a half."""

       # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
       sides = ("candidate",)

       def accepts(self, scores: VersionScores) -> bool:
           return scores.mean_score is not None and scores.mean_score >= 0.5

A version that is not accepted is stored, and does not serve. The other classes that Reef has, and how to compare
the new version with the current one, are in `Recipe classes <../reference/recipe-classes.rst#evaluation>`__.

Run the recipe
--------------

A scenario runs a recipe when you mount a recipe file on it. The file names the recipe class and sets the settings
of its classes (`recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4

``recipe.samples`` fills the settings of the samples class, so ``min-score`` becomes ``min_score`` of
``PassedRunsSettings``. ``recipe.jobs`` sets the size of a job. `The recipe file
<../reference/configuration-recipe.rst>`__ lists every section.

Test the classes first. The test of ``minimal`` runs them in memory, with no server and no GPU:

.. code:: bash

   python -m pytest tests/recipes/minimal -q

Then mount the file on a scenario of a running deployment:

.. code:: bash

   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

Reef checks the recipe and answers 400 for a recipe that fails a check, such as an algorithm that the training
backend cannot run. You can mount another recipe at any time: a running job finishes, and the next job uses the new
recipe. `Use Reef <../user-guide/use-reef.rst>`__ runs ``minimal`` from the first call to a served version.

To start your own recipe, copy ``recipes/minimal/`` to ``recipes/<name>/`` and change one class at a time. The files
of a recipe package:

.. code:: text

   recipes/<name>/
     README.md            what the recipe trains and how to run it (template: recipes/AGENTS.md)
     __init__.py          exports the recipe class
     recipe.py            the recipe class
     report.py            the report class
     samples.py           the samples class and its settings
     jobs.py              a jobs class, when the recipe arranges a job
     slime/algorithm.py   the algorithm on Slime, and slime/worker.py its loss
     tinker.py            the algorithm on Tinker
     evaluation.py        the evaluation class
     examples/<example>/  serve.yaml (the deployment), recipe.yaml (the recipe file), run.sh
   tests/recipes/<name>/  the recipe's tests

Only ``README.md``, ``__init__.py`` and ``recipe.py`` are required. A beta recipe goes in ``recipes/beta/<name>/``. Add
a new deployment file to the examples of `test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__.

A recipe that evolves a harness
-------------------------------

A harness is the text that an agent runs with: its rules, skills and prompts. A harness recipe improves that text
instead of the weights. A version is a tree of text files. The recipe subclasses ``HarnessEvolutionRecipe``, and the
same four classes fill the same four steps. Two of them work differently:

- The algorithm is a ``HarnessAlgorithm``. Its ``run(job)`` gets a workspace with a copy of the tree that serves
  (``harness/``) and the traces of the job (``material/``). It edits the tree in place.
- The evaluation runs inside the same training job, right after ``run``. An accepted tree becomes the new version, and
  one that is not accepted is dropped.

The base recipe already names a report class and a samples class: each reported run becomes one trace, and one trace
starts one job. So a harness recipe often writes only its algorithm. `Evolve a harness
<../user-guide/evolve-your-harness.rst>`__ writes GEPA in full, and `its memory example
<../user-guide/evolve-your-harness-memory.rst>`__ writes ReasoningBank. The rules of ``run`` are in `Recipe classes
<../reference/recipe-classes.rst#harness-algorithm>`__.

Where to go next
----------------

- `Evolve a model <../user-guide/evolve-your-model.rst>`__: a weight recipe with its own samples and loss, SDFT.
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__: a harness recipe, GEPA.
- `Recipe classes <../reference/recipe-classes.rst>`__: the full contract of each class, and the classes that Reef has.
- `Write an algorithm <write-an-algorithm.rst>`__: every member of an algorithm on Slime and Tinker.
- `The recipes that ship <../user-guide/recipes.rst>`__: what each recipe trains.
- Less common parts: a recipe for each component (``CompositeRecipe``), a task generator
  (`Generated tasks <../reference/configuration-generated-tasks.rst>`__), and the task scorer and collector of a
  harness recipe (`configuration-recipe.rst <../reference/configuration-recipe.rst>`__).
