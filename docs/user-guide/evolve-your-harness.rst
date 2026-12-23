Evolve a harness: the GEPA example
==================================

A harness is the text that an agent runs with: its rules, skills and commands. A harness recipe improves that text
instead of the model's weights. This page walks through one harness method,
`GEPA <https://arxiv.org/abs/2507.19457>`__, Reef's built-in method ``gepa``
(`methods/gepa/ <../../reef/train/harness_backend/methods/gepa/__init__.py>`__). It assumes that you
read `Write a recipe <../developer-guide/write-a-recipe.rst>`__, and it explains what GEPA does differently.

GEPA improves a text by reflection. One GEPA iteration:

1. Take a tree that GEPA made before: the parent.
2. Show a model how the parent did on a few tasks, the minibatch. The model rewrites one text: the child.
3. Accept the child when it scores higher than the parent on the minibatch.
4. Run the accepted child on every evaluation task: the validation pass. The child serves when its mean score is
   above the served tree's.

.. figure:: ../assets/example-gepa-light.svg
   :alt: The ideas of GEPA at the steps of the loop. The agent runs a task with the served tree and reports the run with its score. Control: the report is the default report type. Samples: ReportSamples makes one trace of the run and its score. Control: minibatch_size runs make one job, one minibatch. Training, in job N: GEPA.run reflects on the minibatch and accepts a child that beats its parent. Evaluation, in the same job N: the compare policy on the mean runs the validation pass and keeps the child by the mean score. Control commits the tree when it is kept, and the agent pulls it. Training, in job N+1: archive_for_job updates the archive and its Pareto fronts with the validation scores of job N.

How GEPA fits the loop
----------------------

GEPA fills the same steps as ``minimal``. Two things differ, as for every harness recipe
(`A recipe that evolves a harness <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__). A
version is a tree of text files, and the evaluation runs inside the training job, right after the algorithm. So the
algorithm of job N+1 reads the validation scores of job N:

.. code:: text

   # control, for each report
   report = ScoredRolloutReport.from_dict(body)               # the report

   # samples service, for each stored report
   trace = ReportSamples.make_sample(context)                 # the samples

   # control, when minibatch_size traces wait
   data = TraceJobData.make_job_data(traces, data_id)         # the job: one minibatch

   # training service, job N
   GEPA.run(job)                                              # the algorithm: leaves the child as the job's tree
   decision = ComparePolicy.decide(child, scores)             # the evaluation: the validation pass, on the mean

   # training service, job N+1
   GEPA.run(job)                                              # first reads the scores of job N

GEPA needs no recipe class of its own. Its recipe file
(`recipe.yaml <../../recipes/gepa/examples/aime/recipe.yaml>`__) names Reef's harness recipe:

.. code:: yaml

   recipe:
     implementation: reef.plugins.recipe_host:HarnessEvolutionRecipe

Its ``evolution`` section names the built-in method ``gepa``, with GEPA's settings under ``config``:

.. code:: yaml

   method:
     module: gepa
     config:

``GEPA.run`` makes the job's tree. It first folds the validation of the job before into the archive (the Pareto
fronts). Then it samples a parent from the fronts, reflects on the minibatch to rewrite one component of the parent,
and accepts the child only when it scores strictly higher than the parent on the minibatch. The evaluation is GEPA's
validation pass, in the same job after ``GEPA.run``. Reef's compare policy on the mean scores the child on every
evaluation task and keeps it when its mean score is above the served tree's:

.. code:: yaml

   # GEPA's rule, which the method requires: publish a candidate whose
   # validation mean is strictly above the served tree's. The served tree's
   # scores come from the score cache.
   policy: compare
   statistic: mean

The harness recipe's defaults are the other three classes: the report ``ScoredRolloutReport``, the samples
``ReportSamples`` and the job data ``TraceJobData``. When the recipe loads, it asks the method to check the file
(``GEPA.check_recipe``) and gives the job stage the method's job size (``GEPA.job_samples``).

The report
----------

A client pulls the served tree, runs a training task with it through Reef, and reports the run. Control parses the
report with ``ScoredRolloutReport`` (`scored_rollout.py <../../reef/core/reports/scored_rollout.py>`__), a class that
Reef has. Like the report class of `The report <../developer-guide/write-a-recipe.rst#the-report>`__, it has one
required field, ``score``, so control refuses a report without a score (400). The report's ``references`` name the
model calls of the run.

The samples
-----------

After control stores a report, the samples service makes one trace of it with ``ReportSamples``
(`reports.py <../../reef/samples/reports.py>`__), the same class that a weight recipe starts from. A trace is the
calls that the report references, as Reef served them, with the reported score and the task that the report names. A
trace never goes stale: a harness recipe trains no weights, so control judges none of its samples stale. In the job, GEPA reads each trace as a ``Trace``
(``workspace.traces()``, `workspace.py <../../reef/train/harness_backend/workspace.py>`__):

- ``task`` is the last user prompt of the run, and ``reply`` the final assistant text.
- ``score`` is the reported score, and ``feedback`` the client's feedback text. Each can be None.
- ``failure`` says why a run that the job rolled out itself failed. It is None for a reported run.

Reflection also needs a feedback text about each example. GEPA makes that text later, in the job, not in the samples
class (`feedback.py <../../reef/train/harness_backend/methods/gepa/feedback.py>`__ says why). See
`The samples <../developer-guide/write-a-recipe.rst#the-samples>`__ for the general step.

The job
-------

A GEPA iteration compares a parent and its child on one minibatch, so one job must hold exactly one minibatch. Reef's
``TraceJobData`` starts a job for each trace by default. A method that reads a fixed number of runs in each job says
so with ``job_samples``, and the harness recipe gives that number to ``TraceJobData`` as its ``job_samples`` and its
``buffer_size``: control starts a job when that many traces wait, and the job takes exactly those traces. GEPA's
number is its ``minibatch_size``:

.. code:: python

   @classmethod
   def job_samples(cls, config: Mapping[str, Any]) -> int:
       """``minibatch_size``: one job of GEPA is one minibatch."""
       return GEPASettings.parse(config, plugin_class=cls).minibatch_size

The recipe file sets the size once, as ``minibatch_size`` in ``recipe.config.evolution.method.config`` (default 3).
So a ``recipe.jobs.job-samples`` or ``recipe.jobs.buffer-size`` with another value is refused. Each job still gets
its ``data_id`` from control (`The job <../developer-guide/write-a-recipe.rst#the-job>`__).

The algorithm
-------------

The training service calls ``GEPA.run(job)`` once for each job (`algorithm.py <../../reef/train/harness_backend/methods/gepa/algorithm.py>`__).
``GEPA`` is a ``HarnessAlgorithm``. It gets the job, a workspace and the services, and returns nothing: the tree that
it leaves in the workspace is the job's result. The search continues from job to job, so GEPA keeps it in the
method's state:

- ``harness/`` holds the served tree. GEPA writes the child here when it accepts one.
- ``material/`` holds the job's traces: the minibatch of the served tree.
- ``state/archive.json`` is the archive, which Reef commits with each job. It holds every candidate: the texts of a
  tree that GEPA accepted, its parent, and its validation scores, one for each evaluation task.

``run`` has seven steps, and the code has a comment for each one.

**1. Read the validation of the job before.** The archive can hold a pending candidate: a child that the job before
accepted, with no validation scores yet. ``archive_for_job`` reads the policy's decision and the scores of both trees
from the scenario's history, and ``Archive.settle`` gives the pending candidate its scores. When the policy kept the
child, it becomes the served candidate (`archive.py <../../reef/train/harness_backend/methods/gepa/archive.py>`__).

**2. Check the budget.** Each scored run is one metric call. The search stops when the archive has spent
``max_metric_calls``: the validation of the first tree, each minibatch of a parent and of a child, and the validation
of each accepted child.

**3. Pick a parent from the Pareto front.** For each evaluation task, the front holds the candidates with the best
score on that task. ``Archive.select_parent`` drops each candidate that others cover on all its fronts, then samples
one of the rest. A candidate on more fronts is more likely, but a candidate that is best on one task only can still
be a parent:

.. code:: python

   survivors = remove_dominated(self.fronts(), [self.mean_val(index) for index in range(len(self.candidates))])
   frequency: dict[int, int] = {}
   for task in sorted(survivors):
       for index in sorted(survivors[task]):
           frequency[index] = frequency.get(index, 0) + 1
   sampling = [index for index, count in frequency.items() for _ in range(count)]

**4. Score the parent on the minibatch.** The traces are runs of the served tree. When the parent is the served
candidate, the traces give its scores, and no run starts. Another parent runs the same tasks with
``services.evaluate``, with the worker pool of the deployment file (``execution.evolution``) and the scorer of the
recipe file (``recipe.config.evolution.evaluation.scorer``).

**5. Rewrite one text.** GEPA takes one text of the parent: the rules, a skill or a command, in turn. A reflection
model reads the text and one record for each example, and writes a new text:

.. code:: python

   prompt = render_prompt(parent_texts[component], reflective_dataset(minibatch, self.feedback))
   reflection = services.models.get(settings.reflection_model, services.models.served)
   reply = reflection.chat([{"role": "user", "content": prompt}])
   new_text = extract_new_text(reply)

A record holds the task, the reply, and a feedback text: the run's failure, or the text of the ``Feedback`` class. The
prompt is GEPA's own (`reflection_prompt.md <../../reef/train/harness_backend/methods/gepa/reflection_prompt.md>`__). The child is the served
tree with the parent's texts and the new text.

**6. Accept or reject on the minibatch.** The child runs the minibatch tasks. GEPA accepts it only when the sum of its
scores is strictly higher than the parent's:

.. code:: python

   parent_total, child_total = sum(record["parent_scores"]), sum(child_scores)
   if child_total <= parent_total:
       # The one ending GEPA counts as a spent iteration: a child that lost the minibatch comparison.
       archive.reject()
       archive.log_proposal(record)
       summary = f"the child scored {child_total:g} on the minibatch and its parent {parent_total:g}"
       return self.finish(workspace, archive, summary, record)

After a rejected child the tree does not change, so Reef skips the job: no evaluation and no new version.

**7. Keep the candidate.** An accepted child joins the archive as the pending candidate and becomes the job's tree:

.. code:: python

   record["accepted"] = True
   record["candidate"] = archive.add(child_texts, parent, child_scores, workspace.step)
   archive.log_proposal(record)
   workspace.write_tree(child)

Every ending of ``run`` writes the archive to ``state/`` (``GEPA.finish``). The reflection model is
``harness.models.reflection`` of the deployment file; without it, the served model reflects. ``components`` names the
texts that GEPA may rewrite (default ``[rules, skill]``). The feedback text is the whole signal that reflection gets,
and the default ``Feedback`` class only restates the score. When you can say why an answer is wrong, name your own
class in ``recipe.config.evolution.method.config.feedback``. The rules of ``run`` are in
`Recipe classes <recipes/recipe-classes.rst#harness-algorithm>`__.

The evaluation
--------------

After ``run`` leaves a child, the training service calls the evaluation policy in the same job. GEPA's validation
pass is Reef's ``ComparePolicy`` with the statistic ``mean``, which the recipe file names. ``GEPA.check_recipe``
refuses another policy or statistic when the recipe loads: the archive reads the validation scores of both trees from
this evaluation.

The policy gets the scores of the child and of the served tree on every evaluation task. The served tree's scores usually
come from the score cache of the scenario's history, so only the child runs. It returns whether the child is kept.
It pairs the runs of the two trees by task and repeat, drops a pair when either run failed, and keeps the child when
its paired mean beats the served tree's by more than ``min_margin``
(`policy.py <../../reef/evaluation/harness/policy.py>`__):

.. code:: python

   candidate_mean, current_mean = means.candidate_mean, means.current_mean
   metrics.update({"candidate_mean": candidate_mean, "current_mean": current_mean})
   selected = difference > self.min_margin

With no complete pair, the policy rejects the child. With ``min-scored-share``, it also rejects the child when
the complete pairs are less than that share of all pairs. A run that completes without an answer scores 0; it is not a
failed run. A run whose verifier writes no finite reward is a failed run, and it does not score 0. A rejected child
still gets its validation scores in the archive in step 1 of the next job, so it can still be a parent. Control commits a kept tree as a new version. With the default activation rule it serves, and a
client pulls it with ``GET /reef/harness``. See `The evaluation <../developer-guide/write-a-recipe.rst#the-evaluation>`__
for the general step.

Run it
------

The example runs GEPA on AIME math problems and evolves the system prompt of a pi agent, ``rules.md``. It needs no
GPU. It needs the pi harness, version 0.84.2, as ``REEF_PI_BINARY``; ``OPENAI_API_KEY``, because a live run calls
``gpt-4.1-mini-2025-04-14`` to solve the problems and ``gpt-5-2025-08-07`` to reflect; and network access to Hugging
Face, where the driver loads the problems.

The driver, `run.py <../../recipes/gepa/examples/aime/run.py>`__, starts a Reef server in its own process from the
deployment file (`serve.yaml <../../recipes/gepa/examples/aime/serve.yaml>`__) and the recipe file beside it. It is
also the client: it runs each minibatch as pi runs through that server and reports each score. The recipe file
(`recipe.yaml <../../recipes/gepa/examples/aime/recipe.yaml>`__) selects
``reef.plugins.recipe_host:HarnessEvolutionRecipe`` with ``recipe.config.evolution.method.module: gepa``, and sets
the method under ``recipe.config.evolution.method.config``:

.. code:: yaml

   minibatch_size: 3
   seed: 0
   skip_perfect_score: true
   perfect_score: 1.0
   max_metric_calls: 150
   # The evolvable parts of the tree. run.py appends "skill" under REEF_GEPA_MULTI=1.
   components: [rules]
   # The wording GEPA's own default evaluator writes into the reflective
   # records, in the harness/ package.
   feedback: harness.aime:AIMEFeedback

``recipe.config.evolution.evaluation.tasks`` is empty in the file; the driver fills it with 45 validation problems.
First check the setup. The dry run checks the pi version and the problems, loads the recipe and prints its plan,
without calling a model:

.. code:: bash

   cd recipes/gepa/examples/aime
   uv pip install -e .
   REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run

Then run the search:

.. code:: bash

   export OPENAI_API_KEY=...
   REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh

The driver prints one line for each round: the metric calls spent and the number of candidates. When the budget is
spent, it scores the first tree and the served tree on 150 test problems, and writes the scores to
``work/summary.json``. A live run is about 150 search runs, the validation passes, and 300 test runs.
``REEF_GEPA_WORKERS`` is the number of runs at once.

The repository keeps the records of two runs, with the seeds 0 and 1. The first tree scored 26.67% and 24.00% on the
test problems, and the served tree 46.67% and 36.00%. Both runs predate the current driver.
`The AIME example <../../recipes/gepa/examples/aime/README.md#the-validation-contract>`__ compares them with the GEPA
project's own optimizer.

To test without a model, the tests run whole jobs on Reef's harness backend, with a canned reflection reply and a
script as the agent (`test_gepa.py <../../tests/train/harness_backend/methods/gepa/test_gepa.py>`__). One test runs an iteration through
its two jobs: job 1 accepts a child and the policy keeps it, and job 2 gives the child its validation scores and
makes it the served candidate.

.. code:: bash

   python -m pytest tests/train/harness_backend/methods/gepa/test_gepa.py -q

`test_gepa_fidelity.py <../../tests/train/harness_backend/methods/gepa/test_gepa_fidelity.py>`__ runs the ``gepa``
package and this method
from one seed, when the package is installed, and requires the same parents and candidates at each iteration.

More ways to use it
-------------------

Every harness recipe can also learn from other sources of runs:

- Unscored traffic: set ``pipeline.samples.module: reef.plugins.samples:InferenceSamples`` in the recipe file and
  mount it again. Each model call becomes one trace without a score. To give explicit instructions, send a
  `manual training request <../reference/http-api-training.rst#post-reef-train>`__.
- Uploaded tasks: set ``recipe.config.evolution.evaluation.imported_tasks: true``,
  ``recipe.config.evolution.evaluation.scorer: reef.plugins.evaluation:VerifierRewardScorer`` and
  ``pipeline.jobs.module: reef.plugins.samples:TrainTaskJobData``. Then
  `upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ with
  a ``train`` or ``eval`` assignment, evaluation tasks first. They need Docker and ``sandbox.harness-runs.provider: none``.

``GET /reef/harness/artifacts`` has a row for each job, and the page of a job shows its request, patch, metrics and
result.

The code of a tree runs with your privileges. To review each new version before it serves, set
``activation.module: never`` in the recipe file and
`activate the versions that you accept <operate.rst#set-what-a-scenario-serves>`__. The reflection prompt holds the
trace text as it is, so use traffic that you trust or this rule. ``harness.state_dir`` of the deployment file holds
the runs and traces of clients: protect it.

GEPA has four limits. It rewrites only the text files of the tree. GEPA's merge of two candidates is not implemented,
so each child comes from one parent. The archive is one job behind: the last child gets its validation scores only
when one more job runs. And GEPA takes only the policy ``compare`` with ``mean``, and only ``minibatch_size`` as the
job size: the recipe refuses another when it loads.

Next, `Evolve a model <evolve-your-model.rst>`__ trains weights with SDFT, and
`ReasoningBank <../../recipes/reasoning_bank/README.md>`__ builds a memory as skills.
`GEPA's page <../../recipes/gepa/README.md>`__ has its configuration and its measured results.
