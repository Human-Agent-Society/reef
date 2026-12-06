Evolve a harness: the GEPA example
==================================

This page improves an agent's instructions, with no GPU. A model reads how the agent did on a few tasks and
rewrites one text of its harness, such as its rules. Reef serves the new harness only when it scores higher on a
set of evaluation tasks. The method is `GEPA <https://arxiv.org/abs/2507.19457>`__.

- **You will:** evolve the system prompt of a pi agent, ``rules.md``, on AIME math problems.
- **You need:** the pi harness, version 0.84.2; ``OPENAI_API_KEY`` for two paid models; network access to Hugging
  Face; `How Reef works <../getting-started/concepts.rst>`__.

Run it
------

The driver of the `AIME example <../../recipes/gepa/examples/aime/README.md>`__,
`run.py <../../recipes/gepa/examples/aime/run.py>`__, replaces ``reef serve``, ``reef scenario mount`` and the client.
It loads `serve.yaml <../../recipes/gepa/examples/aime/serve.yaml>`__ and
`recipe.yaml <../../recipes/gepa/examples/aime/recipe.yaml>`__, starts a Reef server in its own process, runs pi
through it, and reports each score.

.. container:: steps

   #. Check the setup. The dry run checks the pi version and the problems, loads the recipe, and prints its plan
      as JSON. It calls no model:

      .. code:: bash

         cd recipes/gepa/examples/aime
         uv pip install -e .
         REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run

   #. Run the search. ``gpt-4.1-mini-2025-04-14`` solves the problems, and ``gpt-5-2025-08-07`` reflects:

      .. code:: bash

         export OPENAI_API_KEY=...
         REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh

      ``REEF_GEPA_WORKERS`` is the number of runs at once. The default is 128 worker processes.

**Expected output.** In each round, the driver runs the three problems of a minibatch with the served harness tree
and reports the scores, which starts a job. It prints one line for each round:

.. code:: python

   print(f"round {step}: {calls}/{budget} metric calls, {len(search_archive.candidates)} candidates")

A live run is about 150 search runs and the validation passes, then 300 test runs. At the end, the driver scores
the first tree and the served tree on 150 test problems, prints both scores, and writes them to
``work/summary.json`` with the validation means.

**Measured results.** In two recorded runs (seeds 0 and 1, older driver), the first tree scored 26.67% and 24.00%
on the test problems, and the served tree 46.67% and 36.00%.
`The AIME example <../../recipes/gepa/examples/aime/README.md#the-validation-contract>`__ compares them with the GEPA
project's own optimizer.

The two files
~~~~~~~~~~~~~

The deployment file, ``serve.yaml``, sets:

- ``harness.adapter: pi`` and ``harness.binary`` (from ``REEF_PI_BINARY``): the agent that runs the tasks.
- ``harness.models.reflection``: the reflection model, with its key in ``OPENAI_API_KEY``. Without it, the served
  model reflects.
- ``harness.state_dir``: the scenario's history of candidates, runs and decisions.
- ``execution.evolution.workers``: the runs at once (``REEF_GEPA_WORKERS``).

The recipe file, ``recipe.yaml``, selects the recipe:

.. code:: yaml

   recipe:
     implementation: recipes.gepa.recipe:GEPARecipe

The recipe file gives the settings of the method under ``recipe.config.evolution.method.config``:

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

Two more keys of the recipe file set the evaluation:

- ``recipe.config.evolution.evaluation.scorer`` names the scorer of the example.
- ``recipe.config.evolution.evaluation.tasks`` is empty in the file. The driver fills it with the 45 validation
  problems.

How it works
------------

Each job is one GEPA iteration:

#. GEPA takes a tree that it made before, the parent. A reflection model reads how the parent did on a minibatch of
   tasks, and rewrites one text. The result is the child.
#. GEPA accepts the child when it scores higher than the parent on the minibatch.
#. An accepted child runs every evaluation task: the validation pass. It serves when its mean score is above the
   served tree's.

.. figure:: ../assets/example-gepa-light.svg
   :alt: The ideas of GEPA at the steps of the loop. The agent runs a task with the served tree and reports the run with its score. Control: the report is the default report type. Samples: TraceSamples makes one trace of the run and its score. Control: jobs.py makes one job of one minibatch. Training, in job N: GEPA.run reflects on the minibatch and accepts a child that beats its parent. Evaluation, in the same job N: evaluation.py runs the validation pass and keeps the child by the mean score. Control commits the tree when it is kept, and the agent pulls it. Training, in job N+1: archive_for_job updates the archive and its Pareto fronts with the validation scores of job N.

The recipe (`recipes/gepa/ <../../recipes/gepa/recipe.py>`__) is four classes and a jobs class.
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ defines each class.

.. list-table::
   :header-rows: 1

   * - Attribute
     - GEPA's class
     - Written by
     - What it does in GEPA
   * - ``report``
     - ``ScoredRolloutReport``
     - Reef
     - A report holds the score of one run of the served tree
   * - ``samples``
     - ``TraceSamples``, with ``MinibatchJobData`` for the data of a job
     - Reef, and GEPA for the jobs class
     - One reported run becomes one trace: a task, a reply and a score. One job holds one minibatch:
       ``minibatch_size`` traces
   * - ``algorithm``
     - ``GEPA``
     - GEPA
     - ``run(job)`` selects a parent, asks a model to rewrite one text of it, and accepts the child when it
       beats the parent on the minibatch
   * - ``evaluation``
     - ``ValidationMeanPolicy``
     - GEPA
     - It runs the child on every evaluation task, and keeps the child when its mean score is above the served
       tree's

The recipe class names them (`recipe.py <../../recipes/gepa/recipe.py>`__):

.. code:: python

   # control: a report holds the score of one run of the served tree, and names the run by its references.
   report = ScoredRolloutReport
   # samples: one reported run becomes one trace with its score: one example of a minibatch. The feedback text
   # that reflection reads about the example is made later, in the job (feedback.py says why).
   samples = TraceSamples
   # samples, the data of one job: one minibatch. MinibatchJobData starts a job when minibatch_size runs wait,
   # and the job holds exactly those runs.
   jobs = MinibatchJobData
   # training: GEPA.run makes the job's tree. It first folds the validation of the job before into the archive
   # (the Pareto fronts). Then it samples a parent from the fronts, reflects on the minibatch to rewrite one
   # component of the parent, and accepts the child only when it scores strictly higher than the parent on the
   # minibatch.
   algorithm = GEPA
   # evaluation: GEPA's validation pass, in the same job after GEPA.run. ValidationMeanPolicy scores the child on
   # every evaluation task and keeps it when its mean score is above the served tree's.
   evaluation = ValidationMeanPolicy

Reef calls the classes in this order (the names are short):

.. code:: text

   # control, for each report of a run
   report = ScoredRolloutReport.from_dict(body)                 # 1. report

   # control, for each stored report
   trace = TraceSamples.make_sample(context)                    # 2. samples

   # control, when minibatch_size traces wait
   data = MinibatchJobData.make_job_data(traces, data_id)       #    samples, the data of a job

   # training service, job N
   GEPA.run(job)                                                # 3. algorithm: leaves the child as the job's tree
   evaluation = ValidationMeanPolicy.evaluate(child)            # 4. evaluation: the validation pass
   decision = ValidationMeanPolicy.decide(child, evaluation)    #    keep the child?

   # training service, job N+1
   GEPA.run(job)                                                # 3. first reads the scores of job N

The evaluation runs after ``GEPA.run``, so the next job's ``GEPA.run`` reads its scores.

1. The report (control)
~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``ScoredRolloutReport`` (`scored_rollout.py <../../reef/core/reports/scored_rollout.py>`__), from Reef.
**Implements:** one field, ``score``
(`definition <../developer-guide/write-a-recipe.rst#the-report-control>`__).

A client runs a training task with the served tree through Reef, and reports the run with its score. The report
names the run's model calls in ``references``. Control refuses a report without a score.

2. The samples (control)
~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``TraceSamples`` (`traces.py <../../reef/samples/traces.py>`__), from Reef. **Implements:**
``make_sample(context)`` (`definition <../developer-guide/write-a-recipe.rst#the-samples-control>`__).

Each report becomes one sample: the calls that it references, with the reported score. GEPA reads it as a trace:
a task, a reply and a score.

**The data of a job: one minibatch.** ``MinibatchJobData`` (`jobs.py <../../recipes/gepa/jobs.py>`__), written by
GEPA, is the attribute ``jobs``. It implements the constructor, and keeps the ``make_job_data(samples, data_id)``
of Reef's ``TraceJobData`` (`definition <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__).

A job must hold exactly one minibatch. The default ``TraceJobData`` starts a job for each trace, so
``MinibatchJobData`` gives it one size as both the most and the fewest traces of a job:

.. code:: python

   super().__init__(
       context, job_samples, job_samples, max_job_samples=max_job_samples, evaluation_split=evaluation_split
   )

The size is ``minibatch_size`` in ``recipe.config.evolution.method.config`` of the recipe file (default 3).

3. The algorithm (training): one GEPA iteration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``GEPA`` (`algorithm.py <../../recipes/gepa/algorithm.py>`__), written by GEPA. **Implements:**
``run(job)`` (`definition <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__).

The search continues from job to job in ``state/archive.json``, which Reef commits with each job. The archive holds
every candidate: the texts of an accepted tree, with one validation score for each evaluation task. ``run`` has
seven steps.

**Step 1: update the archive from the job before.** The last accepted child is pending: the evaluation scored it
after ``run`` returned. ``run`` reads the decision and the scores from the scenario's history
(``archive_for_job``). ``Archive.settle`` records the scores, and a kept child becomes the served candidate
(`archive.py <../../recipes/gepa/archive.py>`__):

.. code:: python

   pending = self.pending
   if pending is not None:
       self.record_validation(pending, candidate_scores)
       self.charge(len(candidate_scores) * repeats)
   if self.served is not None and self.candidates[self.served].val_scores is None:
       self.record_validation(self.served, served_scores)
   if selected and pending is not None:
       self.served = pending
   self.clear_pending()

**Step 2: check the budget.** Each scored run is one metric call. The search stops when the archive has spent
``max_metric_calls``:

.. code:: python

   if settings.max_metric_calls is not None and archive.metric_calls >= settings.max_metric_calls:
       reason = f"the budget of {settings.max_metric_calls} metric calls is spent"
       return self.finish(workspace, archive, reason, {"stopped": reason})

The count includes each validation pass and each minibatch of a parent and of a child.

**Step 3: select a parent from the Pareto front.** For each evaluation task, the front holds the candidates with
the best score on it. ``Archive.select_parent`` drops the candidates that others cover, then samples each one in
proportion to its number of fronts:

.. code:: python

   survivors = remove_dominated(self.fronts(), [self.mean_val(index) for index in range(len(self.candidates))])
   frequency: dict[int, int] = {}
   for task in sorted(survivors):
       for index in sorted(survivors[task]):
           frequency[index] = frequency.get(index, 0) + 1
   sampling = [index for index, count in frequency.items() for _ in range(count)]

So a candidate that is the best on one task only can still be a parent.

**Step 4: get the minibatch.** The job's traces are runs of the served tree. When the parent is the served
candidate, the traces are its minibatch and no run starts. Another parent runs the same tasks in the job
(``GEPA.minibatch``):

.. code:: python

   if parent == archive.served:
       archive.charge(len(traces))
       return [
           Example(task, trace.reply or "", 0.0 if trace.score is None else trace.score, trace.failure or "")
           for task, trace in traces
       ]
   tasks = [task for task, _ in traces]
   task_runs = services.evaluate(candidate_tree(head, archive.candidates[parent].texts), tasks)
   archive.charge(len(task_runs))

``services.evaluate`` runs a tree on tasks with the worker pool of the deployment file (``execution.evolution``)
and the scorer of the recipe file (``recipe.config.evolution.evaluation.scorer``).

**Step 5: rewrite one text.** The texts of the parent (rules, skills, commands) take turns. The reflection model
reads one text and a record for each example of the minibatch, and writes a new text:

.. code:: python

   prompt = render_prompt(parent_texts[component], reflective_dataset(minibatch, self.feedback))
   reflection = services.models.get(settings.reflection_model, services.models.served)
   reply = reflection.chat([{"role": "user", "content": prompt}])
   new_text = extract_new_text(reply)

The prompt is GEPA's own (`reflection_prompt.md <../../recipes/gepa/reflection_prompt.md>`__). A record holds the
task, the reply and a feedback text, which the job makes (`feedback.py <../../recipes/gepa/feedback.py>`__ says
why):

.. code:: python

   return [
       {
           INPUTS_KEY: example.task,
           OUTPUTS_KEY: example.output,
           FEEDBACK_KEY: example.error or feedback.feedback(example.task, example.output, example.score),
       }
       for example in minibatch
   ]

The feedback text is the whole signal of reflection, and the default ``Feedback`` class only restates the score.
When you can say why an answer is wrong, name your own class in ``recipe.config.evolution.method.config.feedback``
of the recipe file.

The child is the served tree with the new texts:

.. code:: python

   child_texts = {**parent_texts, component: new_text}
   child = candidate_tree(head, child_texts)

**Step 6: compare the child on the minibatch.** The child runs the minibatch. GEPA accepts it only when its total
score is strictly higher than the parent's:

.. code:: python

   parent_total, child_total = sum(record["parent_scores"]), sum(child_scores)
   if child_total <= parent_total:
       # The one ending GEPA counts as a spent iteration: a child that lost the minibatch comparison.
       archive.reject()
       archive.log_proposal(record)
       summary = f"the child scored {child_total:g} on the minibatch and its parent {parent_total:g}"
       return self.finish(workspace, archive, summary, record)

After a rejected child, the tree stays as it was. Reef skips the job: no evaluation and no new version.

**Step 7: add the candidate.** An accepted child joins the archive as pending, and becomes the job's tree:

.. code:: python

   record["accepted"] = True
   record["candidate"] = archive.add(child_texts, parent, child_scores, workspace.step)
   archive.log_proposal(record)
   workspace.write_tree(child)

Every ending of ``run`` writes the archive to ``state/`` (``GEPA.finish``).

4. The evaluation (training, after the method): the validation pass
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``ValidationMeanPolicy`` (`evaluation.py <../../recipes/gepa/evaluation.py>`__), written by GEPA.
**Implements:** ``setting_defaults``, and keeps the decision of Reef's ``ComparePolicy``
(`definition <../developer-guide/write-a-recipe.rst#the-evaluation-evaluation>`__).

When ``run`` leaves a child, ``evaluate`` runs it on every evaluation task. The served tree's scores usually come
from the score cache. ``decide`` keeps the child when its mean score is above the served tree's. The class fixes
one setting of ``ComparePolicy``, the statistic:

.. code:: python

   setting_defaults = MappingProxyType({"statistic": MEAN})

   def __init__(self, evaluator: HarnessCandidateEvaluator, *, statistic: str = MEAN, min_margin: float = 0.0):
       self.check_statistic(statistic)
       super().__init__(evaluator, statistic=statistic, min_margin=min_margin)

``ComparePolicy.decide`` pairs the runs of the two trees by task and repeat, and drops a pair when either run
failed. It rejects the child when no pair remains (`policy.py <../../reef/evaluation/harness/policy.py>`__):

.. code:: python

   means = PairedMeans.of(candidate_scores, current_scores)
   dropped = means.dropped
   metrics.update({"paired": means.paired, "dropped": dropped})
   difference = means.difference

It keeps the child when its mean exceeds the served tree's by more than ``min_margin``:

.. code:: python

   candidate_mean, current_mean = means.candidate_mean, means.current_mean
   metrics.update({"candidate_mean": candidate_mean, "current_mean": current_mean})
   selected = difference > self.min_margin

A run that completes without an answer scores 0; it is not a failed run. A rejected child still gets its scores in
the archive at the next job, and can be a parent. A kept tree becomes a new version. With the default activation
rule it serves, and a client pulls it with ``GET /reef/harness``.

Test it without a model
-----------------------

The tests run whole jobs with no model and no pi: a canned reply reflects, and a script is the agent:

.. code:: bash

   python -m pytest tests/recipes/gepa/test_gepa.py -q

- `test_gepa.py <../../tests/recipes/gepa/test_gepa.py>`__ runs one iteration through its two jobs.
- `test_gepa_fidelity.py <../../tests/recipes/gepa/test_gepa_fidelity.py>`__ checks that the ``gepa`` package and
  this recipe pick the same parents and candidates from one seed (when the package is installed).
- `test_gepa_aime_harness.py <../../tests/recipes/gepa/test_gepa_aime_harness.py>`__ tests the AIME example.

Train on other sources of runs
------------------------------

Every harness recipe can also take its runs from these two sources. Mount the recipe file again after you change
it.

**Unscored traffic.** In the recipe file, set ``pipeline.samples.module: reef.samples.traces:InferenceSamples``.
Each model call then becomes one trace without a score. To give explicit instructions, send a
`manual training request <../reference/http-api-training.rst#post-reef-train>`__.

**Uploaded tasks.** To train and evaluate on Harbor task directories:

#. In the recipe file, set:

   - ``recipe.config.evolution.evaluation.imported_tasks: true``
   - ``recipe.config.evolution.evaluation.scorer: reef.evaluation.harness:VerifierRewardScorer``
   - ``pipeline.jobs.module: reef.train.jobs.traces:TrainTaskJobData``

#. In the deployment file, set ``harness.executor: local``. Task directories need Docker.
#. `Upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__
   with a ``train`` or ``eval`` assignment, evaluation tasks first. Reef runs each train task once, in upload order.

To check either source, read ``GET /reef/harness/artifacts``: it has a row for each job. The page of a job shows
its request, patch, metrics and result.

Review a tree before it serves
------------------------------

The code of a tree runs with your privileges. To review each new version first:

#. In the recipe file, set ``activation.module: never``.
#. `Activate the versions that you accept <operate.rst#set-what-a-scenario-serves>`__. A version that does not
   serve shows ``active: false`` in ``GET /reef/scenarios/{scenario}/artifacts``.

``harness.state_dir`` in the deployment file holds the history of each scenario, with the runs and the traces of
clients. Protect it.

Limits
------

- **Text parts only.** GEPA rewrites the text files of the tree: the rules, the skills and the commands.
  ``components`` in the recipe file names the parts that it rewrites. The default is ``[rules, skill]``.
- **No merge.** Each child comes from one parent by reflection. GEPA's merge of two candidates is not implemented.
- **The archive is one job behind.** The last child of a search gets its validation scores in the archive only
  when one more job runs.
- **One policy and one job size.** ``GEPARecipe`` accepts only the policy ``compare`` with the statistic ``mean``,
  and only ``minibatch_size`` as the job size. For another policy or job size, set
  ``recipe.implementation: reef.recipe.harness:HarnessEvolutionRecipe`` and
  ``recipe.config.evolution.method: recipes.gepa:GEPA`` in the recipe file.
- **Traces that you trust.** The reflection prompt holds the text of the traces as it is. Use traffic that you
  trust, or the ``never`` activation rule, so that a person activates each version.

Next steps
----------

- `Example: SDFT <evolve-your-model.rst>`__: a recipe that trains weights.
- `Example: ReasoningBank <evolve-your-harness-memory.rst>`__: a recipe that builds a memory as skills.
- `The GEPA recipe <../../recipes/gepa/README.md>`__: its configuration and its measured results.
