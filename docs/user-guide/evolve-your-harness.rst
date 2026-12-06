Evolve a harness: the GEPA example
==================================

`GEPA <https://arxiv.org/abs/2507.19457>`__ improves the instruction texts of a program by reflection. On Reef, the
program is an agent's harness tree, and the texts are its rules, skills and commands. One GEPA iteration:

1. Take a tree that GEPA made before: the parent.
2. Show a model how the parent did on a few tasks, the minibatch. The model rewrites one text: the child.
3. Accept the child when it scores higher than the parent on the minibatch.
4. Run the accepted child on every evaluation task: the validation pass. The child serves when its mean score is
   above the served tree's.

This page shows the four classes of the GEPA recipe (`recipes/gepa/ <../../recipes/gepa/recipe.py>`__).
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ defines each base class.

.. figure:: ../assets/example-gepa-light.svg
   :alt: The ideas of GEPA at the steps of the loop. The agent runs a task with the served tree and reports the run with its score. Control: the report is the default report type. Samples: TraceSamples makes one trace of the run and its score. Control: jobs.py makes one job of one minibatch. Training, in job N: GEPA.run reflects on the minibatch and accepts a child that beats its parent. Evaluation, in the same job N: evaluation.py runs the validation pass and keeps the child by the mean score. Control commits the tree when it is kept, and the agent pulls it. Training, in job N+1: archive_for_job updates the archive and its Pareto fronts with the validation scores of job N.

The four classes
----------------

.. list-table::
   :header-rows: 1

   * - Step
     - GEPA's class
     - Written by
     - What it does in GEPA
   * - 1. Report
     - ``ScoredRolloutReport``
     - Reef
     - A report holds the score of one run of the served tree
   * - 2. Samples
     - ``TraceSamples``, and ``MinibatchJobData`` as ``jobs``
     - Reef, and GEPA for ``jobs``
     - One reported run is one trace. One job holds one minibatch: ``minibatch_size`` traces
   * - 3. Algorithm
     - ``GEPA``
     - GEPA
     - ``run(job)`` picks a parent, rewrites one of its texts, and accepts the child when it beats the parent on the
       minibatch
   * - 4. Evaluation
     - ``ValidationMeanPolicy``
     - GEPA
     - Runs the child on every evaluation task, and keeps it when its mean score is above the served tree's

The recipe class (`recipe.py <../../recipes/gepa/recipe.py>`__):

.. code:: text

   @dataclass(frozen=True)
   class GEPARecipe(HarnessEvolutionRecipe):
       name: str = field(default="gepa", kw_only=True)
       report = ScoredRolloutReport          # a report holds the score of one run
       samples = TraceSamples                # one reported run is one trace
       jobs = MinibatchJobData               # one job is one minibatch
       algorithm = GEPA                      # one GEPA iteration
       evaluation = ValidationMeanPolicy     # the validation pass

In a harness recipe, the algorithm and the evaluation run in the same training job: first ``GEPA.run``, then the
policy. So ``GEPA.run`` reads the validation scores of job N when job N+1 starts:

.. code:: text

   # control, for each report
   report = ScoredRolloutReport.from_dict(body)               # 1. report

   # samples service, for each stored report
   trace = TraceSamples.make_sample(context)                  # 2. samples

   # control, when minibatch_size traces wait
   data = MinibatchJobData.make_job_data(traces, data_id)     #    one job: one minibatch

   # training service, job N
   GEPA.run(job)                                              # 3. algorithm: leaves the child as the job's tree
   decision = ValidationMeanPolicy.decide(child, scores)      # 4. evaluation: the validation pass

   # training service, job N+1
   GEPA.run(job)                                              # 3. first reads the scores of job N

1. Report
---------

GEPA uses ``ScoredRolloutReport`` (`scored_rollout.py <../../reef/core/reports/scored_rollout.py>`__), which Reef
has (`definition <../developer-guide/write-a-recipe.rst#the-report>`__). It has one required field, ``score``.

**Data.** A client pulls the served tree, runs a training task with it through Reef, and reports the run with its
score. The report's ``references`` name the model calls of the run.

**Notes**

- Control refuses a report without a score (400).

2. Samples
----------

GEPA uses ``TraceSamples`` (`traces.py <../../reef/samples/traces.py>`__), which Reef has
(`definition <../developer-guide/write-a-recipe.rst#the-samples>`__). It makes one sample of each report: the calls that
the report references, as Reef served them, with the reported score.

**Data.** In the job, the method reads each sample as a ``Trace`` (``workspace.traces()``,
`workspace.py <../../reef/train/harness_backend/workspace.py>`__):

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``task``
     - The last user prompt of the run
   * - ``reply``
     - The final assistant text, or None
   * - ``score``
     - The reported score, or None
   * - ``feedback``
     - The client's feedback text, or None
   * - ``failure``
     - Why a run that the job rolled out failed. None for a reported run

**Notes**

- Reflection also reads a feedback text about each example. The method makes that text in the job, not in the
  samples class (`feedback.py <../../recipes/gepa/feedback.py>`__ says why).

The job data: one minibatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~

GEPA writes ``MinibatchJobData`` (`jobs.py <../../recipes/gepa/jobs.py>`__), a subclass of Reef's ``TraceJobData``.
It keeps ``make_job_data`` (`the job data <../developer-guide/write-a-recipe.rst#the-job>`__) and changes only
the constructor.

**Rules**

- A GEPA iteration compares a parent and its child on one minibatch, so one job holds exactly one minibatch.
  ``TraceJobData`` by default starts a job for each trace.
- ``MinibatchJobData`` starts a job when ``job_samples`` traces wait. It gives that one size to ``TraceJobData`` as
  the most traces of a job and as the fewest:

.. code:: python

   super().__init__(
       context, job_samples, job_samples, max_job_samples=max_job_samples, evaluation_split=evaluation_split
   )

**Notes**

- The recipe file sets the size once, as ``minibatch_size`` in ``recipe.config.evolution.method.config``. The
  default is 3. ``GEPARecipe.stages`` gives it to the jobs class as ``job_samples``.
- A ``recipe.jobs.job-samples`` or ``recipe.jobs.buffer-size`` with another value is refused.

3. Algorithm
------------

GEPA writes ``GEPA`` (`algorithm.py <../../recipes/gepa/algorithm.py>`__), a ``HarnessAlgorithm``. It implements
``run(job)`` (`definition <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__).

**Data.** The search continues from job to job, so GEPA keeps it in the method's state:

.. list-table::
   :header-rows: 1

   * - Path in ``job.workspace``
     - GEPA reads or writes
   * - ``harness/``
     - The served tree. GEPA writes the child here when it accepts one
   * - ``material/``
     - The job's traces: the minibatch of the served tree
   * - ``state/archive.json``
     - The archive. Reef commits it with each job. It holds every candidate: the texts of a tree that GEPA accepted,
       its parent, and its validation scores, one for each evaluation task (``evolution.evaluation.tasks``)

``run`` has seven steps. The code has a comment for each one.

**Step 1: read the validation of the job before.** The archive can hold a pending candidate: a child that the job
before accepted, with no validation scores yet. ``archive_for_job`` reads the policy's decision and the scores of
both trees from the scenario's history. ``Archive.settle`` gives the pending candidate its scores. When the policy
kept the child, it becomes the served candidate (`archive.py <../../recipes/gepa/archive.py>`__).

**Step 2: check the budget.** Each scored run is one metric call. The search stops when the archive has spent
``max_metric_calls``. The archive counts the validation of the first tree, each minibatch of a parent and of a
child, and the validation of each accepted child.

**Step 3: pick a parent from the Pareto front.** For each evaluation task, the front holds the candidates with the
best score on that task. ``Archive.select_parent`` drops each candidate that others cover on all its fronts. It then
samples one of the rest. A candidate on more fronts is more likely. A candidate that is the best on one task only
can still be a parent:

.. code:: python

   survivors = remove_dominated(self.fronts(), [self.mean_val(index) for index in range(len(self.candidates))])
   frequency: dict[int, int] = {}
   for task in sorted(survivors):
       for index in sorted(survivors[task]):
           frequency[index] = frequency.get(index, 0) + 1
   sampling = [index for index, count in frequency.items() for _ in range(count)]

**Step 4: score the parent on the minibatch.** The traces are runs of the served tree. When the parent is the served
candidate, the traces give its scores, and the job starts no run. Another parent runs the same tasks with
``services.evaluate``: Reef runs a tree on tasks with the worker pool of the deployment file
(``execution.evolution``) and the scorer of the recipe file (``recipe.config.evolution.evaluation.scorer``).

**Step 5: rewrite one text.** The method takes one text of the parent: the rules, a skill or a command. The texts
take turns. A reflection model reads the text and one record for each example, and writes a new text:

.. code:: python

   prompt = render_prompt(parent_texts[component], reflective_dataset(minibatch, self.feedback))
   reflection = services.models.get(settings.reflection_model, services.models.served)
   reply = reflection.chat([{"role": "user", "content": prompt}])
   new_text = extract_new_text(reply)

A record holds the task, the reply, and a feedback text: the run's failure, or the text of the ``Feedback`` class.
The prompt is GEPA's own (`reflection_prompt.md <../../recipes/gepa/reflection_prompt.md>`__). The child is the
served tree with the parent's texts and the new text.

**Step 6: accept or reject on the minibatch.** The child runs the minibatch tasks. The method accepts it only when
the sum of its scores is strictly higher than the parent's:

.. code:: python

   parent_total, child_total = sum(record["parent_scores"]), sum(child_scores)
   if child_total <= parent_total:
       # The one ending GEPA counts as a spent iteration: a child that lost the minibatch comparison.
       archive.reject()
       archive.log_proposal(record)
       summary = f"the child scored {child_total:g} on the minibatch and its parent {parent_total:g}"
       return self.finish(workspace, archive, summary, record)

After a rejected child, the tree does not change, so Reef skips the job: no evaluation and no new version.

**Step 7: keep the candidate.** An accepted child joins the archive as the pending candidate and becomes the job's
tree:

.. code:: python

   record["accepted"] = True
   record["candidate"] = archive.add(child_texts, parent, child_scores, workspace.step)
   archive.log_proposal(record)
   workspace.write_tree(child)

**Notes**

- Every ending of ``run`` writes the archive to ``state/`` (``GEPA.finish``).
- The reflection model is ``harness.models.reflection`` of the deployment file. Without it, the served model
  reflects.
- The feedback text is the whole signal that reflection gets. The default ``Feedback`` class only restates the
  score. When you can say why an answer is wrong, name your own class in
  ``recipe.config.evolution.method.config.feedback``.
- ``components`` names the texts that GEPA may rewrite. The default is ``[rules, skill]``.

4. Evaluation
-------------

GEPA writes ``ValidationMeanPolicy`` (`evaluation.py <../../recipes/gepa/evaluation.py>`__). It is Reef's
``ComparePolicy`` with one fixed setting, the statistic ``mean``. It reads the scores of the child and of the served
tree (`definition <../developer-guide/write-a-recipe.rst#the-evaluation>`__).

.. code:: python

   setting_defaults = MappingProxyType({"statistic": MEAN})

**Rules**

- The training service calls the policy in the same job, after ``run`` leaves a child.
- The policy runs the child on every evaluation task. The served tree's scores usually come from the score cache of
  the scenario's history.
- It pairs the runs of the two trees by task and repeat (``PairedMeans``), and drops a pair when either run failed.
  It keeps the child when the child's paired mean exceeds the served tree's by more than ``min_margin``
  (`policy.py <../../reef/evaluation/harness/policy.py>`__):

.. code:: python

   candidate_mean, current_mean = means.candidate_mean, means.current_mean
   metrics.update({"candidate_mean": candidate_mean, "current_mean": current_mean})
   selected = difference > self.min_margin

**Data.** The decision's metrics hold ``paired``, ``dropped``, ``candidate_mean`` and ``current_mean``.

**Notes**

- With no complete pair, the policy rejects the child.
- A run that completes without an answer scores 0. It is not a failed run.
- A rejected child still gets its validation scores in the archive, in step 1 of the next job, and can be a parent.
- Control commits a kept tree as a new version. With the default activation rule it serves, and a client pulls it
  with ``GET /reef/harness``.
- ``GEPARecipe`` refuses another policy or statistic.

Run it
------

The example runs GEPA on AIME math problems. It evolves the system prompt of a pi agent, ``rules.md``. It needs no
GPU. It needs:

- the pi harness, version 0.84.2, as ``REEF_PI_BINARY``;
- ``OPENAI_API_KEY``. A live run calls two paid models: ``gpt-4.1-mini-2025-04-14`` solves the problems, and
  ``gpt-5-2025-08-07`` reflects;
- network access to Hugging Face, where the driver loads the problems.

The driver, `run.py <../../recipes/gepa/examples/aime/run.py>`__, starts a Reef server in its own process from the
deployment file (`serve.yaml <../../recipes/gepa/examples/aime/serve.yaml>`__) and the recipe file beside it. It is
also the client: it runs each minibatch as pi runs through that server and reports each score.

The recipe file (`recipe.yaml <../../recipes/gepa/examples/aime/recipe.yaml>`__) selects
``recipes.gepa.recipe:GEPARecipe`` and sets the method under ``recipe.config.evolution.method.config``:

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

``recipe.config.evolution.evaluation.tasks`` is empty in the file. The driver fills it with 45 validation problems.

Check the setup first. The dry run checks the pi version and the problems, loads the recipe, and prints its plan. It
calls no model:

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

Notes
-----

**Test without a model.** The tests run whole jobs on Reef's harness backend, with a canned reflection reply and a
script as the agent (`test_gepa.py <../../tests/recipes/gepa/test_gepa.py>`__). One test runs an iteration through
its two jobs: job 1 accepts a child and the policy keeps it, and job 2 gives the child its validation scores and
makes it the served candidate.

.. code:: bash

   python -m pytest tests/recipes/gepa/test_gepa.py -q

`test_gepa_fidelity.py <../../tests/recipes/gepa/test_gepa_fidelity.py>`__ runs the ``gepa`` package and this recipe
from one seed, when the package is installed, and requires the same parents and candidates at each iteration.

**Other sources of runs.** Every harness recipe can also learn from these:

- Unscored traffic: set ``pipeline.samples.module: reef.samples.traces:InferenceSamples`` in the recipe file and
  mount it again. Each model call becomes one trace without a score. To give explicit instructions, send a
  `manual training request <../reference/http-api-training.rst#post-reef-train>`__.
- Uploaded tasks: set ``recipe.config.evolution.evaluation.imported_tasks: true``,
  ``recipe.config.evolution.evaluation.scorer: reef.evaluation.harness:VerifierRewardScorer`` and
  ``pipeline.jobs.module: reef.train.jobs.traces:TrainTaskJobData``. Then
  `upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ with
  a ``train`` or ``eval`` assignment, evaluation tasks first. They need Docker and ``harness.executor: local``.
- ``GET /reef/harness/artifacts`` has a row for each job. The page of a job shows its request, patch, metrics and
  result.

**Review a tree before it serves.** The code of a tree runs with your privileges. To review each new version, set
``activation.module: never`` in the recipe file and
`activate the versions that you accept <operate.rst#set-what-a-scenario-serves>`__. The reflection prompt holds the
trace text as it is, so use traffic that you trust or this rule. ``harness.state_dir`` of the deployment file holds
the runs and traces of clients: protect it.

**Limits.**

- GEPA rewrites only the text files of the tree.
- GEPA's merge of two candidates is not implemented. Each child comes from one parent.
- The archive is one job behind: the last child gets its validation scores only when one more job runs.
- ``GEPARecipe`` takes only the policy ``compare`` with ``mean``, and only ``minibatch_size`` as the job size. For
  another, use ``reef.recipe.harness:HarnessEvolutionRecipe`` with ``recipe.config.evolution.method: recipes.gepa:GEPA``.

**More.** `Evolve a model <evolve-your-model.rst>`__ trains weights with SDFT.
`ReasoningBank <evolve-your-harness-memory.rst>`__ builds a memory as skills.
`The GEPA recipe <../../recipes/gepa/README.md>`__ has its configuration and its measured results.
