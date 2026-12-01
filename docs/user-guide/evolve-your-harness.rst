Evolve a harness: the GEPA example
==================================

`GEPA <https://arxiv.org/abs/2507.19457>`__ improves the instruction texts of a program by reflection. It keeps
every candidate that it accepted, with the candidate's score on each validation task. In each iteration it takes
one candidate, shows a model how that candidate did on a few tasks, and asks the model to rewrite one text.
A new candidate that does better on those tasks is then scored on all the validation tasks.

On Reef, the program is an agent's harness tree, and the texts are its rules, skills and commands.
This page follows the GEPA recipe from the method's ideas to the class and the function that runs each one.
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ gives the contract of each class.

.. figure:: ../assets/example-gepa-light.svg
   :alt: The ideas of GEPA at the steps of the loop. The agent runs a task with the served tree and reports the run with its score. Control: the report is the default report type. Samples: TraceSamples makes one trace of the run and its score. Control: jobs.py makes one job of one minibatch. Training, in job N: GEPA.run reflects on the minibatch and accepts a child that beats its parent. Evaluation, in the same job N: evaluation.py runs the validation pass and keeps the child by the mean score. Control commits the tree when it is kept, and the agent pulls it. Training, in job N+1: archive_for_job updates the archive and its Pareto fronts with the validation scores of job N.

The method in seven ideas
-------------------------

#. **An archive of candidates.** A candidate is a set of named texts. GEPA keeps every candidate that it accepted,
   with the candidate's score on each validation task.
#. **A parent from the Pareto front.** For each validation task, the front holds the candidates with the best
   score on that task. GEPA samples the parent of an iteration from the fronts, and a candidate on more fronts is
   more likely. A candidate that is the best on one task only can thus still be a parent.
#. **A minibatch.** The parent runs a few training tasks. Each run gives an output, a score, and a feedback text
   that says what was wrong.
#. **Reflective mutation.** A reflection model reads one text of the parent and the records of the minibatch, and
   writes a new version of that text. The child is the parent with the new text. The texts of a candidate take
   turns.
#. **Acceptance on the minibatch.** The child runs the same tasks. GEPA accepts the child only when the sum of its
   scores is strictly higher than the parent's.
#. **The validation pass.** An accepted child runs every validation task. Its scores go into the archive, where
   they change the fronts. The result of the search is the candidate with the highest mean validation score.
#. **A budget.** Each scored run is one metric call. The search stops when it has spent its budget of metric
   calls.

Where each idea runs
--------------------

.. list-table::
   :header-rows: 1

   * - Idea
     - Service
     - Class
     - File
   * - A scored run of the served tree arrives
     - control
     - ``ScoredRolloutReport``
     - ``reef/core/reports/scored_rollout.py``
   * - One run is one example of a minibatch
     - samples
     - ``TraceSamples``
     - ``reef/samples/traces.py``
   * - One job is one minibatch
     - control
     - ``MinibatchJobData``
     - ``recipes/gepa/jobs.py``
   * - The budget
     - training, job N
     - ``GEPA.run``, ``Archive.charge``
     - ``recipes/gepa/algorithm.py``
   * - A parent from the Pareto front
     - training, job N
     - ``Archive.select_parent``
     - ``recipes/gepa/archive.py``
   * - The parent's minibatch
     - training, job N
     - ``GEPA.minibatch``
     - ``recipes/gepa/algorithm.py``
   * - Reflective mutation of one text
     - training, job N
     - ``GEPA.run``, ``reflective_dataset``, ``render_prompt``
     - ``recipes/gepa/algorithm.py``, ``feedback.py``, ``reflection.py``
   * - Acceptance on the minibatch
     - training, job N
     - ``GEPA.run``
     - ``recipes/gepa/algorithm.py``
   * - The validation pass
     - training, job N after ``GEPA.run``
     - ``ValidationMeanPolicy``
     - ``recipes/gepa/evaluation.py``
   * - The archive update with the validation scores
     - training, job N+1
     - ``archive_for_job``, ``Archive.settle``
     - ``recipes/gepa/algorithm.py``, ``archive.py``

The recipe class
----------------

The recipe class names the five classes (`recipes/gepa/recipe.py <../../recipes/gepa/recipe.py>`__):

.. code:: python

   # control: a report holds the score of one run of the served tree, and names the run by its references.
   report = ScoredRolloutReport
   # samples: one reported run becomes one trace with its score: one example of a minibatch. The feedback text
   # that reflection reads about the example is made later, in the job (feedback.py says why).
   samples = TraceSamples
   # control: one job is one minibatch. MinibatchJobData starts a job when minibatch_size runs wait, and the job
   # holds exactly those runs.
   jobs = MinibatchJobData
   # training: GEPA.run makes the job's tree. It first folds the validation of the job before into the archive
   # (the Pareto fronts). Then it samples a parent from the fronts, reflects on the minibatch to rewrite one
   # component of the parent, and accepts the child only when it scores strictly higher than the parent on the
   # minibatch.
   algorithm = GEPA
   # evaluation: GEPA's validation pass, in the same job after GEPA.run. ValidationMeanPolicy scores the child on
   # every evaluation task and keeps it when its mean score is above the served tree's.
   evaluation = ValidationMeanPolicy

1. A scored run arrives in a report (control)
---------------------------------------------

GEPA learns from runs of the served tree on training tasks. The client pulls the tree, runs a task with it through
Reef, and reports the model call of the run with the run's score. The driver of the AIME example does this for
each problem of a minibatch (`run.py <../../recipes/gepa/examples/aime/run.py>`__):

.. code:: python

   report(
       service,
       client,
       {"agent_record_id": f"gepa-{step}-{index}", "score": score, "references": [record.agent_record_id]},
   )

GEPA writes no report type of its own. It names ``ScoredRolloutReport``, the default of a harness recipe
(`scored_rollout.py <../../reef/core/reports/scored_rollout.py>`__):

.. code:: python

   @dataclass(frozen=True)
   class ScoredRolloutReport(ReportBase):
       """One rollout carrying a finite numeric score."""

       score: float

Control refuses a report without a score, with 400.

2. One run becomes one trace (samples service)
----------------------------------------------

GEPA writes no samples class either. The default ``TraceSamples`` makes one sample of each report: the calls that
the report references, as Reef served them, with the reported score
(`traces.py <../../reef/samples/traces.py>`__):

.. code:: python

   def make_sample(self, context: ReportContext) -> TrajectorySample:
       sample = make_trajectory(context.inferences, context.require_score(), context.report.payload.get("feedback"))
       task = reported_task(context.report.payload.get("metadata"))
       return sample if task is None else sample.with_metadata(task=task)

The sample is one example of a minibatch. ``GEPA.run`` reads it as a trace: a task, a reply and a score.

**The samples service does not make the feedback text.** GEPA's reflection reads a feedback text about each
example. The text is computed from one run alone, which is the work of the samples service in other recipes.
GEPA makes it in the job, for two reasons (`feedback.py <../../recipes/gepa/feedback.py>`__):

- A minibatch is the parent's runs. The samples service makes samples only of the runs that clients report, and
  those are runs of the served tree. When the parent is another candidate of the archive, the job itself runs the
  parent on the tasks, and no samples class reads those runs.
- The ``Feedback`` class is a setting of the method, ``evolution.method.config.feedback``. A driver may bind it to
  data that only its own process holds, as the AIME example does with the answers of its problems. A samples
  class is built from its own config, in the process of the samples service.

Step 5 of ``GEPA.run`` below makes the feedback text for every parent, in one place.

3. One job is one minibatch (control)
-------------------------------------

A GEPA iteration compares a parent and its child on one minibatch, so a job must hold exactly one minibatch.
The default jobs class of a harness recipe starts a job for each sample. GEPA names a class of its own,
``MinibatchJobData``: it starts a job when ``minibatch_size`` reported runs wait, and the job holds exactly those
runs. Its constructor gives one size to the default class as both ``buffer_size`` and ``job_samples``
(`jobs.py <../../recipes/gepa/jobs.py>`__):

.. code:: python

   super().__init__(
       context, job_samples, job_samples, max_job_samples=max_job_samples, evaluation_split=evaluation_split
   )

A deployment sets the size once, as ``minibatch_size`` in the method's config (the default is 3).
``GEPARecipe.stages`` gives that value to the jobs class (`recipe.py <../../recipes/gepa/recipe.py>`__):

.. code:: python

   # The stage's config takes the hyphen and the field spelling of a key; the size goes in once.
   config = {key: value for key, value in sample2job.config.items() if key.replace("-", "_") != "job_samples"}
   return replace(stages, sample2job=replace(sample2job, config={**config, "job_samples": minibatch_size}))

Reef refuses a deployment whose ``recipe.jobs.job-samples`` or ``recipe.jobs.buffer-size`` gives another size.

4. The algorithm (training service)
-----------------------------------

**One GEPA iteration on Reef runs in two jobs and three places:**

#. ``GEPA.run``, in job N, in the training service: the parent, the minibatch, the reflection, and the acceptance
   on the minibatch. An accepted child is the tree of the job.
#. ``ValidationMeanPolicy``, in the same job N, after ``run`` returns: the validation pass
   (`section 5 <#the-validation-pass-evaluation>`__).
#. ``archive_for_job``, at the start of ``GEPA.run`` in job N+1: the archive update with the validation scores of
   job N (`section 6 <#the-archive-update-training-service-the-next-job>`__).

A harness job on Reef has this order: the method makes a tree, and then Reef evaluates the tree. The method can
thus read the result of its validation pass only when the next job starts.

Reef calls ``run`` once for each job, with the job's workspace and services. The workspace holds the served tree
(``workspace.tree()``), the job's traces (``workspace.traces()``), the evaluation tasks (``workspace.tasks()``) and
the method's ``state/`` directory, which Reef commits with each job. GEPA keeps its whole search in one file
there, ``state/archive.json``.

``run`` has seven commented steps (`algorithm.py <../../recipes/gepa/algorithm.py>`__). Step 1 is the archive
update of the iteration before; section 6 shows it.

**Step 2: the budget.**

.. code:: python

   # Step 2, the budget. The search stops when the archive has spent its metric calls.
   if settings.max_metric_calls is not None and archive.metric_calls >= settings.max_metric_calls:
       reason = f"the budget of {settings.max_metric_calls} metric calls is spent"
       return self.finish(workspace, archive, reason, {"stopped": reason})

The archive counts the metric calls as GEPA does: the validation of the first tree, each minibatch of a parent and
of a child, and the validation of each accepted child. It counts a run that Reef took from its score cache too.

**Step 3: the parent.**

.. code:: python

   # Step 3, the selection. Sample a parent from the Pareto front of the archive (``Archive.select_parent``).
   if settings.trainset_size is None:
       parent = archive.take_parent(len(tasks))
   else:
       parent = int(archive.plan(settings.trainset_size, len(tasks), settings.minibatch_size)["parent"])

``Archive.fronts`` computes the front of each validation task from the stored scores
(`archive.py <../../recipes/gepa/archive.py>`__):

.. code:: python

   for index, scores in scored:
       for task, score in enumerate(scores):
           previous = best.get(task)
           if previous is None or score > previous:
               best[task] = score
               fronts[task] = {index}
           elif score == previous:
               fronts[task].add(index)

``Archive.select_parent`` first drops each candidate that other candidates cover on all its fronts. It then
samples one of the others. A candidate is in the list once for each front that holds it:

.. code:: python

   survivors = remove_dominated(self.fronts(), [self.mean_val(index) for index in range(len(self.candidates))])
   frequency: dict[int, int] = {}
   for task in sorted(survivors):
       for index in sorted(survivors[task]):
           frequency[index] = frequency.get(index, 0) + 1
   sampling = [index for index, count in frequency.items() for _ in range(count)]

With ``trainset_size``, the archive also plans the training tasks of the iteration in GEPA's order, so that a
driver can send exactly those tasks. The AIME example does.

**Step 4: the minibatch.**

.. code:: python

   # Step 4, the minibatch. Which runs make one step is control's concern: a job of ``GEPARecipe`` holds one
   # minibatch (``MinibatchJobData``). A request's job, and a deployment that names the method without the
   # recipe, can hold more runs, so the first ``minibatch_size`` of them are the minibatch.
   # A trace without a task (a request with no user prompt) is no example: there is nothing to run again.
   traces = [(task, trace) for trace in workspace.traces() if (task := trace.task)][: settings.minibatch_size]
   if not traces:
       reason = "the step's traces hold no task to run"
       return self.finish(workspace, archive, reason, {"skipped": reason})
   minibatch = self.minibatch(archive, parent, traces, services, head)
   if settings.skip_perfect_score and all(example.score >= settings.perfect_score for example in minibatch):
       reason = "the parent scored perfectly on the minibatch"
       return self.finish(workspace, archive, reason, {"skipped": reason})

The job's traces are runs of the served tree. When the parent is the served candidate, the traces are the
parent's minibatch, and the job starts no run. Another parent runs the same tasks in the job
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

``services.evaluate`` is Reef's: it runs a tree on tasks with the harness binary, the worker pool and the scorer
of the deployment's evaluation.

**Step 5: the reflective mutation.**

.. code:: python

   # Step 5, the reflective mutation. One component of the parent, round robin (``Archive.next_component``),
   # is rewritten by the reflection model from the minibatch's records (``reflection.py``).
   parent_texts = archive.candidates[parent].texts
   keys = sorted(parent_texts)
   if not keys:
       reason = "the served tree holds no evolvable file"
       return self.finish(workspace, archive, reason, {"skipped": reason})
   component = archive.next_component(parent, keys)
   # The feedback text of a record is computed from one run alone. That is the concern of the samples service;
   # ``feedback.py`` says why the training service computes it.
   prompt = render_prompt(parent_texts[component], reflective_dataset(minibatch, self.feedback))
   reflection = services.models.get(settings.reflection_model, services.models.served)
   reply = reflection.chat([{"role": "user", "content": prompt}])
   new_text = extract_new_text(reply)

A component is one text file of the tree: the rules, a skill or a command. Its name is the path of the file.
``reflective_dataset`` makes one record for each example of the minibatch
(`feedback.py <../../recipes/gepa/feedback.py>`__):

.. code:: python

   return [
       {
           INPUTS_KEY: example.task,
           OUTPUTS_KEY: example.output,
           FEEDBACK_KEY: example.error or feedback.feedback(example.task, example.output, example.score),
       }
       for example in minibatch
   ]

- The default ``Feedback`` class, ``ScoreFeedback``, only restates the score. A deployment that can say why an
  answer is wrong names its own class in ``evolution.method.config.feedback``, because this text is the whole
  signal that reflection gets.
- The prompt is GEPA's own, word for word
  (`reflection_prompt.md <../../recipes/gepa/reflection_prompt.md>`__).
- The reflection model is the model that the deployment declares as ``evolution.models.reflection``. Without it,
  the served model reflects.

The child is the served tree with the child's texts in place of its own:

.. code:: python

   child_texts = {**parent_texts, component: new_text}
   child = candidate_tree(head, child_texts)
   validation = services.check(child)

**Step 6: the acceptance on the minibatch.**

.. code:: python

   # Step 6, the acceptance on the minibatch. The child runs the parent's tasks, and only a strictly higher
   # sum of scores accepts it.
   task_runs = services.evaluate(child, [example.task for example in minibatch])
   archive.charge(len(task_runs))
   child_scores = task_scores([task_run.score.value for task_run in task_runs], repeats=1)
   record["child_scores"] = child_scores
   parent_total, child_total = sum(record["parent_scores"]), sum(child_scores)
   if child_total <= parent_total:
       # The one ending GEPA counts as a spent iteration: a child that lost the minibatch comparison.
       archive.reject()
       archive.log_proposal(record)
       summary = f"the child scored {child_total:g} on the minibatch and its parent {parent_total:g}"
       return self.finish(workspace, archive, summary, record)

``record`` is the record of the iteration: the parent, the component, and the scores of both sides on the
minibatch. It goes into the archive and into the job's notes.

**Step 7: the candidate.**

.. code:: python

   # Step 7, the candidate. The child joins the archive as the pending candidate and becomes the job's tree.
   # The validation pass is the evaluation's part (``ValidationMeanPolicy``), which runs after this method
   # returns; step 1 of the next job reads its result.
   record["accepted"] = True
   record["candidate"] = archive.add(child_texts, parent, child_scores, workspace.step)
   archive.log_proposal(record)
   workspace.write_tree(child)

Every ending of ``run`` writes the archive to ``state/`` and says what the iteration did (``GEPA.finish``).
When ``run`` leaves the tree as it was, Reef skips the job: the job has no evaluation and no new tree.
Reef keeps each model call of the job, with its prompt and its reply, in the job's ``calls.json``.

5. The validation pass (evaluation)
-----------------------------------

When ``run`` leaves a child, Reef evaluates the child in the same job. The recipe names the policy of that
evaluation. ``ValidationMeanPolicy`` scores the child on every evaluation task, and keeps it when its mean score
is above the served tree's. The evaluation tasks, ``evolution.evaluation.tasks``, are GEPA's validation set.

The class is Reef's ``ComparePolicy`` with one fixed setting, the statistic
(`evaluation.py <../../recipes/gepa/evaluation.py>`__):

.. code:: python

   setting_defaults = MappingProxyType({"statistic": MEAN})

   def __init__(self, evaluator: HarnessCandidateEvaluator, *, statistic: str = MEAN, min_margin: float = 0.0):
       self.check_statistic(statistic)
       super().__init__(evaluator, statistic=statistic, min_margin=min_margin)

``ComparePolicy.decide`` compares the two means (`policy.py <../../reef/evaluation/harness/policy.py>`__):

.. code:: python

   metrics.update({"candidate_mean": candidate_mean, "current_mean": current_mean})
   selected = candidate_mean - current_mean > self.min_margin

- **Where it runs.** The policy is a class of Reef's evaluation package. The training service builds it for each
  job and calls it after ``run`` returns. The runs of the tasks go to the worker pool of the deployment
  (``execution.evolution``).
- **The served tree's scores** usually come from the score cache of the scenario's history, so they are the scores
  that the tree was validated with.
- **The decision selects the tree that serves.** It does not select the candidates of the archive: a child that
  the policy rejects keeps its validation scores in the archive, and can still be a parent.

Control commits a kept tree as a new version. With the default activation rule the version serves, and a client
pulls it with ``GET /reef/harness``.

6. The archive update (training service, the next job)
------------------------------------------------------

Step 1 of ``GEPA.run`` belongs to the iteration before
(`algorithm.py <../../recipes/gepa/algorithm.py>`__):

.. code:: python

   # Step 1, the archive update of the iteration before this one. The evaluation of the job that proposed the
   # pending candidate was its validation pass: its scores join the archive, and with them the Pareto fronts.
   archive = archive_for_job(
       path.read_text(encoding="utf-8") if path.is_file() else None,
       workspace.history(),
       tasks,
       texts_of(head, get_adapter(str(workspace.host()["adapter"])).layout, settings.components),
       # The evaluation's runs per task and tree: 0 without a scorer, and GEPA's count needs at least 1.
       repeats=max(1, workspace.evaluation_repeats()),
       rng_seed=settings.seed,
   )

``archive_for_job`` reads the committed archive. It then reads the decision of the pending candidate's job from
the scenario's history, with the scores of both trees on the evaluation tasks:

.. code:: python

   archive = Archive.from_state(None if text is None else json.loads(text), rng_seed=rng_seed)
   if archive.pending_step is not None:
       decision = history.decision(archive.pending_step)
       if decision is None:
           archive.clear_pending()
       else:
           archive.settle(
               task_scores(history.scores(decision.tree, tasks, repeats=repeats), repeats=repeats),
               task_scores(history.scores(decision.head, tasks, repeats=repeats), repeats=repeats),
               decision.selected,
               repeats=repeats,
           )

``Archive.settle`` gives the pending candidate its validation scores, charges the validation pass to the budget,
and makes the candidate the served one when the policy kept it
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

The fronts are computed from the stored scores, so they change with this update. Step 3 then samples the next
parent from the new fronts.

Run it
------

The example runs GEPA on AIME math problems, as the GEPA project's own example does: it evolves the system prompt
of a pi agent, ``rules.md``. It needs no GPU. It needs:

- the pi harness, version 0.84.2, as ``REEF_PI_BINARY``;
- ``OPENAI_API_KEY``. A live run calls two paid models: ``gpt-4.1-mini-2025-04-14`` solves the problems, and
  ``gpt-5-2025-08-07`` reflects;
- network access to Hugging Face. The driver loads the AIME problems with the ``datasets`` package, at pinned
  revisions.

The example does not use ``reef serve``. Its driver, `run.py <../../recipes/gepa/examples/aime/run.py>`__, loads
the deployment file, fills ``evolution.evaluation.tasks`` with the 45 validation problems, and starts a Reef server
in its own process. The driver is also the client: it runs each minibatch as pi runs through that server, and
reports each score.

The ``recipe`` section of the deployment file
(`gepa.yaml <../../recipes/gepa/examples/aime/gepa.yaml>`__) selects the recipe. It names no method class, no jobs
class and no policy, because the recipe class names them:

.. code:: yaml

   recipe:
     implementation: recipes.gepa.recipe:GEPARecipe

     config:
       evolution:
         adapter: pi
         # The harness binary the evaluation tasks run headless, from the environment.
         binary: ${REEF_PI_BINARY}
         # The first tree, beside this file: rules.md is the quickstart's system
         # prompt and the only evolvable file; config/primary.json (Pi starts with
         # no built-in tools, one model call per problem) and the extension that
         # makes the rules Pi's whole system prompt reproduce the quickstart's
         # request envelope and never change. run.py resolves the path.
         seed: seed
         # The scenario's history (every candidate, run and decision) and its
         # step records. A resumed run reads the history from here.
         state_dir: ${REEF_WORK}/harness
         models:
           # GEPA's reflection model. The key stays out of this file and out of every
           # published tree; only the named environment variable carries it.
           reflection:
             url: https://api.openai.com
             model: gpt-5-2025-08-07
             api_key_env: OPENAI_API_KEY
         method:
           config:
             # The archive is the method's state/archive.json, which Reef commits
             # with each step: the candidates, their validation vectors and the
             # metric-call count a resumed run continues from. run.py sets seed from
             # --seed and trainset_size to the pinned training split, so each
             # iteration walks GEPA's own minibatch order.
             # The minibatch size is also the size of a job: the third report
             # closes the minibatch and starts the step. Both correct and incorrect
             # transcripts contribute to reflection.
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
         evaluation:
           # The validation set, which the evaluation scores every candidate on.
           # Left empty here because it is data, not configuration: run.py fills it
           # with the 45 validation problems from the pinned split before build_recipe.
           tasks: []
           # The quickstart's containment score over one run, in the harness/
           # package. run.py binds this scorer and the feedback hook to a
           # serializable answer and context snapshot after it builds the recipe.
           scorer: harness.aime:AIMEAnswerScorer

Check the setup first. The dry run checks the pi version and the pinned problems, loads the recipe from the
deployment file, and prints its plan as JSON. It calls no model:

.. code:: bash

   cd recipes/gepa/examples/aime
   uv pip install -e .
   REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run

Then run the search:

.. code:: bash

   export OPENAI_API_KEY=...
   REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh

A live run is about 150 search runs and the validation passes, and then 300 test runs.
``REEF_GEPA_WORKERS`` is the count of runs at once; the default is 128 worker processes.

In each round, the driver pulls the served tree, runs the three problems of the minibatch, and reports the three
scores. The third report starts the job. The driver prints one line for each round:

.. code:: python

   print(f"round {step}: {calls}/{budget} metric calls, {len(search_archive.candidates)} candidates")

When the budget is spent, the driver scores the first tree and the served tree on 150 test problems. It prints
both scores, and writes them with the validation means to ``work/summary.json``.

The repository keeps the records of two runs of this recipe, with the seeds 0 and 1. The first tree scored 26.67%
and 24.00% on the test problems, and the served tree 46.67% and 36.00%. Both runs predate the current driver.
`The AIME example <../../recipes/gepa/examples/aime/README.md#the-validation-contract>`__ compares them with the
GEPA project's own optimizer.

Test it without a model
-----------------------

The recipe's tests run whole jobs on Reef's harness backend with no model and no pi: a canned reply is the
reflection model, a script that answers with its rules is the agent, and the scorer gives 1 when the rules hold a
marker. This test runs one GEPA iteration through its two jobs
(`test_gepa.py <../../tests/recipes/gepa/test_gepa.py>`__). A ``step`` of the test is one job. Job 1 proposes a
child and validates it:

.. code:: python

   def test_a_step_reflects_on_the_served_trees_traces_and_the_next_step_settles_its_validation(
       tmp_path: Path,
   ) -> None:
       reflector = FakeChat()
       backend, artifacts = gepa_backend(tmp_path, RULES_ONLY, reflector=reflector)
       first = step(backend, 1, HarnessState().to_json(), sample("a1", 0.0))

       # The served tree's traces are the parent's minibatch, graded by the feedback hook: only the child ran.
       assert first.metrics["method_runs"] == 1
       (prompt,) = reflector.prompts
       assert f"## Inputs\n{TASK}" in prompt and "## Generated Outputs\n4" in prompt
       assert "## Feedback\nThis response scored 0.000." in prompt
       notes = first.metrics["method_notes"]
       assert (notes["parent"], notes["component"], notes["parent_scores"], notes["child_scores"]) == (
           0,
           "rules.md",
           [0.0],
           [1.0],
       )
       assert notes["accepted"] is True and notes["candidate"] == 1
       # GEPA's count: the seed's validation (2 tasks), the served minibatch (1, from the traces) and the child's (1).
       assert notes["metric_calls"] == 4
       # The child is the step's candidate, and its validation mean beats the seed's.
       assert first.metrics["selected"] is True and first.metrics["patch"] == {"rules.md": REFLECTED}
       archive = archive_of(first)
       assert (archive.pending, archive.pending_step) == (1, 1)

Job 2 starts with the archive update of job 1:

.. code:: python

   artifacts.publish("r1", HarnessTree.read(first.artifact.local_path))
   second = step(backend, 2, first.state, sample("a2", 1.0))
   # The next step folds the validation in from the history; the task that could not run is a zero, not a gap.
   settled = archive_of(second)
   assert (settled.served, settled.pending) == (1, None)
   assert (settled.candidates[1].val_scores, settled.candidates[0].val_scores) == ([1.0, 0.0], [0.0, 0.0])

The test proves that the child of job 1 is pending in the archive that job 1 commits, and that it gets its
validation scores and becomes the served candidate only when job 2 runs.

Two more files test the recipe against the GEPA project's code and against the example:

- `test_gepa_fidelity.py <../../tests/recipes/gepa/test_gepa_fidelity.py>`__ runs the ``gepa`` package and this
  recipe from one seed, when the package is installed. It requires the same candidates, parents, minibatches and
  validation means at each iteration.
- `test_gepa_aime_harness.py <../../tests/recipes/gepa/test_gepa_aime_harness.py>`__ tests the AIME example with
  no model and no pi: its scorer, its feedback text, and the driver's reports to the embedded server.

Other sources of runs
---------------------

The steps above are GEPA's. These two settings belong to every harness recipe.

**Live sessions.** A step starts after each scored report (``recipe.jobs.job-samples`` defaults to 1). For unscored
traffic, set ``pipeline.record2sample.module: reef.samples.traces:InferenceSamples``. For explicit instructions, send a
`manual training request <../reference/http-api-training.rst#post-reef-train>`__.
To check it, ``GET /reef/harness/artifacts`` lists a new step after a report.

**Uploaded tasks.** To train and evaluate on Harbor task directories, set
``recipe.config.evolution.evaluation.imported_tasks: true`` with the scorer
``reef.evaluation.harness:VerifierRewardScorer``, and name the jobs class
``reef.train.sample2job.traces:TrainTaskJobData`` in ``pipeline.sample2job.module``.
`Upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ with the scenario and a
``train`` or ``eval`` assignment, evaluation tasks first: the first train task can start a step. Reef runs each train
task once, in upload order. Task directories need Docker, ``evolution.executor: local``, and an adapter that installs
with npm, uv or git. Containers reach Reef at ``evolution.evaluation.agent_host`` (default ``host.docker.internal``;
on Linux, map it to the host gateway). To check it, a step page shows the request, patch, metrics and result.

Review a tree before it serves
------------------------------

Tree code runs with your privileges. To review new artifacts first, set ``activation.module: never`` and
`activate the ones you accept <operate.rst#set-what-a-scenario-serves>`__; an inactive artifact can still be the next
training start. ``evolution.state_dir`` keeps runs and client traces unpruned: protect it.
To check it, a new artifact shows ``active: false`` in ``GET /reef/scenarios/{scenario}/artifacts``.

Limits
------

- **Text parts only.** GEPA on Reef rewrites the text files of the tree: the rules, the skills and the commands.
  It does not change tool code, config or any other file. ``components`` names the parts that it may rewrite; the
  default is ``[rules, skill]``.
- **No merge.** GEPA's merge, the crossover of two candidates, is not implemented. Each child comes from one
  parent by reflection.
- **The archive is one job behind.** The last child of a search gets its validation scores in the archive only
  when one more job runs.
- **Two means of one validation pass.** The policy's mean leaves out a run that failed. The archive reads a
  failed run as 0. The two means differ when a run fails.
- **One policy and one job size.** ``GEPARecipe`` refuses ``evolution.evaluation.statistic: wins``, the policies
  ``floor`` and ``none``, and a job size that is not ``minibatch_size``. For another policy or job size, use
  ``reef.recipe.harness:HarnessEvolutionRecipe`` with ``evolution.method: recipes.gepa:GEPA``.
- **Traces that you trust.** The reflection prompt is GEPA's, word for word, so it holds the text of the traces
  without a fence. Use traffic that you trust, or the ``never`` activation rule, so that a person activates each
  tree.

Next steps
----------

- `Example: SDFT <evolve-your-model.rst>`__: a recipe that trains weights.
- `Example: ReasoningBank <evolve-your-harness-memory.rst>`__: a recipe that builds a memory as skills.
- `The GEPA recipe <../../recipes/gepa/README.md>`__: its configuration and its measured results.
