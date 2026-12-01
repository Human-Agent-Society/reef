Evolve a harness: the ReasoningBank example (memory)
===================================================

`ReasoningBank <https://arxiv.org/abs/2509.25140>`__ gives an agent a memory that the agent builds from its own
runs, without ground truth. After each run, a model judges whether the run succeeded. A model then writes short
memory items from the run: strategies from a success, and lessons from a failure. On a later task, the agent
reads the items that fit the task.

On Reef, each memory item is one skill of the agent's harness tree.
This page follows the ReasoningBank recipe from the method's ideas to the class and the function that runs each
one. `Write a recipe <../developer-guide/write-a-recipe.rst>`__ gives the contract of each class.

.. figure:: ../assets/example-reasoning-bank-light.svg
   :alt: The ideas of ReasoningBank at the steps of the loop. The agent runs a task and calls the model through Reef. Inference stores each call. Samples: samples.py makes one sample of a finished run; no client reports. Control: one run is one job, the default job data. Training: algorithm.py labels the run with the judge and extracts memory items with the extractor, and memory.py writes one skill for each item. Evaluation: the default policy keeps the tree, and no task runs. Control commits the tree. The agent pulls the tree, and opens the skills that fit its task.

The method in five ideas
------------------------

#. **Learn from each finished run.** When the agent finishes a task, the whole run is the material: the task, the
   agent's steps and its final reply. The method needs no reference answer.
#. **Label the run.** A run is a success or a failure. A judge model reads the run and decides.
#. **Extract memory items.** An extractor model writes a few items from the run. An item has a title, one
   sentence that says when it applies, and a short content. A success gives strategies to use again, and a failure
   gives lessons that prevent the same failure.
#. **Add the items to the memory.** The new items join the memory, which grows with each run.
#. **Retrieve the items that fit.** On a new task, the agent gets the items of the memory that fit the task.

Where each idea runs
--------------------

.. list-table::
   :header-rows: 1

   * - Idea
     - Service
     - Class
     - File
   * - A finished run is one sample
     - samples
     - ``RunSamples``
     - ``recipes/reasoning_bank/samples.py``
   * - One run starts one job
     - control
     - ``TraceJobData``
     - ``reef/train/sample2job/traces.py``
   * - Label the run
     - training
     - ``ReasoningBank.label``
     - ``recipes/reasoning_bank/algorithm.py``, ``prompts/judge.md``
   * - Extract memory items
     - training
     - ``ReasoningBank.extract``
     - ``recipes/reasoning_bank/algorithm.py``, ``prompts/extract.md``
   * - Add the items to the memory
     - training
     - ``screen``, ``consolidate``
     - ``recipes/reasoning_bank/algorithm.py``
   * - Serve each item as a skill
     - training
     - ``MemoryItem.skill``, ``skills_tree``
     - ``recipes/reasoning_bank/memory.py``
   * - Keep every valid tree
     - training, after the method
     - ``NoEvaluationPolicy``
     - ``reef/evaluation/harness/policy.py``
   * - Retrieve the items that fit
     - None: the agent's harness does it
     - None
     - None: no code of Reef or of the recipe

The recipe class
----------------

The recipe class names the five classes
(`recipes/reasoning_bank/recipe.py <../../recipes/reasoning_bank/recipe.py>`__):

.. code:: python

   # control: what a report holds. The method needs no report: it learns from the recorded model calls. A
   # deployment whose clients report a score for each run names reef.samples.traces:TraceSamples in
   # pipeline.record2sample; a report then holds the score of the run that its references name.
   report = ScoredRolloutReport
   # samples: what the traffic becomes. RunSamples.make_samples makes one unscored trace sample of each model
   # call that ends a run, and none of a call in the middle of a run. It gives the run no label: see algorithm.
   samples = RunSamples
   # control: the runs of one step. TraceJobData starts a job for each sample, so one finished run makes one
   # step: the paper extracts the memory items when a task is completed. recipe.jobs.job-samples sets more runs.
   jobs = TraceJobData
   # training: ReasoningBank.run makes the step's tree. It labels each run a success or a failure (by its score,
   # else by a judge model), extracts memory items from the run, screens them, consolidates the bank, and writes
   # each item of the bank as one skill.
   algorithm = ReasoningBank
   # evaluation: every tree that passes validation is kept, and no task runs. The paper adds new items to the
   # memory with "a simple addition operation", without a check of an item before it is kept.
   evaluation = NoEvaluationPolicy

A step is one job of the method.

1. No report is needed (control)
--------------------------------

ReasoningBank learns without ground truth. The agent calls the model through Reef, inference stores each call, and
the recorded calls of a run are all that the method reads. No client sends a report.

The recipe keeps ``ScoredRolloutReport``, the default report type of a harness recipe, for a deployment whose
clients do report a score for each run. Such a deployment names the samples class of reported runs in its file.
The score then labels the run, in place of the judge
(`test_reasoning_bank_recipe.py <../../tests/recipes/reasoning_bank/test_reasoning_bank_recipe.py>`__):

.. code:: python

   reported = recipe_config_from_file_layout(
       {**example_file(), "pipeline": {"record2sample": {"module": "reef.samples.traces:TraceSamples"}}}
   )
   assert load_recipe(ReasoningBankRecipe, reported, {}).stages().record2sample.plugin_class is TraceSamples

2. One run is one sample (samples service)
------------------------------------------

An agent sends one model call for each turn of a run, and each call holds the transcript before it. The call that
ends with a final reply thus holds the whole run. A call that ends with a tool call is the middle of a run.
``RunSamples`` makes one sample of each call that ends a run, and none of the other calls
(`samples.py <../../recipes/reasoning_bank/samples.py>`__):

.. code:: python

   def make_samples(self, record_set: RecordSet) -> SampleResult:
       if not isinstance(record_set, SingleRecordSet):
           raise TypeError(
               f"{type(self).__name__} makes samples from single-record sets, not {type(record_set).__name__}"
           )
       sample = make_trajectory((record_set.record,))
       if prompt_of(sample) is None or not reply_of(sample):
           return SampleResult.skipped()
       return SampleResult.ready((sample,))

- ``prompt_of`` is the last user message of the call, and ``reply_of`` its final reply. A call without a user
  prompt, or one that ends with a tool call, makes no sample.
- The class reads no report, so it does not subclass ``ReportSamples``. It subclasses ``InferenceSamples``, which
  gets each recorded model call as one record set. Its samples have no score, and they never go stale.
- The class gives the run no label. `Section 4 <#the-algorithm-training-service>`__ says why.

3. One run starts one job (control)
-----------------------------------

The paper extracts the memory items when a task is completed. The recipe keeps ``TraceJobData``, the default jobs
class of a harness recipe, whose job size is 1 unless the deployment sets one
(`traces.py <../../reef/train/sample2job/traces.py>`__):

.. code:: python

   super().__init__(
       context, buffer_size, 1 if job_samples is None else job_samples, max_job_samples=max_job_samples
   )

Each finished run thus starts one job, and each job makes one step of the method. To learn from more runs in one
job, set ``recipe.jobs.job-samples``.

4. The algorithm (training service)
-----------------------------------

Reef calls ``ReasoningBank.run`` once for each job, with the job's workspace and services. The workspace holds the
served tree (``workspace.tree()``), the job's runs as traces (``workspace.traces()``), and the method's ``state/``
directory, which Reef commits with each job. The services hold the models (``services.models``) and the
validation of a tree (``services.check``).

``run`` has six commented steps (`algorithm.py <../../recipes/reasoning_bank/algorithm.py>`__). The first five
read the runs and change the bank:

.. code:: python

   bank_path = workspace.state / MEMORY_FILE
   bank = read_bank(bank_path)
   known = {item.slug for item in bank}
   traces = workspace.traces()
   # 1. Choose the runs among the job's traces, at most max_traces_per_step. For recorded traffic, RunSamples
   #    applied the same rule in the samples service.
   runs = self.runs_of(traces)
   outcomes = dict.fromkeys(OUTCOMES, 0)
   learned: list[str] = []
   skipped: list[dict[str, str]] = []
   for trace in runs:
       text = trace_text(trace)
       try:
           # 2. Label the run a success or a failure: by its score, else by the judge model. The label is the
           #    samples service's concern; label() says why it stays in the method.
           outcome = self.label(trace, text, judge)
           outcomes[outcome] += 1
           # 3. Extract: the extractor model writes the memory items of the run, at most max_items_per_trace.
           items = self.extract(text, outcome, bank, extractor, step=workspace.step)
       except ReplyError as error:
           skipped.append({"record": trace.record, "reason": str(error)})
           continue
       # 4. Screen: an item with a credential or an instruction override stays out of the bank.
       safe = screen(items)
       skipped.extend({"record": trace.record, "reason": SCREEN_REFUSAL} for _ in range(len(items) - len(safe)))
       # 5. Consolidate: an item replaces the bank's item of the same slug, so the next run's extractor reads
       #    the new titles.
       bank = consolidate(bank, safe)
       learned.extend(item.slug for item in safe)
   #    At the end of the job, the oldest items past max_items leave the bank.
   overflow = max(0, len(bank) - settings.max_items) if settings.max_items else 0
   dropped, bank = bank[:overflow], bank[overflow:]

The sixth step writes the bank as the skills of the tree:

.. code:: python

   # 6. Write the skills: the tree's skills/rb-* become exactly the bank's items. The bank file changes only
   #    with the tree.
   candidate = skills_tree(workspace.tree(), bank)
   validation = services.check(candidate)
   if not validation.passed:
       summary = f"the memory skills fail validation, so the bank stays as it was: {validation.message()}"
       workspace.write_output(summary, {**notes, "problems": list(validation.problems)})
       return
   workspace.write_tree(candidate)
   write_bank(bank_path, bank)

**Step 2: the label.** A run with a score needs no judge. The judge model labels only a run without a score
(``ReasoningBank.label``):

.. code:: python

   if trace.score is not None:
       return "success" if trace.score >= self.settings.success_score else "failure"
   reply = judge.chat([{"role": "user", "content": JUDGE_PROMPT.substitute(trace=text)}])
   try:
       return judged_outcome(reply)
   except ValueError as exc:
       raise ReplyError(f"the judge's reply is not the asked JSON: {exc}") from None

The judge's prompt (`judge.md <../../recipes/reasoning_bank/prompts/judge.md>`__) gives the run as data, and asks
for one JSON object with a reason and the outcome. It tells the judge to answer ``failure`` when it cannot decide.

**Why the training service makes the label.** The label is computed from one run alone, which is the work of the
samples service in other recipes. It stays in the method for three reasons:

- A samples class gets its own config and no model. The judge is a model of the job,
  ``services.models[judge_model]``: the served model or an ``evolution.models`` entry. Its calls count in the
  job's call budget, and Reef keeps them in the job's ``calls.json``.
- An offline job rolls out its runs in the training service. Those runs pass no samples class.
- The threshold of a score, ``success_score``, is a setting of the method.

**Step 3: the extraction.** The extractor's prompt has a part that depends on the label
(``ReasoningBank.extract``):

.. code:: python

   titles = "\n".join(f"- {item.title}" for item in bank) or "(the memory is empty)"
   prompt = EXTRACT_PROMPT.substitute(
       focus=FOCUS[outcome],
       max_items=self.settings.max_items_per_trace,
       titles=untrusted_text(titles, "memory titles"),
       trace=text,
   )
   reply = extractor.chat([{"role": "user", "content": prompt}])

- ``FOCUS`` says what to look for. In a success: the steps, the checks and the decisions that made the
  difference, each as a strategy (`success.md <../../recipes/reasoning_bank/prompts/success.md>`__). In a failure:
  the mistake and what the agent should have done, each as a lesson
  (`failure.md <../../recipes/reasoning_bank/prompts/failure.md>`__).
- The prompt (`extract.md <../../recipes/reasoning_bank/prompts/extract.md>`__) asks for one JSON object with at
  most ``max_items_per_trace`` items. Each item has a ``title``, a ``description`` and a ``content``.
- The prompt lists the titles of the bank. The extractor adds no item that the bank covers, and it reuses a title
  to replace that item.

A reply of the judge or of the extractor that is not the asked JSON skips its run. The job's notes say why.

**Steps 4 and 5: the items join the bank.** ``screen`` leaves out an item whose text holds a credential or an
instruction override, because the tree is served to every session. ``consolidate`` adds the other items at the end
of the bank. The slug of an item comes from its title, and an item replaces the bank's item with the same slug:

.. code:: python

   merged = list(bank)
   for item in items:
       merged = [kept for kept in merged if kept.slug != item.slug] + [item]
   return merged

**Step 6: where the memory is.** The memory is in two places, which change together:

- **The bank** is the file ``state/memory.json`` of the method's state: a JSON list of the items, oldest first.
  Reef commits it with the job, and the next job reads it.
- **The skills** are in the harness tree, one file for each item: ``skills/rb-<slug>/SKILL.md``. The agent reads
  these files.

``MemoryItem.skill`` writes the file of one item (`memory.py <../../recipes/reasoning_bank/memory.py>`__):

.. code:: python

   header = yaml.safe_dump(
       {"name": SKILL_PREFIX + self.slug, "description": self.description},
       sort_keys=False,
       allow_unicode=True,
       width=4096,
   )
   return f"---\n{header}---\n\n# {self.title}\n\n{self.content}\n"

``skills_tree`` puts the files into the tree. The ``skills/rb-*`` skills of the tree become exactly the items of
the bank, and every other file of the tree stays:

.. code:: python

   others = {path: text for path, text in tree.files.items() if not path.startswith(SKILL_ROOT)}
   return HarnessTree({**others, **{item.path: item.skill() for item in bank}})

A test reads one skill file back
(`test_reasoning_bank.py <../../tests/recipes/reasoning_bank/test_reasoning_bank.py>`__):

.. code:: python

   _, header, body = tree.files["skills/rb-run-the-tests/SKILL.md"].split("---\n", 2)
   assert yaml.safe_load(header) == {"name": "rb-run-the-tests", "description": "Use when Run the tests helps."}
   assert body == "\n# Run the tests\n\n- Run the tests.\n"

``services.check`` validates the new tree for the agent's harness before the method writes it. When the tree
fails, neither the tree nor the bank changes, so no later job starts from a bank that cannot be served.

5. Every valid tree is kept (evaluation)
----------------------------------------

The recipe's comment quotes the paper: new items join the memory with "a simple addition operation", and no check
of an item comes before. So the recipe names ``NoEvaluationPolicy``, a policy of Reef that keeps every tree that
passed validation (`policy.py <../../reef/evaluation/harness/policy.py>`__):

.. code:: python

   def decide(self, candidate: UpdateCandidate, evaluation: EvaluationResult) -> SelectionDecision:
       return SelectionDecision(True, "none", "the deployment keeps every valid candidate", evaluation)

The training service calls the policy in the same job, after ``run`` returns.
No task runs, so the deployment needs no evaluation tasks and no scorer. Control commits the tree as a new
version. With the default activation rule the version serves, and a connected client installs it at its next
sync.

6. Retrieval (the agent's harness)
----------------------------------

No step of the recipe retrieves an item, and no code of Reef does. The agent's harness lists the name and the
description of each skill to the agent, and the agent opens the skills that fit its task.

The description of an item is thus the key by which the agent finds it. This is why the extractor's prompt asks
for one sentence that tells when the item applies: the type of task or situation, not the solution.

The paper retrieves the most similar items by embedding, and puts them into the system prompt.

Run it
------

The example learns from the live sessions of pi clients. It needs no GPU, no dataset and no scorer. It needs:

- an OpenAI-compatible model endpoint. The example expects ``qwen3-8b`` at ``http://127.0.0.1:8000``, with its key
  in ``REEF_UPSTREAM_API_KEY``; edit the ``inference`` section of the file for another model. The served model
  also judges and extracts;
- the pi harness on the host of each client.

The deployment file selects the recipe and sets the method's options
(`serve.yaml <../../recipes/reasoning_bank/examples/serve.yaml>`__). It names no method class, no samples class
and no policy, because the recipe class names them:

.. code:: yaml

   recipe:
     implementation: recipes.reasoning_bank.recipe:ReasoningBankRecipe
     config:
       evolution:
         adapter: pi
         method:
           config:
             # The served model judges and extracts, as in the paper. To use another model, declare it under
             # evolution.models (url, model, api_key_env) and give its name here.
             judge_model: served
             extract_model: served
             max_items_per_trace: 3
             max_items: 50
         state_dir: .reef/reasoning-bank/harness

Start Reef from the repository root:

.. code:: bash

   reef serve -c recipes/reasoning_bank/examples/serve.yaml

Connect a pi client in a second terminal. The command installs the served tree and makes the ``pi`` command run
through Reef (`Use a published tree <connect-an-agent.rst#a-coding-agent>`__):

.. code:: bash

   reef-client harness connect --reef http://127.0.0.1:8900

Reef records every model call of the session. Each call that ends with a final reply starts one job, and the job
makes at most two model calls for the run: one to the judge and one to the extractor. A job that adds an item
publishes a tree with the bank as its ``skills/rb-*`` skills. To check it, read ``GET /reef/harness/artifacts``,
which lists the trees and the jobs that published nothing. The page of a job shows its patch, its metrics and the
method's summary, which ``run`` writes:

.. code:: python

   summary = (
       f"learned from {len(runs)} run(s) ({outcomes['success']} success, {outcomes['failure']} failure); "
       f"{len(notes['added'])} item(s) added, {len(notes['replaced'])} replaced and {len(dropped)} dropped; "
       f"the bank holds {len(bank)}"
   )

Test it without a model
-----------------------

This test sends one recorded run through every service, with canned replies for the judge and the extractor
(`test_reasoning_bank_recipe.py <../../tests/recipes/reasoning_bank/test_reasoning_bank_recipe.py>`__):

.. code:: python

   def test_one_recorded_run_goes_through_every_service_and_publishes_its_memory_item_as_a_skill(tmp_path: Path) -> None:
       config = recipe_config_from_file_layout(example_file())
       config["evolution"]["state_dir"] = str(tmp_path / "harness")
       config["evolution"]["method"]["config"].update(judge_model="judge", extract_model="extract")
       judge = QueueChat(json.dumps({"reason": "the tests fail", "outcome": "failure"}))
       item = {"title": "Run the tests", "description": "Use when you fix code.", "content": "- Run them."}
       extractor = QueueChat(json.dumps({"items": [item]}))
       recipe = dataclasses.replace(
           load_recipe(ReasoningBankRecipe, config, {}), models={"judge": judge, "extract": extractor}
       )
       live = configured_live(recipe, LiveObjects(runtime=served_runtime()))
       dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
       try:
           scenario = dispatcher.get_or_create_scenario("demo")
           for call in (
               recorded_call("i1", "fix the parser", calls_tool=True, scenario="demo"),
               recorded_call("i2", "fix the parser", scenario="demo"),
           ):
               scenario.records.append_result(call)
           # samples: the call that ends the run is the one sample. control: that one run is the data of one job.
           make_samples(scenario)
           step = drive_job(scenario)
           # training: the job labels the run with the judge, and writes the extractor's item as a skill.
           notes = step.metrics["method_notes"]
           assert (notes["traces"], notes["runs"], notes["judged"], notes["added"]) == (1, 1, 1, ["run-the-tests"])
           assert (len(judge.prompts), len(extractor.prompts)) == (1, 1)
           assert list(step.metrics["patch"]) == ["skills/rb-run-the-tests/SKILL.md"]
           # evaluation: the tree is kept without a task run.
           assert (step.metrics["selected"], step.metrics["selection"]["policy"]) == (True, "none")
           assert step.metrics["evaluation_task_count"] == 0
           assert scenario.next_commit() is None
       finally:
           dispatcher.close()

The test proves that the example's deployment file, with two recorded calls and no report, gives one sample, one
job, one call to each model, and one new skill in a tree that Reef keeps without a task run.

`test_reasoning_bank.py <../../tests/recipes/reasoning_bank/test_reasoning_bank.py>`__ tests each step of ``run``
alone: the label by score and by judge, a reused title, the cap of the bank, and the screen.

Limits
------

- **Retrieval is the agent's choice.** The paper retrieves the most similar items by embedding and puts them into
  the system prompt. Here the agent chooses from the skill list by the description of each skill.
- **The judge labels only a run without a score.** A reported score labels its run against ``success_score``.
- **An item with a known title replaces the old item.** The paper only adds items. Here an item whose title gives
  the slug of a bank item replaces it, and the bank keeps at most ``max_items`` items: the oldest leave first.
- **A screened item stays out.** An item with a credential or an instruction override does not enter the bank.
- **A long run loses its middle.** The judge and the extractor read at most 30,000 characters of one run.
- **Another policy does not undo the bank.** With the policy ``compare`` or ``floor``, the bank keeps every item
  that it learned, also from a job whose tree the policy rejected, and each job proposes the whole bank again.
- **Not in the recipe.** The prompts are Reef's own, not the paper's. Memory-aware test-time scaling (MaTTS) is
  not part of the recipe.
- **No measured results.** The repository holds no measured result of this recipe.

Next steps
----------

- `Example: SDFT <evolve-your-model.rst>`__: a recipe that trains weights.
- `Example: GEPA <evolve-your-harness.rst>`__: a recipe that rewrites the rules, skills and commands of a harness.
- `The ReasoningBank recipe <../../recipes/reasoning_bank/README.md>`__: its configuration and its differences
  from the paper.
