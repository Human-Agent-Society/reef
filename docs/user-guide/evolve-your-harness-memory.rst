Evolve a harness: the ReasoningBank example (memory)
===================================================

This page gives a coding agent a memory that it builds from its own work, with no GPU and no scores from you.

After each run, a model judges whether the run succeeded and writes short notes: strategies from a success,
lessons from a failure. Reef saves each note as a skill of the agent's harness, and the agent reads the skills
that fit its next task. The method is `ReasoningBank <https://arxiv.org/abs/2509.25140>`__.

- **You will:** connect a pi agent, work with it, and see Reef add memory skills after each run.
- **You need:** an OpenAI-compatible model endpoint; the pi harness on the host of each client; the ideas of
  `How Reef works <../getting-started/concepts.rst>`__.

Run it
------

The deployment file, `serve.yaml <../../recipes/reasoning_bank/examples/serve.yaml>`__, expects ``qwen3-8b`` at
``http://127.0.0.1:8000``, with its key in ``REEF_UPSTREAM_API_KEY``. For another model, edit its ``inference``
section. It also names the harness:

.. code:: yaml

   harness:
     adapter: pi
     state_dir: .reef/reasoning-bank/harness

The recipe file, `recipe.yaml <../../recipes/reasoning_bank/examples/recipe.yaml>`__, selects the recipe and sets the
options of the method:

.. code:: yaml

   recipe:
     implementation: recipes.reasoning_bank.recipe:ReasoningBankRecipe
     config:
       evolution:
         method:
           config:
             # The served model judges and extracts, as in the paper. To use another model, declare it under
             # harness.models of serve.yaml (url, model, api_key_env) and give its name here.
             judge_model: served
             extract_model: served
             max_items_per_trace: 3
             max_items: 50

.. container:: steps

   #. Start Reef from the repository root:

      .. code:: bash

         reef serve -c recipes/reasoning_bank/examples/serve.yaml

   #. `Mount <../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__ the recipe file on the
      scenario of the clients, here ``reasoning-bank``:

      .. code:: bash

         reef scenario mount reasoning-bank recipes/reasoning_bank/examples/recipe.yaml

   #. In a second terminal, connect a pi client. The command installs the served harness tree and makes the ``pi``
      command run through Reef (`A coding agent <connect-an-agent.rst#a-coding-agent>`__):

      .. code:: bash

         reef-client harness connect --reef http://127.0.0.1:8900

   #. Work with ``pi``.

**Expected result.** Each model call that ends with a final reply starts one job. The job calls the judge and the
extractor at most once each. A job that changes the memory makes a new version, whose ``skills/rb-*`` skills are
the memory.

To check it, read ``GET /reef/harness/artifacts``: one row for each job, with its page (``page_path``). The page
of a job shows its patch and this summary:

.. code:: python

   summary = (
       f"learned from {len(runs)} run(s) ({outcomes['success']} success, {outcomes['failure']} failure); "
       f"{len(notes['added'])} item(s) added, {len(notes['replaced'])} replaced and {len(dropped)} dropped; "
       f"the bank holds {len(bank)}"
   )

How it works
------------

.. figure:: ../assets/example-reasoning-bank-light.svg
   :alt: The ideas of ReasoningBank at the steps of the loop. The agent runs a task and calls the model through Reef. Inference stores each call. Samples: samples.py makes one sample of a finished run; no client reports. Control: one run is one job, the default job data. Training: algorithm.py labels the run with the judge and extracts memory items with the extractor, and memory.py writes one skill for each item. Evaluation: the default policy keeps the tree, and no task runs. Control commits the tree. The agent pulls the tree, and opens the skills that fit its task.

The recipe (`recipe.py <../../recipes/reasoning_bank/recipe.py>`__) is four classes.
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ defines each class.

.. list-table::
   :header-rows: 1

   * - Attribute
     - ReasoningBank's class
     - Written by
     - What it does in ReasoningBank
   * - ``report``
     - ``ScoredRolloutReport``
     - Reef
     - It parses a report that holds a score. The example sends no report.
   * - ``samples``
     - ``RunSamples``
     - ReasoningBank
     - It makes one sample of each finished run. Each sample starts one job, so one run is one job.
   * - ``algorithm``
     - ``ReasoningBank``
     - ReasoningBank
     - It labels each run, extracts memory items from the run, and writes each item as one skill of the tree.
   * - ``evaluation``
     - ``NoEvaluationPolicy``
     - Reef
     - It keeps every tree that passed validation. No task runs.

The recipe class names the four classes. In its comments, a step is one job:

.. code:: python

   # control: what a report holds. The method needs no report: it learns from the recorded model calls. When
   # the clients report a score for each run, the recipe file names reef.samples.traces:TraceSamples in
   # pipeline.samples; a report then holds the score of the run that its references name.
   report = ScoredRolloutReport
   # samples: what the traffic becomes. RunSamples.make_samples makes one unscored trace sample of each model
   # call that ends a run, and none of a call in the middle of a run. It gives the run no label: see algorithm.
   # Each sample starts one job, so one finished run makes one step: the paper extracts the memory items when a
   # task is completed. recipe.jobs.job-samples sets more runs.
   samples = RunSamples
   # training: ReasoningBank.run makes the step's tree. It labels each run a success or a failure (by its score,
   # else by a judge model), extracts memory items from the run, screens them, consolidates the bank, and writes
   # each item of the bank as one skill.
   algorithm = ReasoningBank
   # evaluation: every tree that passes validation is kept, and no task runs. The paper adds new items to the
   # memory with "a simple addition operation", without a check of an item before it is kept.
   evaluation = NoEvaluationPolicy

The class subclasses ``HarnessEvolutionRecipe``: the algorithm edits the tree, and the evaluation decides whether
the job keeps it
(`A recipe that evolves a harness <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__).

1. The report (control): no report is needed
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``ScoredRolloutReport`` (`scored_rollout.py <../../reef/core/reports/scored_rollout.py>`__), from Reef.
**Implements:** the field ``score`` (`definition <../developer-guide/write-a-recipe.rst#the-report-control>`__).

The method learns from the model calls that Reef stores, so the example sends no report. The report class serves
clients that report a score for each run (`Configuration <../../recipes/reasoning_bank/README.md#configuration>`__).

2. The samples (control): one run, one sample
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``RunSamples`` (`samples.py <../../recipes/reasoning_bank/samples.py>`__), written by ReasoningBank.
**Implements:** ``make_samples(record_set)``
(`definition <../developer-guide/write-a-recipe.rst#the-samples-control>`__).

Each model call of a run holds the transcript before it. So the call that ends with a final reply holds the whole
run. The class reads model calls, not reports (its base class is ``InferenceSamples``), and Reef calls
``make_samples`` once for each stored call:

.. code:: python

   sample = make_trajectory((record_set.record,))
   if prompt_of(sample) is None or not reply_of(sample):
       return SampleResult.skipped()
   return SampleResult.ready((sample,))

A call with a user message (``prompt_of``) and a final reply (``reply_of``) makes one sample: the whole run. A
call that ends with a tool call makes none. The sample has no score and no label: the algorithm labels the run.

**The data of a job** is the default of a harness recipe, one sample per job
(`definition <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__). So each finished run starts one job,
as in the paper. To learn from more runs in one job, set ``recipe.jobs.job-samples`` in the recipe file.

3. The algorithm (training): runs become memory items
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``ReasoningBank`` (`algorithm.py <../../recipes/reasoning_bank/algorithm.py>`__), written by
ReasoningBank. **Implements:** ``run(job)``
(`definition <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__).

A job turns its runs into memory items, each with a title, a description and a content. The memory is in two
places, which change together:

- **The bank** is ``state/memory.json`` in the method's state: the items, oldest first. The next job reads it.
- **The skills** are in the tree, one file for each item: ``skills/rb-<slug>/SKILL.md``. The agent reads them.

``run`` reads the bank and the runs, then does four steps for each run (step 1 chooses the runs):

.. code:: python

   for trace in runs:
       text = trace_text(trace)
       try:
           # 2. Label the run a success or a failure: by its score, else by the judge model. The label is the
           #    samples class's concern; label() says why it stays in the method.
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

- **Label.** A run with a score of at least ``success_score`` is a success. The judge model labels a run without
  a score, from the run alone (`judge.md <../../recipes/reasoning_bank/prompts/judge.md>`__).
- **Extract.** The extractor writes strategies from a success and lessons from a failure
  (`extract.md <../../recipes/reasoning_bank/prompts/extract.md>`__). It sees the bank's titles, and can reuse one
  to replace that item.
- **Screen.** The tree serves every session, so the bank refuses an item with a credential or an instruction
  override.
- **Consolidate.** An item's slug comes from its title. A new item replaces the item with the same slug, or joins
  the end. At the end of the job, the bank keeps its newest ``max_items`` items.

A judge or extractor reply that is not the requested JSON skips its run.

The last step writes the bank as the skills of the tree:

.. code:: python

   candidate = skills_tree(workspace.tree(), bank)
   validation = services.check(candidate)
   if not validation.passed:
       summary = f"the memory skills fail validation, so the bank stays as it was: {validation.message()}"
       workspace.write_output(summary, {**notes, "problems": list(validation.problems)})
       return
   workspace.write_tree(candidate)
   write_bank(bank_path, bank)

The ``skills/rb-*`` skills become exactly the items of the bank; every other file of the tree stays. Only a tree
that passes ``services.check`` is written, with its bank, so the next job starts from a bank that can serve.

Each skill file is a header with the name and the description, then the title and the content
(`memory.py <../../recipes/reasoning_bank/memory.py>`__):

.. code:: python

   header = yaml.safe_dump(
       {"name": SKILL_PREFIX + self.slug, "description": self.description},
       sort_keys=False,
       allow_unicode=True,
       width=4096,
   )
   return f"---\n{header}---\n\n# {self.title}\n\n{self.content}\n"

4. The evaluation (training, after the method): every valid tree is kept
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``NoEvaluationPolicy`` (`policy.py <../../reef/evaluation/harness/policy.py>`__), from Reef.
**Implements:** ``accepts(scores)``, with no sides
(`definition <../developer-guide/write-a-recipe.rst#the-evaluation-evaluation>`__).

As the paper adds items with "a simple addition operation", the recipe keeps every tree that passed validation.
No task runs, so the recipe file needs no evaluation tasks and no scorer. The tree becomes a new version. With the
default activation rule it serves, and a connected client installs it at the start of its next session.

How the agent finds an item
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The harness lists the name and the description of each skill, and the agent opens the skills that fit its task.
So the extractor's prompt asks for a description that tells when the item applies. The paper instead retrieves
the most similar items by embedding, and puts them into the system prompt.

Test it without a model
-----------------------

The tests run in memory, with canned replies for the judge and the extractor:

.. code:: bash

   python -m pytest tests/recipes/reasoning_bank -q

`test_reasoning_bank_recipe.py <../../tests/recipes/reasoning_bank/test_reasoning_bank_recipe.py>`__ sends the
two model calls of one run through every service. They give one job, one call to each model, and one new skill
in a kept tree:

.. code:: python

   # training: the job labels the run with the judge, and writes the extractor's item as a skill.
   notes = step.metrics["method_notes"]
   assert (notes["traces"], notes["runs"], notes["judged"], notes["added"]) == (1, 1, 1, ["run-the-tests"])
   assert (len(judge.prompts), len(extractor.prompts)) == (1, 1)
   assert list(step.metrics["patch"]) == ["skills/rb-run-the-tests/SKILL.md"]
   # evaluation: the tree is kept without a task run.
   assert (step.metrics["selected"], step.metrics["selection"]["policy"]) == (True, "none")
   assert step.metrics["evaluation_task_count"] == 0

`test_reasoning_bank.py <../../tests/recipes/reasoning_bank/test_reasoning_bank.py>`__ tests each step of ``run``
alone.

Limits
------

- **The recipe differs from the paper.** The agent chooses the items from the skill list, an item with a known
  title replaces the old item, and the bank has a size limit. The
  `README <../../recipes/reasoning_bank/README.md#what-it-trains>`__ lists every difference.
- **A long run loses its middle.** The judge and the extractor read at most 30,000 characters of one run.
- **The bank keeps what a policy rejects.** With the policy ``compare`` or ``floor``, the bank keeps the items of
  a job whose tree the policy rejected, and each job proposes the whole bank again.
- **No measured results.** The repository holds no measured result of this recipe.

Next steps
----------

- `Example: SDFT <evolve-your-model.rst>`__: a recipe that trains weights.
- `Example: GEPA <evolve-your-harness.rst>`__: a recipe that rewrites the rules, skills and commands of a harness.
- `The ReasoningBank recipe <../../recipes/reasoning_bank/README.md>`__: its configuration and its differences
  from the paper.
