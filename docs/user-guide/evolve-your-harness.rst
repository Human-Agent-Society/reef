Evolve a harness: the GEPA example
==================================

A harness is the text that an agent runs with: its rules, skills and commands. A harness recipe improves that text
instead of the model's weights. Here you run one harness recipe, `GEPA <https://arxiv.org/abs/2507.19457>`__, on AIME
math problems. At the end, Reef has searched for better rules of a pi agent, ``rules.md``, and serves the best version
that it found. The rest of the page explains the code of the recipe directory,
`recipes/gepa/recipe <../../recipes/gepa/README.md>`__. It assumes that you read
`Write a recipe <../developer-guide/write-a-recipe.rst>`__, and it explains what GEPA does differently.

GEPA improves a text by reflection. One GEPA iteration:

1. Take a harness that GEPA made before: the parent.
2. Show a model how the parent did on a few tasks, the minibatch. The model rewrites one text: the child.
3. Accept the child when it scores higher than the parent on the minibatch.
4. Run the accepted child on every validation task: the validation pass. The child serves when its mean score is above
   that of the harness that serves.

What you need
-------------

- Reef, `installed from a checkout <../getting-started/installation.rst#install-reef-on-a-laptop>`__. Run every
  command from the root of the checkout.
- Docker on the host of Reef, for the rounds and the tasks. No GPU.
- A model endpoint that speaks the OpenAI API, its key and the name of a model. The model answers the tasks and writes
  the new rules, so each run costs tokens. The search ends after 150 scored runs, at most 198.
  When a person activates a harness that the search did not make, its validation pass adds 45 more.

The commands below are for macOS. On Linux, start Reef as `the README of the example
<../../recipes/gepa/examples/aime/rounds/README.md#run-it>`__ says.

Run it
------

**1. Write the tasks.** The package ``datasets`` downloads the problems from Hugging Face. The script writes 45
training and 45 validation problems as Harbor tasks:

.. code:: bash

   uv pip install datasets
   PYTHONPATH="$PWD" python recipes/gepa/examples/aime/rounds/tasks.py recipes/gepa/work/aime

**2. Start Reef.** Replace each ``...`` with the address and the key of your endpoint, and with the model's name:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_URL=... REEF_UPSTREAM_API_KEY=... GEPA_MODEL=...
   reef serve -c recipes/gepa/examples/aime/rounds/serve.yaml

The deployment file (`serve.yaml <../../recipes/gepa/examples/aime/rounds/serve.yaml>`__) declares the harness that the
scenario serves:

.. code:: yaml

   harness:
     adapter: pi
     state_dir: recipes/gepa/work/harness

Reef is ready when ``http://127.0.0.1:8900/healthz`` answers ``{"ok": true}``.

**3. Create the scenario and give it the tasks.** In a second terminal, set the same variables. Then create the scenario
``aime``, and upload the two benchmarks ``aime-train`` and ``aime-validation``:

.. code:: bash

   api=http://127.0.0.1:8900/reef auth="Authorization: Bearer $REEF_TOKEN" json="Content-Type: application/json"
   curl -f -X POST "$api/scenarios" -H "$auth" -H "$json" -d "{\"name\": \"aime\", \"model\": \"$GEPA_MODEL\"}"
   for split in train validation; do
     metadata="%7B%22benchmarks%22%3A%5B%22aime-$split%22%5D%7D"  # {"benchmarks":["aime-<split>"]}
     curl -f -X POST "$api/namespaces/aime/data/tasks?metadata=$metadata" \
       -H "$auth" -H "Content-Type: application/gzip" --data-binary "@recipes/gepa/work/aime/$split.tar.gz"
     curl -f -X PUT "$api/namespaces/aime/scenarios/aime/benchmarks/aime-$split" -H "$auth" -H "$json" \
       -d '{"split": "train"}'
   done

**4. Copy the recipe.** The copy gets the feedback function of this benchmark (`The reflection`_):

.. code:: bash

   cp -R recipes/gepa/recipe recipes/gepa/work/recipe
   cp recipes/gepa/examples/aime/rounds/feedback.py recipes/gepa/work/recipe/src/feedback.py

**5. Start the run:**

.. code:: bash

   reef recipe run aime recipes/gepa/work/recipe --config @recipes/gepa/examples/aime/rounds/config.json

The command prints the run as JSON, with its ``run_id`` and ``"state": "running"``.

**6. Follow it.** ``reef recipe status`` prints the runs of the scenario. With a run ID, it also
prints the newest rounds:

.. code:: bash

   reef recipe status aime
   reef recipe status aime RUN_ID

The run is over when ``state`` is ``finished``. Its ``reason`` then says ``the budget of 150 metric calls is spent``,
and which candidate serves.

How GEPA fits the rounds
------------------------

GEPA is a script that runs in rounds, as ``minimal`` is. Its manifest
(`recipe.yml <../../recipes/gepa/recipe/recipe.yml>`__) names another target: a version is a tree of text files, not a
checkpoint.

.. code:: yaml

   schema: reef.recipe/1
   name: gepa
   version: "1"
   target: harness

The script trains nothing. It writes a new harness itself, imports it as an artifact, and asks Reef to evaluate it on
tasks. So the manifest permits these two actions:

.. code:: yaml

   permissions:
     actions: [import_artifact, evaluate]

A round makes a decision and then waits for an evaluation. So one iteration takes two to four rounds. The script keeps
the open iteration and its phase in the state of the run, and one round goes through as many phases as it can
(`run.py <../../recipes/gepa/recipe/src/run.py>`__):

.. code:: python

   goes_on = True
   while goes_on:
       goes_on = plan(search, serving) if search.step is None else PHASES[search.step["phase"]](search, serving)

.. list-table::
   :header-rows: 1
   :widths: 14 50 36

   * - Phase
     - What it does
     - What the next round waits for
   * - ``plan``
     - Draws a parent and a minibatch
     - The runs of the parent on the minibatch
   * - ``reflect``
     - Asks the model for a new text, and imports the child
     - The runs of the child on the same minibatch
   * - ``compare``
     - Ends the iteration, or accepts the child
     - The runs of the child on the validation tasks
   * - ``validate``
     - Keeps the scores, and proposes the child when it is better
     - Nothing: the next iteration starts

The tasks
---------

GEPA needs tasks that a verifier can score. They are `Harbor tasks <../reference/http-api-data-upload.rst>`__ in two
benchmarks: one for the minibatches, and one for the validation pass. The config of the run names them:

.. code:: yaml

   # Required. The benchmark of the minibatches. The scenario must use it for training only: the script reads its tasks,
   # and Reef keeps held-out tasks from it.
   train_benchmark: ""
   # Required. The benchmark of the validation pass, of at most 1000 tasks, also for training only.
   validation_benchmark: ""
   # The tasks on which a parent and its child are compared.
   minibatch_size: 3

The scenario uses both benchmarks in ``train`` alone. Reef keeps the tasks of an ``eval`` split from the script, so use
that split for a held-out score.

The parent
----------

The archive holds every candidate: the artifact of a harness that GEPA accepted, its parent, and its score on each
validation task. For each validation task, the *front* holds the candidates with the best score on that task.
``Archive.select_parent`` drops each candidate that others cover on all its fronts, then samples one of the rest. A
candidate on more fronts is more likely, but a candidate that is best on one task only can still be a parent
(`archive.py <../../recipes/gepa/recipe/src/archive.py>`__):

.. code:: python

   survivors = remove_dominated(self.fronts(), [self.mean_val(number) for number in range(len(self.candidates))])
   frequency: dict[int, int] = {}
   for task in sorted(survivors):
       for number in sorted(survivors[task]):
           frequency[number] = frequency.get(number, 0) + 1

The archive also counts the metric calls: one for each run that GEPA scores. The run ends when it spent
``max_metric_calls``.

The reflection
--------------

GEPA takes the texts of the parent in turn: by default its rules and its skills (``components``). A reflection model
reads the text and one record for each run of the minibatch, and writes a new text. A record holds the task, the reply
and a feedback text. The prompt is GEPA's own
(`reflection_prompt.md <../../recipes/gepa/recipe/src/reflection_prompt.md>`__).

The feedback is the whole signal that the reflection gets. The default only restates the score
(`feedback.py <../../recipes/gepa/recipe/src/feedback.py>`__):

.. code:: python

   def feedback(example: Example) -> str:

When you can say why an answer is wrong, replace this file in a copy of the recipe directory. The function gets the
files of the task, its solution too, and the rewards of the verifier.

The model that the scenario serves reflects. To use a stronger one, set ``model`` in the config to a name of
``inference.models`` in the deployment file
(`GEPA's configuration <../../recipes/gepa/README.md>`__).

The comparison on the minibatch
-------------------------------

The child runs the tasks of the minibatch. GEPA accepts it only when the sum of its scores is strictly higher than the
parent's:

.. code:: python

   if sum(scores) <= sum(row["parent_scores"]):
       archive.reject()
       search.end_step(summary, **row)
       return True

An accepted child joins the archive, and then runs on the validation tasks. A rejected child costs no validation pass.

The validation pass
-------------------

The child serves when its mean validation score is above that of the harness that serves. The recipe has no tests of its
own, so ``reef.propose`` makes the child serve:

.. code:: python

   if better and serving == head:
       artifact = archive.candidates[step["candidate"]].artifact
       search.proposed = {"round": reef.round.round, "artifact": artifact, "head": head}
       search.save()
       return propose(search)

A child that is not better stays in the archive, so it can still be a parent. A client pulls the new version with
``GET /reef/harness``.

Test it without a model
-----------------------

The tests run the script in the real round loop, with a model whose replies follow from the prompt
(`test_gepa_rounds.py <../../tests/recipes/gepa/test_gepa_rounds.py>`__):

.. code:: bash

   python -m pytest tests/recipes/gepa/test_gepa_rounds.py -q

When a step fails
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What you see
     - What to do
   * - ``cannot reach Reef at http://127.0.0.1:8900``
     - Start Reef, or give its address with ``--url``.
   * - ``Reef refused POST ... (409)`` with ``run_conflict``
     - The scenario runs a recipe already. Stop it: ``reef recipe stop aime RUN_ID``.
   * - The run's ``state`` is ``failed``
     - A round failed three times. The run's ``reason`` has the error. Correct the cause, then start the run again.
   * - The run is ``finished`` before the budget is spent
     - Read its ``reason``: it names the setting to correct, or says that a version waits for a person. Correct it,
       then start the run again. A new run starts its search from the harness that serves.
   * - No new version serves
     - No child had a higher mean on the validation tasks. The harness that serves stays.

Before you use it
-----------------

- A child that is better serves at once. To review it first, list the kinds of file in ``review_kinds`` of the
  scenario's `activation rule <recipes/recipe-file.rst#the-activation-section>`__: a child that changes one of them
  stays in the artifact list until a person activates it, and the search goes on from the harness that serves. The
  version that adds ``base_rules`` to a harness without rules waits too, and the run then ends. Activate that version,
  then start the run again.
- The reflection prompt holds the texts of the runs as they are, so use tasks that you trust.
- GEPA rewrites only the text files of the harness, and never its config or code.
- GEPA's merge of two candidates is not implemented, so each child comes from one parent.

`GEPA's page <../../recipes/gepa/README.md>`__ has its configuration and its results. Other harness recipes learn in
another way: `Meta-Harness <../../recipes/meta_harness/README.md>`__ also changes code, and
`ACE <../../recipes/ace/README.md>`__ and `ReasoningBank <../../recipes/reasoning_bank/README.md>`__ learn from live
sessions. To write a method that runs as a training job of Reef, see
`HarnessAlgorithm <recipes/recipe-classes.rst#harness-algorithm>`__. Next, `Evolve a model <evolve-your-model.rst>`__
trains weights with SDFT.
