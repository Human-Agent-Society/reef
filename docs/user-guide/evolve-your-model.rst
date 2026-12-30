Evolve a model: the SDFT recipe
===============================

`SDFT <https://arxiv.org/abs/2601.19897>`__, Self-Distillation Fine-Tuning, teaches a model from demonstrations
without training on the demonstrations themselves. The model first answers a request on its own: this is the
student. The same model then reads the request with a demonstration added: this is the teacher. The loss moves the
student's answer toward the teacher's distribution.

Here you run the SDFT quickstart. At the end, a small model has trained five steps on your reports, and the scenario
serves the trained version. Then the page walks through the recipe directory,
`recipes/sdft/recipe <../../recipes/sdft/README.md>`__, in the order of a round: the manifest, the script, what Reef
makes of a report, and the algorithm that trains it. It assumes `Write a recipe
<../developer-guide/write-a-recipe.rst>`__, and explains only what SDFT does differently from ``minimal``.

What you need
-------------

- Two GPUs, one to serve the model and one to train it, inside the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__,
  started with the `command for recipe rounds
  <../getting-started/installation.rst#run-recipe-rounds-from-the-image>`__.
- ``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/Qwen2.5-1.5B-Instruct``.
- Docker on the host of Reef. Each round runs in a Docker container, with Harbor, which installs with Reef.
- About 13 GB of disk for each step, under ``work/checkpoints``. On two H100 GPUs, a step took about three and a half
  minutes.

Run it
------

Run every command from the root of the checkout.

**1. Start Reef:**

.. code:: bash

   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token)
   reef serve -c recipes/sdft/examples/quickstart/serve.yaml \
     --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

The two flags are for Linux (`the minimal recipe <../../recipes/minimal/README.md#run-the-example>`__ explains them):
with Docker Desktop, leave them out. With them, other machines may reach Reef, so the first lines make a random token,
in a file that only you can read.

The deployment file, `serve.yaml <../../recipes/sdft/examples/quickstart/serve.yaml>`__, trains with Slime and sets
the architecture flags of the model. Like ``minimal``'s, it keeps the uploaded recipe directories and gives the
rounds an address of Reef:

.. code:: yaml

   # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
   recipe-sources:
     module: reef.plugins.recipe_host:DirectorySources
     config:
       path: work/recipe-sources
   # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
   recipe-api-url: http://host.docker.internal:8900

Reef is ready when ``http://127.0.0.1:8900/healthz`` answers ``{"ok": true}``.

**2. Start the recipe.** Open a second terminal:

.. code:: bash

   export REEF_TOKEN=$(cat ~/.reef-token)
   reef recipe run sdft-quickstart recipes/sdft/recipe --model ~/models/Qwen2.5-1.5B-Instruct \
     --config @recipes/sdft/examples/quickstart/config.json

The command uploads the directory, creates the scenario ``sdft-quickstart`` with the model, and prints the run. Output
(shortened; the IDs are samples):

.. code:: json

   {
     "run_id": "0123456789abcdef0123456789abcdef",
     "target": "weights",
     "state": "running",
     "reason": null,
     "actions": ["register_set", "train"],
     "objectives": ["sdft"]
   }

The run's config, `config.json <../../recipes/sdft/examples/quickstart/config.json>`__, gives Slime's training
hyperparameters of each job:

.. code:: json

   {
     "job_parameters": {
       "options": {
         "num-rollout": 100000000,
         "rollout-batch-size": 4,
         "global-batch-size": 4,
         "n-samples-per-prompt": 1,
         "rollout-max-response-len": 256,
         "optimizer": "adam",
         "lr": 1e-05,
         "lr-decay-style": "constant",
         "weight-decay": 0.0,
         "clip-grad": 1.0,
         "disable-compute-advantages-and-returns": true
       },
       "algorithm_options": {
         "divergence": "forward"
       }
     }
   }

``--config`` merges into the manifest's ``config`` key by key, in nested objects too. A key that it leaves out keeps the
manifest's value.

``disable-compute-advantages-and-returns`` keeps Slime's advantage pass off: the ``sdft`` loss computes its own signal.

**3. Run the client.** It runs five steps on sums, with ``Answer: <number>`` as the demonstration:

.. code:: bash

   python recipes/sdft/examples/quickstart/client.py

For each step, the client asks four questions, reports each answer with its demonstration, and waits until a new
artifact serves:

.. code:: python

   for index in range(REPORTS_PER_STEP):
       left, right = 10 + step, 30 + 7 * index
       # 1. The served model answers on its own. The receipt names this call.
       _, receipt = ask(f"What is {left} + {right}?", temperature=1.0)
       # 2. The report gives the demonstration for that call.
       demonstrate(receipt, f"Answer: {left + right}")
   # 3. A round of the recipe trains one step on the four reports; the next round serves the new version.
   while serving_artifact() == served:
       time.sleep(10)

The client prints a line for each step, with the artifact that serves and the loss of the newest training job. It
also prints the model's answer to one question before the first step and after the last one. ``SDFT_STEPS`` sets the
number of steps.

The values below were measured on two H100 GPUs, in an earlier run that trained the same samples with the same jobs. The
losses of the five steps were 1.22, 0.32, 0.13, 0.12 and 0.19. The answers before and after:

.. code:: text

   before: 'What is 3 + 9?' -> '3 + 9 equals 12.'
   after 5 steps: 'What is 3 + 9?' -> "Sure, let's break down the problem step by step:\n\n1. First, I need to ..."

The answer moves toward what the teacher says with the default demonstration block in view. Five steps of four reports
do not teach the model the format of the demonstration. The
`skill stream <../../recipes/sdft/examples/skill_stream/README.md>`__ has the measured results of SDFT on Reef.

**4. Read the runs of the scenario, and stop the run:**

.. code:: bash

   reef recipe status sdft-quickstart
   reef recipe stop sdft-quickstart RUN_ID

When a step fails
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What you see
     - What to do
   * - ``cannot reach Reef at http://127.0.0.1:8900``
     - Start Reef, or give its address with ``--url``.
   * - ``Reef refused POST ... (409)`` with ``run_conflict``
     - The scenario runs a recipe already. Stop it: ``reef recipe stop sdft-quickstart RUN_ID``.
   * - The client waits and no new version serves
     - Run ``reef recipe status sdft-quickstart RUN_ID``. ``training.error`` of the newest rounds says why a job
       failed, and ``decision`` why a round failed. After a failed job, the next round goes on with later reports.
   * - The run's ``state`` is ``failed``
     - A round failed three times. The run's ``reason`` has the error, and ``reef recipe output sdft-quickstart RUN_ID
       ROUND`` prints what the scripts printed. Correct the cause, then start the run again.

How a round runs
----------------

Like ``minimal``, the SDFT recipe has a script and no tests. Each round of the script takes the next reports and
trains on them. A client calls the model and reports each answer with a demonstration. With four reports, one
training step goes like this:

.. container:: flow

   Reports
       Four answers, each with a demonstration

   **A round**
       Write the teacher request of each report, register the four reports and train ``sdft``

   **The next round**
       Propose the trained artifact

   Serving
       The new version serves

SDFT differs from ``minimal`` in three places:

- the report: it carries a demonstration, not a score;
- the samples: the script writes the teacher's request of each sample;
- the algorithm: Slime's built-in ``sdft`` algorithm runs the self-teacher's pass and a KL loss.

The manifest
------------

``recipe.yml`` names the script, the config, and the one objective that the script may train
(`recipe.yml <../../recipes/sdft/recipe/recipe.yml>`__):

.. code:: yaml

   schema: reef.recipe/1
   name: sdft
   version: "1"
   target: weights
   src:
     entry: src/run.py
     # A round reads each report and its call, one call each, and waits for its job only as long as Reef keeps no other
     # round open; the job runs on after it.
     timeout_sec: 1200
   config:
     # A job trains job_samples reports: one optimizer step when Slime's global-batch-size is the same.
     job_samples: 4
     # A teacher sequence (the request, the demonstration and the response) longer than this does not train; 0 is no
     # limit.
     max_teacher_tokens: 2048
     # A report whose version is more than max_artifact_lag versions older than the serving one does not train: 0 trains
     # only what the serving version answered.
     # The versions that a round of this run found serving count.
     max_artifact_lag: 0
     # The parameters of each training job, which the training backend checks. SDFT's own loss: KL(teacher || student)
     # over the whole vocabulary. A deployment adds its backend's options, such as Slime's (examples/quickstart).
     job_parameters:
       algorithm_options:
         divergence: forward
   permissions:
     actions: [register_set, train]
     objectives: [sdft]

- ``job_samples``: the reports of one job.
- ``max_teacher_tokens``: the longest teacher sequence that trains. The script puts it in each teacher request.
- ``max_artifact_lag``: how many versions older than the serving one the version that answered a report's call may be.
  The versions that a round of this run found serving count, not one that served only between two rounds.
- ``job_parameters``: the parameters of each training job. ``algorithm_options`` holds the options of the ``sdft``
  algorithm (`The algorithm: the self-teacher and the KL loss`_). A deployment adds Slime's ``options`` with
  ``--config`` (`Run it`_).

The image, ``environment/Dockerfile``, holds Python and ``reef-client`` like ``minimal``'s. SDFT needs version 0.16 or
later, whose ``registered_set`` finds a set by its key.

The script
----------

The script reads its config like ``minimal``'s. It also holds the demonstration block of the teacher's request
(`run.py <../../recipes/sdft/recipe/src/run.py>`__):

.. code:: python

   from reef_client import ReefClientError
   from reef_client.recipe import Reef

   #: The demonstration block of the teacher's request, from the SDFT reference (idanshen/Self-Distillation at
   #: d77573212fa0, main.py).
   DEMONSTRATION_TEMPLATE = (
       "This is an example for a response to the question:\n{demonstration}\n\n"
       "Now answer with a response of your own, including the thinking process."
   )
   #: The most records that one register_set takes.
   SET_RECORDS = 1000
   #: The most characters of a report's ID in a title or a reason. The client chooses the ID, and Reef limits both texts.
   ID_CHARACTERS = 200

   reef = Reef.from_env()
   config = reef.config
   job_samples = int(config.get("job_samples", 4))
   max_teacher_tokens = int(config.get("max_teacher_tokens", 0))
   max_artifact_lag = int(config.get("max_artifact_lag", 0))
   job_parameters = dict(config.get("job_parameters", {}))
   number = reef.round.round

``make_plan`` decides what the round does. As in ``minimal``, a job that finished gives its artifact to propose,
and the state keeps a cursor, ``through``, the last report that a job took. The state also keeps the versions that
the rounds found serving. A report is stale when none of the last ``max_artifact_lag + 1`` of them answered its call:
an older model's answer does not show what the served model does now:

.. code:: python

   def served_versions() -> list[str]:
       """The versions that the rounds of this run found serving, oldest first, the serving one last: at most
       ``max_artifact_lag + 1`` of them. Empty while the runtime has none: no sample is stale then."""
       versions = list(reef.state.get("versions", []))
       serving = reef.round.serving_artifact
       if serving is not None and (not versions or versions[-1] != serving):
           versions.append(serving)
       return versions[-(max_artifact_lag + 1) :]


   def stale(report: dict, versions: list[str]) -> bool:
       """Whether another version than ``versions`` made the call of ``report``, or an unknown one. A report that does
       not reference one call, or whose call the scenario no longer keeps, is not stale: it is left out later."""
       if not versions or len(report["references"]) != 1:
           return False
       called = kept_record(report["references"][0])
       return called is not None and called.get("artifact_id") not in versions

SDFT takes the next ``job_samples`` reports after the cursor that are not stale, oldest first. A report without a
demonstration takes no place, and the cursor moves past it when no report before it waits for a job:

.. code:: python

   reports: list[str] = []
   count, first = plan["undemonstrated"]
   # Whether the cursor stays: a report after it may still train in a later job.
   held = False
   # The last report read: a round without a job waits for reports after it.
   plan["read"] = plan["through"]
   for report in reef.records(after_sequence=plan["through"], request_type="report"):
       plan["read"] = report["sequence"]
       kept = kept_record(report["agent_record_id"])
       if kept is None:
           # Retention removed it since the list was read.
           continue
       if not has_demonstration(kept):
           count, first = count + 1, first or report["agent_record_id"][:ID_CHARACTERS]
           if not held:
               plan["through"], plan["undemonstrated"] = plan["read"], [count, first]
           continue
       plan["demonstrated"] = held = True
       if stale(report, versions):
           continue
       reports.append(report["agent_record_id"])
       if len(reports) == job_samples:
           # The job takes these reports: the cursor moves past the last one, and the next round reads on from it.
           plan["train"], plan["through"], plan["undemonstrated"] = reports, plan["read"], [count, first]
           return plan
   # How many more reports the run needs: for a job, or to end while no report has a demonstration.
   plan["missing"] = job_samples - (len(reports) if plan["demonstrated"] else count)
   return plan

A round that proposes an artifact starts no job. The artifact serves once Reef decides the round, so the next round
reads the reports, against the version that serves then.

Then the round registers the reports and trains. ``teacher_records`` writes a record of each report, with the
teacher's request (`The samples: the teacher's request`_). ``register_set`` writes them as a trajectory set
(`Register a trajectory set <../reference/http-api-recipe-runs.rst#register-a-trajectory-set>`__). It takes at most
1000 records, so a larger job registers several sets. ``train`` starts a job of the ``sdft`` objective on the sets,
with the parameters of the config.

The title of each set gives the number of the reports without a demonstration since the last job. When the first
``job_samples`` reports of the run all have none, ``finish`` ends the run with that reason. ``reef recipe status``
prints it:

.. code:: python

   undemonstrated, first_undemonstrated = plan["undemonstrated"]
   without = f"{undemonstrated} without a demonstration in metadata.teacher_context, the first {first_undemonstrated}"
   if undemonstrated:
       print(f"reports left out: {without}")
   if plan["train"] is None and plan["missing"] <= 0:
       reef.finish(
           f"no report has a demonstration, so nothing trains; reports left out: {without}. Send reports with the "
           "demonstration, then start the recipe again"
       )
       raise SystemExit(0)
   if plan["train"] is not None and "sets" not in plan:
       # The key of each set, kept before its registration: an attempt that stopped after it finds the set by the key.
       keys = plan.setdefault("keys", [])
       sets = []
       # register_set takes at most SET_RECORDS records: a larger job registers several sets.
       for index, start in enumerate(range(0, len(plan["train"]), SET_RECORDS)):
           made = reef.registered_set(keys[index]) if index < len(keys) else None
           if made is None:
               records, gone = teacher_records(plan["train"][start : start + SET_RECORDS])
               # A key names one request. An attempt that finds fewer reports than the one before makes another request.
               keys[index : index + 1] = [f"round-{number}-reports-{index}" + (f"-without-{gone}" if gone else "")]
               reef.state.set(f"round-{number}", plan)
               if not records:
                   continue
               title = f"{keys[index]}; reports left out: {without}" if undemonstrated else None
               made = reef.register_set(records, key=keys[index], title=title)
           if made.trajectory_count > 0:
               sets.append(made.name)
       # Kept before the job starts, so that each attempt starts the same job, also when retention removes a report.
       plan["sets"] = sets
       reef.state.set(f"round-{number}", plan)
   # The counts up to the cursor; a job that starts takes them into its title.
   known = {key: plan[key] for key in ("through", "undemonstrated", "demonstrated", "versions")}
   if plan["train"] is None:
       reef.state.update(training=None, **known)
       # The next round opens once a report came after the last one read for each report that is missing, and reads
       # again from the cursor.
       reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
   elif not plan["sets"]:
       # No report trains, such as reports of a call without a reply, or that retention removed. The cursor moves past
       # them all the same.
       reef.state.update(training=None, **known)
       reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
   else:
       reef.train(key=f"round-{number}-job", sets=plan["sets"], objective="sdft", parameters=job_parameters)
       reef.state.update(training=f"round-{number}-job", **known | {"undemonstrated": [0, None]})
       reef.resume_when(done=f"round-{number}-job")

The next round opens when the job ends, and proposes its artifact. Without a job, the next round opens when a report
came after the last one read for each report that is missing, and reads again from the cursor. While no report has a
demonstration, the missing ones are those after which the run ends. A round that fails runs again, and repeats the
same calls with the same keys, as in ``minimal``. The script also keeps the key and the name of each set:
``Reef.registered_set`` reads a set by its key (`Read a trajectory set
<../reference/http-api-recipe-runs.rst#read-a-trajectory-set>`__). So the round trains the same sets when retention
removed a report in between.

The report: the demonstration
-----------------------------

In ``minimal``, a report carries a score. In SDFT, it carries a demonstration of a good answer instead, in
``metadata.teacher_context``. The demonstration is plain text, and the script puts it into the teacher's request. A
``score`` is optional, and SDFT does not train on it. The report names exactly one model call in ``references``: the
call that the demonstration answers.

So the client calls the model through Reef, keeps the call's receipt, and reports the receipt with the demonstration
(`client.py <../../recipes/sdft/examples/quickstart/client.py>`__):

.. code:: python

   def demonstrate(receipt: str, demonstration: str) -> None:
       """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
       client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])

The samples: the teacher's request
----------------------------------

A sample of SDFT has two parts:

- the trajectory is the student's call: the request that the served model read, and its own reply;
- ``extra.reef.teacher`` holds the teacher's request: the same request with the demonstration block added, the
  call's tools, and ``max_tokens``, the longest teacher sequence that trains (``TeacherRequest``,
  `rendering.py <../../reef/core/trajectory/rendering.py>`__).

The script writes the second part, and Reef makes the first from the report's call. ``teacher_messages`` adds the
block to the student's messages:

.. code:: python

   def teacher_messages(messages: list[dict], demonstration: str) -> list[dict]:
       """The student's request ``messages`` with the demonstration block at the end of the final user message, as the
       reference rewrites the question. A request that ends with another message, such as a tool result, gets the block
       as a new user message, so that the demonstration still comes right before the reply."""
       # str.replace: a demonstration may hold braces.
       block = DEMONSTRATION_TEMPLATE.replace("{demonstration}", demonstration)
       if messages and messages[-1]["role"] == "user":
           question = messages[-1]["content"]
           return [*messages[:-1], {**messages[-1], "content": f"{question}\n\n{block}" if question else block}]
       return [*messages, {"role": "user", "content": block}]

``teacher_records`` reads each report and its call. The call's ``call`` holds its messages and tools as a chat
template reads them (`Read one record <../reference/http-api-recipe-runs.rst#read-one-record>`__):

.. code:: python

   call = called["call"]
   if call is None:
       continue
   teacher = {
       "messages": teacher_messages(call["messages"], report["payload"]["metadata"]["teacher_context"]),
       "tools": call["tools"],
       "max_tokens": max_teacher_tokens,
   }
   # A job needs a reward for each sample. The teacher's distribution is the training signal, not the reward.
   reward = 0.0 if report["score"] is None else report["score"]
   records.append({"agent_record_id": report_id, "teacher": teacher, "reward": reward})

``register_set`` writes each call's trajectory to the new trajectory set, with the teacher's request in it. The
script leaves out a report that cannot train: one without a demonstration, one that does not name exactly one call,
one whose call has no reply, and one that retention removed, or whose call it removed. The training backend later
renders both sequences with the model's chat template: the student's request then the reply, and the teacher's request
then the same reply tokens. So the teacher scores the student's own tokens.

To change the demonstration block, change ``DEMONSTRATION_TEMPLATE`` in the script.

The job
-------

One round trains one job of ``job_samples`` reports, so the job holds at most four samples. The quickstart sets Slime's
``global-batch-size`` to the same number, so each job is one optimizer step.

The algorithm: the self-teacher and the KL loss
-----------------------------------------------

The training service trains each job with ``SdftAlgorithm``, the ``SlimeAlgorithm`` that the built-in name ``sdft``
selects (`sdft/algorithm.py <../../reef/train/slime_backend/objectives/sdft/algorithm.py>`__). Like ``sft`` in
``minimal``, it keeps the default
``prepare_job``, so every job trains without advantages. Unlike ``sft``, it brings its own loss. It names two
functions that run on the GPU workers:

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "reef.train.slime_backend.objectives.sdft.worker:sdft_loss"

Before the workers train a job, ``sdft_actor_pre_train`` runs one forward pass with the self-teacher's weights over
each teacher sequence, and keeps the teacher's distribution at each token of the reply. Then ``sdft_loss`` runs at
each optimizer step (`sdft/worker.py <../../reef/train/slime_backend/objectives/sdft/worker.py>`__):

.. code:: python

   # 1. The student's logits at each token of its reply.
   student_rows = student_response_rows(args, batch, logits)

   # 2. The divergence between the teacher's distribution and the student's over the whole vocabulary, at each
   #    token. The ``divergence`` setting names it: ``forward``, SDFT's default, is KL(teacher || student).
   #    The sampled tokens' log-probs are read in the same pass only when step 4 uses them.
   sampled_log_probs: list[torch.Tensor] | None = None
   if settings.importance_sampling_cap > 0:
       divergences, sampled_log_probs = full_vocabulary_divergences_with_sampled(
           args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
       )
   else:
       divergences = full_vocabulary_divergences(
           args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
       )

   # 3. The first ``skip_response_tokens`` tokens of each reply are left out of the loss.
   loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
       args, batch, settings.skip_response_tokens, sum_of_sample_mean
   )

   # 4. Truncated importance weights: min(p / q, ``importance_sampling_cap``) for each sampled token, where p is
   #    its probability under the trained weights. q is its probability under the sampler when every sample
   #    records the sampler's log-probabilities, else under the weights that the job started with. At the
   #    default ``sequence`` level a sample's weight is the mean over its tokens. A cap of 0 gives no weights.
   importance_weights, metrics = truncated_importance_weights(
       args,
       batch,
       logits,
       loss_masks,
       sum_of_sample_mean,
       cap=settings.importance_sampling_cap,
       level=settings.importance_sampling_level,
       student_log_probs=sampled_log_probs,
   )

   # 5. The loss: for each sample, its weight times the mean of the divergence over its tokens; then the sum
   #    over the samples. The sample weight of the wire row is 1 for every SDFT sample.
   sample_weights = batch_sample_weights(batch)
   loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
   metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
   return loss, metrics

The loss is, for each sample, the mean divergence over its reply tokens, weighted by a capped importance weight, and
then summed over the samples. ``algorithm_options`` of ``job_parameters`` in the recipe's config sets the settings
that it reads:

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - ``divergence``
     - ``forward``
     - The divergence at each token. ``forward`` is KL(teacher ‖ student)
   * - ``teacher-update-rate``
     - ``0.01``
     - How far the self-teacher moves toward the trained weights before each pass. 0 keeps the start weights
   * - ``importance-sampling-cap``
     - ``2.0``
     - The cap of the truncated importance weight of each sample. 0 gives no weights
   * - ``skip-response-tokens``
     - ``0``
     - The first tokens of each reply that the loss leaves out

A few constraints follow from this design:

- A job trains its data once: the teacher is the model as the job starts, so a second pass would distil a teacher that
  the first pass already moved away from.
- The training service does not import ``worker.py``, which imports torch. It reads the file and checks that both
  functions exist, so a misspelt name fails when a job is submitted, before a GPU worker starts.
- SDFT runs on Slime only, because the loss reads the teacher's whole distribution at each token, which Tinker's losses
  do not take.

Each function in the loss comes from the distillation library that SDFT shares with the other distillation algorithms
(`objectives/distill/ <../../reef/train/slime_backend/objectives/distill/objective.py>`__). How a Slime algorithm
names its functions is in `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

Which version serves
--------------------

The recipe has no ``tests/``, so the last candidate of each round serves, as in ``minimal``. Each version that a
job makes serves in the round after the job. To decide which candidate serves, add tests to the recipe
(`Write a recipe <../developer-guide/write-a-recipe.rst#how-a-round-runs>`__).

Test it without a GPU
---------------------

The tests run the classes in memory, with no model. One reports four answers, has a round register them through the
round API, and checks the student's calls and the teacher's requests. It also checks the job: the ``sdft`` objective,
the options of ``config.json`` and four samples (`test_sdft_quickstart.py
<../../tests/recipes/sdft/test_sdft_quickstart.py>`__). Another runs the loss on small tensors on a CPU
(`test_sdft_worker.py <../../tests/slime_backend/test_sdft_worker.py>`__):

.. code:: bash

   python -m pytest tests/recipes/sdft tests/slime_backend/test_sdft_algorithm.py \
     tests/slime_backend/test_sdft_worker.py -q

Use your own model
------------------

Start from the quickstart's ``serve.yaml`` and ``config.json``. Keep their GPU layout, loss flags and batch sizes.

- Give your model to ``--model`` of ``reef recipe run``. The quickstart's ``serve.yaml`` names no model; its
  architecture flags describe Qwen2.5. For a model of another architecture, change or remove those flags
  (`Slime options <../reference/configuration-training.rst>`__). Set persistent checkpoint paths in ``serve.yaml``.
- Keep ``global-batch-size`` and ``rollout-batch-size`` of ``config.json`` equal to ``job_samples``, and
  ``max_teacher_tokens`` at most the trainer's ``seq-length``.
- To change the config, stop the run and start a new one. A new run starts with an empty state, so its first round
  takes the scenario's reports from the first one again.
- Use one chat template for training and serving. A sample that does not render does not train.
- Slime trains each scenario in a save root of its own, under ``reef-scenarios/`` of the deployment's save root, and
  runs one job at a time, so the scenarios of a deployment take turns. Each job continues from its scenario's latest
  saved checkpoint, served or not. To train from another artifact of the scenario, use
  `train-from <operate.rst#train-from-an-artifact>`__; a checkpoint of another scenario does not start a job. See
  `Slime training options <../reference/configuration-training.rst>`__.

For another weight recipe, `choose it <recipes.rst>`__ and start from the deployment file and the config of its example.

To train a LoRA adapter instead of full weights, start from the
`TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__. Reef's SGLang integration serves adapters; its
vLLM integration serves full weights only. ``inference.max-loaded-adapters`` (default 2) sets how many adapters
stay loaded. Set it to the number of scenarios plus one, so that a new adapter loads while the engines generate.
Without a free slot, each load first waits for the running requests, and the engines refuse new ones until it ends.
An imported adapter must hold
its weights and ``adapter/adapter_config.json`` in ``adapter/``, with a rank and target modules within the training
settings (`artifact imports <../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__). Poll
``inference/status`` until the new artifact is ``ready``.

Limits
------

- The teacher of a one-step job is the model as the step starts. Each job starts its own training workers, so
  ``teacher-update-rate`` has an effect only when a job holds several steps.
- A separate teacher (``teacher: separate``), the teacher's values at K tokens (``top-k`` above 0) and score centering
  are options of the shared distillation library. With one of them, the two functions call the library's own.

Next, `evolve a harness <evolve-your-harness.rst>`__ instead of the weights, or read `SDFT's page
<../../recipes/sdft/README.md>`__ for its settings and measured results.
