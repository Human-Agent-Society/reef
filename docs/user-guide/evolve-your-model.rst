Evolve a model: the SDFT example
================================

`SDFT <https://arxiv.org/abs/2601.19897>`__, Self-Distillation Fine-Tuning, teaches a model from demonstrations
without training on the demonstrations themselves. The model first answers a request on its own: this is the
student. The same model then reads the request with a demonstration added: this is the teacher. The loss moves the
student's answer toward the teacher's distribution.

This page walks through the SDFT example's recipe file
(`recipe.yaml <../../recipes/sdft/examples/quickstart/recipe.yaml>`__), one class at a time, in the order of the loop.
It assumes `Write a recipe <../developer-guide/write-a-recipe.rst>`__, and explains only what SDFT does differently
from ``minimal``. Each section answers the same questions in the same order: when Reef
calls the class, what it gets, what it returns, and the code.

.. figure:: ../assets/example-sdft-light.svg
   :alt: The ideas of SDFT at the steps of the loop. Inference: the student answers the call without the demonstration. Control: the report holds the demonstration as its teacher_context. Samples: DemonstrationSamples in distill.py makes the teacher's request, the student's request with the demonstration. Control: a job holds the samples as they come. Training: the sdft algorithm's worker.py runs the self-teacher's pass and the KL loss. Control commits a version, and inference serves it.

The recipe file
---------------

SDFT has no recipe class of its own. Its classes ship with Reef, and the recipe file names them
(`recipe.yaml <../../recipes/sdft/examples/quickstart/recipe.yaml>`__). The ``recipe`` section names Reef's generic
weight recipe, the report type, and the algorithm that trains each job:

.. code:: yaml

   recipe:
     implementation: reef.control.interfaces:WeightTrainingRecipe
     # A report holds one model call and its demonstration, as metadata.teacher_context.
     report: reef.core.interfaces:TeacherContextReport
     config:
       job-parameters:
         # Slime's built-in sdft algorithm trains each job.
         objective: sdft

The ``pipeline`` section names the samples class, which makes the sample of each report:

.. code:: yaml

   pipeline:
     # Each report becomes one sample; the teacher reads the request with the demonstration added.
     samples:
       module: reef.samples.interfaces:DemonstrationSamples

- control: the report holds the demonstration as its ``teacher_context``; its references name the one model call
  that the demonstration answers.
- samples: ``DemonstrationSamples`` keeps the student's call as the sample and adds the teacher's request: the
  student's request with the demonstration block.
- jobs: the recipe file names no jobs class, so a job holds the samples as they come (``DistillJobData``).
- training: Slime's built-in ``sdft`` algorithm trains every job. At each optimizer step it sends each sample's
  teacher sequence to the GPU workers: the self-teacher's pass before the step, and the KL loss.
- evaluation: the recipe file names no ``activation`` section, so every new version serves at once
  (``AlwaysActivate``).

The report: the demonstration
-----------------------------

In ``minimal``, a report carries a score. In SDFT, it carries a demonstration of a good answer instead. Control
parses each report with ``TeacherContextReport``, a class that Reef has
(`teacher_context.py <../../reef/core/reports/teacher_context.py>`__):

.. code:: python

   teacher_context: str = ""
   score: float | None = None

``teacher_context`` comes from the body key ``metadata.teacher_context``. It is plain text, and the samples class
puts it into the teacher's request. ``score`` is optional, and SDFT does not train on it. The report names exactly one
model call in ``references``: the call that the demonstration answers.

So the client calls the model through Reef, keeps the call's receipt, and reports the receipt with the demonstration
(`client.py <../../recipes/sdft/examples/quickstart/client.py>`__):

.. code:: python

   def demonstrate(receipt: str, demonstration: str) -> None:
       """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
       client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])

How control parses a report is in `Write a recipe <../developer-guide/write-a-recipe.rst#the-report>`__.

The samples: the teacher's request
----------------------------------

The samples service calls ``make_sample(context)`` of ``DemonstrationSamples`` once for each report
(`distill.py <../../reef/samples/distill.py>`__). ``context.parsed_report`` is the ``TeacherContextReport``, and
``context.inferences`` holds the one call that it names. ``make_sample`` returns a ``TrajectorySample`` with two
parts:

- the trajectory is the student's call: the request that the served model read, and its own reply;
- ``extra.reef.teacher`` holds the teacher's request: the same request with the demonstration block added, the
  call's tools, and ``max_tokens``, the longest teacher sequence that trains (``TeacherRequest``,
  `rendering.py <../../reef/core/trajectory/rendering.py>`__).

.. code:: python

   def make_sample(self, context: ReportContext) -> TrajectorySample:
       report = context.parsed_report
       if not isinstance(report, TeacherContextReport):
           raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")

       # 1. The student's call is the sample: the request that the served model read, and its own reply.
       #    The teacher's distribution is the training signal, so a reported score is metadata only.
       sample = student_sample(self.assembly, context, 0.0 if context.score is None else context.score)
       call = student_call(sample)

       # 2. The teacher's request is the student's request with the demonstration block added. The block goes
       #    to the end of the final user message, as the reference rewrites the question. A request that ends
       #    with a tool result gets the block as a new user message, so the demonstration still comes right
       #    before the reply.
       demonstration = self.settings.context_template.replace(CONTEXT_PLACEHOLDER, report.teacher_context)
       messages = normalize_messages_for_template(call.messages)
       if messages and messages[-1].get("role") == "user":
           question = str(messages[-1].get("content") or "")
           content = f"{question}\n\n{demonstration}" if question else demonstration
           messages[-1] = {**messages[-1], "content": content}
       else:
           messages.append({"role": "user", "content": demonstration})

       # 3. The sample holds the teacher's request in its metadata. The training service renders it and puts the
       #    student's reply tokens after it: the teacher scores the student's own tokens. A teacher sequence
       #    longer than ``max_teacher_tokens`` does not train.
       teacher = TeacherRequest(messages, call.tools, max_tokens=self.settings.max_teacher_tokens)

Unlike ``minimal``, SDFT skips no report: every report trains by itself. A report that is not a
``TeacherContextReport``, that names more than one call, or whose call has no reply raises ``ValueError``. The
training backend later renders both sequences with the model's chat template: the student's request then the
reply, and the teacher's request then the same reply tokens. So the teacher scores the student's own tokens.

``recipe.samples`` of the recipe file sets two settings. ``max-teacher-tokens`` is the longest teacher sequence that
trains. ``context-template`` is the demonstration block; it must contain ``{context}``, and its default asks for "a
response of your own, including the thinking process". The full contract of a samples class is in
`Recipe classes <recipes/recipe-classes.rst#samples>`__.

The job
-------

SDFT keeps the default job: control takes the samples as they come. The example sets ``recipe.jobs.job-samples`` to
the batch of one optimizer step, so each job is one step (`Write a recipe
<../developer-guide/write-a-recipe.rst#the-job>`__).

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
   )

   # 5. The loss: for each sample, its weight times the mean of the divergence over its tokens; then the sum
   #    over the samples. The sample weight of the wire row is 1 for every SDFT sample.
   sample_weights = batch_sample_weights(batch)
   loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
   metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
   return loss, metrics

The loss is, for each sample, the mean divergence over its reply tokens, weighted by a capped importance weight, and
then summed over the samples. ``algorithm_options`` under ``recipe.config.job-parameters`` of the recipe file sets the
settings that it reads:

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

A few constraints follow from this design. A job trains its data once: the teacher is the model as the job starts, so
a second pass would distil a teacher that the first pass already moved away from. The training service does not import
``worker.py``, which imports torch; it reads the file and checks that both functions exist, so a misspelt name
fails when Reef starts. SDFT runs on Slime only, because the loss reads the teacher's whole distribution at each token,
which Tinker's losses do not take. Each function in the loss comes from the distillation library that SDFT shares
with the other distillation algorithms
(`objectives/distill/ <../../reef/train/slime_backend/objectives/distill/objective.py>`__). How a Slime algorithm
names its functions is in `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

The evaluation: every version serves
------------------------------------

SDFT's recipe file names no rule, so it uses ``AlwaysActivate``, as ``minimal`` does: control accepts every new version, no evaluation task runs, and
each version serves at once. SDFT trains on Slime, whose engines answer only from the versions that they serve, so
Reef cannot evaluate a new version before it serves
(`Serve only evaluated versions <operate.rst#serve-only-evaluated-versions>`__). To hold new versions back, name the
rule ``never`` in the ``activation`` section of the recipe file, and choose what serves yourself.

Run it
------

The example runs five steps of SDFT on sums, with ``Answer: <number>`` as the demonstration. It needs two GPUs, one to
serve the model and one to train it, inside the
`Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, with
``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``.

The deployment file, `serve.yaml <../../recipes/sdft/examples/quickstart/serve.yaml>`__, trains with Slime and sets
the architecture flags of the model. The recipe file,
`recipe.yaml <../../recipes/sdft/examples/quickstart/recipe.yaml>`__, names the model and the classes, and sets their
settings:

.. code:: yaml

   recipe:
     implementation: reef.control.interfaces:WeightTrainingRecipe
     # A report holds one model call and its demonstration, as metadata.teacher_context.
     report: reef.core.interfaces:TeacherContextReport
     config:
       job-parameters:
         # Slime's built-in sdft algorithm trains each job.
         objective: sdft
         # Slime's training hyperparameters of each job; the deployment file sets the rest of Slime's flags.
         options:
           num-rollout: 100000000
           rollout-batch-size: 4
           global-batch-size: 4
           n-samples-per-prompt: 1
           rollout-max-response-len: 256
           optimizer: adam
           lr: 1e-5
           lr-decay-style: constant
           weight-decay: 0.0
           clip-grad: 1.0
           # The sdft loss computes its own signal: Slime's advantage pass stays off.
           disable-compute-advantages-and-returns: true
         # The sdft algorithm's options, the --sdft-* flags. SDFT's own loss: KL(teacher || student) over the whole
         # vocabulary.
         algorithm_options:
           divergence: forward
     samples:
       # A teacher sequence (the request, the demonstration and the response) longer than the trainer's window
       # does not train.
       max-teacher-tokens: 2048
     jobs:
       # A job starts when four reports wait: one optimizer step of global-batch-size above.
       job-samples: 4
   pipeline:
     # Each report becomes one sample; the teacher reads the request with the demonstration added.
     samples:
       module: reef.samples.interfaces:DemonstrationSamples

Start Reef. In a second terminal, mount the recipe file on the client's scenario and run the client:

.. code:: bash

   export REEF_TOKEN=reef-local
   reef serve -c recipes/sdft/examples/quickstart/serve.yaml

.. code:: bash

   export REEF_TOKEN=reef-local
   reef scenario mount sdft-quickstart recipes/sdft/examples/quickstart/recipe.yaml
   python recipes/sdft/examples/quickstart/client.py

For each step, the client asks four questions, reports each answer with its demonstration, and waits for the new
version:

.. code:: python

   for index in range(REPORTS_PER_STEP):
       left, right = 10 + step, 30 + 7 * index
       # 1. The served model answers on its own. The receipt names this call.
       _, receipt = ask(f"What is {left} + {right}?", temperature=1.0)
       # 2. The report gives the demonstration for that call.
       demonstrate(receipt, f"Answer: {left + right}")
   # 3. Reef trains one step on the four reports and serves the new version.
   while (commit := new_version(commit_number)) is None:
       time.sleep(10)

The client prints the loss of each step, and the model's answer to one question before and after. On two H100 GPUs a
step takes about three and a half minutes:

.. code:: text

   before: 'What is 3 + 9?' -> '3 + 9 equals 12.'
   step 1: commit 2, loss 1.2190157175064087
   step 2: commit 5, loss 0.31696051359176636
   step 3: commit 8, loss 0.1347462236881256
   step 4: commit 11, loss 0.11605717986822128
   step 5: commit 14, loss 0.1879480481147766
   after 5 steps: 'What is 3 + 9?' -> "Sure, let's break down the problem step by step:\n\n1. First, I need to ..."

The answer moves toward what the teacher says with the default demonstration block in view. Five steps of four reports
do not teach the model the format of the demonstration. The
`skill stream <../../recipes/sdft/examples/skill_stream/README.md>`__ has the measured results of SDFT on Reef. Each step
saves a checkpoint of about 13 GB under ``work/checkpoints``.

Test it without a GPU
---------------------

The tests run the classes in memory, with no server and no model. One sends a report and checks the student's call
and the teacher's request (`test_sdft_quickstart.py <../../tests/recipes/sdft/test_sdft_quickstart.py>`__). Another
runs the loss on small tensors on a CPU (`test_sdft_worker.py <../../tests/slime_backend/test_sdft_worker.py>`__):

.. code:: bash

   python -m pytest tests/recipes/sdft tests/slime_backend/test_sdft_pipeline.py tests/slime_backend/test_sdft_worker.py -q

Use your own model
------------------

`Choose a recipe or an algorithm <recipes.rst>`__ and start from the two files of its example. Keep their GPU
layout, loss flags and batch sizes.

- In ``recipe.yaml``, set ``model``. In ``serve.yaml``, set persistent checkpoint paths. An example's ``serve.yaml``
  names no model; its architecture flags describe the model of its ``recipe.yaml``. For a model of another
  architecture, change or remove those flags
  (`Slime options <../reference/configuration-training.rst>`__).
- In ``recipe.yaml``, set ``recipe.jobs.job-samples`` and the
  `checkpoint cadence <operate.rst#set-the-checkpoint-cadence>`__. Mount the file again after each change.
- Use one chat template for training and serving. A sample that does not render does not train.
- Slime trains each scenario in a save root of its own, under ``reef-scenarios/`` of the deployment's save root, and
  runs one job at a time, so the scenarios of a deployment take turns. Each job continues from its scenario's latest
  saved checkpoint, served or not. To train from another artifact of the scenario, use
  `train-from <operate.rst#train-from-an-artifact>`__; a checkpoint of another scenario does not start a job. See
  `Slime training options <../reference/configuration-training.rst>`__.

To train a LoRA adapter instead of full weights, start from the
`TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__. Reef's SGLang integration serves adapters; its
vLLM integration serves full weights only. Each adapter load pauses generation, and
``inference.max-loaded-adapters`` (default 1) sets how many stay loaded. An imported adapter must declare
``peft_type``, contain weights and match the base model
(`artifact imports <../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__). Poll
``inference/status`` until the new artifact is ``ready``.

Limits
------

- The teacher of a one-step job is the model as the step starts. Each job starts its own training workers, so
  ``teacher-update-rate`` has an effect only when a job holds several steps.
- A separate teacher (``teacher: separate``), the teacher's values at K tokens (``top-k`` above 0) and score centering
  are options of the shared distillation library. With one of them, the two functions call the library's own.

`Evolve a harness <evolve-your-harness.rst>`__ and `a memory <evolve-your-harness-memory.rst>`__ evolve a harness
instead of the weights. `SDFT's page <../../recipes/sdft/README.md>`__ lists its settings and measured results.
