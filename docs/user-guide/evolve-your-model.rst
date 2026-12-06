Evolve a model: the SDFT example
================================

`SDFT <https://arxiv.org/abs/2601.19897>`__, Self-Distillation Fine-Tuning, teaches a model from demonstrations
without training on the demonstrations themselves. The model answers a request on its own. The same model then
reads the request with a demonstration added: this is the teacher. The loss moves the model's answer toward the
teacher's distribution.

This page shows the four classes of the SDFT recipe (`recipes/sdft/ <../../recipes/sdft/recipe.py>`__).
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ defines each base class.

.. figure:: ../assets/example-sdft-light.svg
   :alt: The ideas of SDFT at the steps of the loop. Inference: the student answers the call without the demonstration. Control: the report holds the demonstration as its teacher_context. Samples: samples.py makes the teacher's request, the student's request with the demonstration block. Control: a job holds the samples as they come. Training: slime/worker.py runs the self-teacher's pass and the KL loss. Control commits a version, and inference serves it.

The four classes
----------------

.. list-table::
   :header-rows: 1

   * - Step
     - SDFT's class
     - Base class
     - Written by
     - What it does
   * - 1. Report
     - ``TeacherContextReport``
     - ``Report``
     - Reef
     - A report holds a demonstration of a good answer
   * - 2. Samples
     - ``SDFTSamples``
     - ``DistillSamples``, a ``ReportSamples``
     - SDFT
     - A report becomes the student's call, with the teacher's request beside it
   * - 3. Algorithm
     - ``SdftAlgorithm``
     - ``DistillAlgorithm``, a ``SlimeAlgorithm``
     - SDFT
     - Every job trains. The loss is the divergence between teacher and student at each token of the reply
   * - 4. Evaluation
     - ``AlwaysActivate``
     - ``Evaluation``
     - Reef
     - Every new version serves at once

The recipe class (`recipe.py <../../recipes/sdft/recipe.py>`__):

.. code:: python

   # control: what a report holds. The demonstration is the report's teacher_context; its references name the
   # one model call that the demonstration answers.
   report = TeacherContextReport
   # samples: what a report becomes. SDFTSamples.make_sample keeps the student's call as the sample and adds the
   # teacher's request: the student's request with the demonstration block.
   samples = SDFTSamples
   # training: SdftAlgorithm trains every job. At each optimizer step it sends each sample's teacher sequence to
   # the GPU workers. It names their two functions: the self-teacher's pass before the step, and the KL loss.
   algorithm = SdftAlgorithm
   # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
   evaluation = AlwaysActivate

1. Report: the demonstration
----------------------------

SDFT uses ``TeacherContextReport`` (`teacher_context.py <../../reef/core/reports/teacher_context.py>`__), a class that
Reef has.

.. code:: python

   teacher_context: str = ""
   score: float | None = None

``teacher_context`` is the body key ``metadata.teacher_context``: the demonstration. ``score`` is optional, and SDFT
does not train on it.

**Rules**

- A report names exactly one model call in ``references``: the call that the demonstration answers.
- ``teacher_context`` is plain text. The samples class puts it into the teacher's request.

**Example.** The client calls the model through Reef, gets the call's receipt, and reports the receipt with the
demonstration (`client.py <../../recipes/sdft/examples/quickstart/client.py>`__):

.. code:: python

   def demonstrate(receipt: str, demonstration: str) -> None:
       """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
       client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])

2. Samples: the teacher's request
---------------------------------

``SDFTSamples`` (`samples.py <../../recipes/sdft/samples.py>`__) overrides ``make_sample``. The samples service calls it
once for each report.

**Rules**

- ``make_sample`` raises ``ValueError`` for a report that is not a ``TeacherContextReport``, for one that references
  more than one call, and for a call without a reply.
- Each report trains by itself. No report is skipped.

**Data.** The result is a ``TrajectorySample``:

.. list-table::
   :header-rows: 1

   * - Part
     - Holds
   * - The trajectory
     - The student's call: the request that the served model read, and its own reply. The report's score is metadata
       only
   * - ``extra.reef.teacher``
     - A ``TeacherRequest`` (`rendering.py <../../reef/core/trajectory/rendering.py>`__): ``messages``, the student's
       request with the demonstration block; ``tools``, the call's tools; ``max_tokens``, the longest teacher
       sequence that trains

The training backend renders both sequences with the model's chat template. The student's sequence is the request,
then the reply. The teacher's sequence is the teacher's request, then the same reply tokens. So the teacher scores the
student's own tokens.

**Code**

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

**Notes**

- ``recipe.samples`` of the recipe file sets ``SDFTSettings``. ``max-teacher-tokens`` is the longest teacher sequence
  that trains. ``context-template`` is the demonstration block. It must contain ``{context}``, and its default asks
  for "a response of your own, including the thinking process".
- SDFT keeps the default `job data <../developer-guide/write-a-recipe.rst#the-job-data>`__: a job holds its samples as
  they come. The example sets ``recipe.jobs.job-samples`` to the batch of one optimizer step, so each job is one step.

3. Algorithm: the self-teacher and the KL loss
----------------------------------------------

``SdftAlgorithm`` (`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__) trains on Slime. It keeps the
default ``prepare_job``, so every job trains without advantages. It names two functions that run on the GPU workers:

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

**Rules**

- ``before_train`` and ``loss`` name functions as ``package.module:function``. The training service does not import
  the module, which imports torch. It reads the source file and checks that both functions exist, so a misspelt name
  fails when Reef starts. Each GPU worker imports the functions when it starts.
- A job trains its data once. The teacher is the model as the job starts, so a second pass would distil a teacher that
  the first pass already moved away from.

**Data.** ``recipe.algorithm`` of the recipe file sets ``SdftSettings``:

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

**The loss** (`slime/worker.py <../../recipes/sdft/slime/worker.py>`__). ``sdft_actor_pre_train`` runs one forward
pass with the self-teacher's weights over each teacher sequence, and keeps the teacher's distribution at each token
of the reply. Then ``sdft_loss`` runs at each optimizer step:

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

**Notes**

- In the importance weight, p is the token's probability under the trained weights. q is its probability under the
  sampler when every sample records the sampler's log-probabilities, else under the weights that the job started with.
- Each function above comes from the distillation library that SDFT shares with the other distillation recipes
  (`objectives/distill/ <../../reef/train/slime_backend/objectives/distill/objective.py>`__).
- SDFT runs on Slime only. The loss reads the teacher's whole distribution at each token, which Tinker's losses do
  not take.

4. Evaluation: every version serves
-----------------------------------

SDFT uses ``AlwaysActivate`` (`activation.py <../../reef/evaluation/activation.py>`__), a class that Reef has. It has
no sides, so no evaluation task runs, and it accepts every version.

**Notes**

- To serve a version only after it passes tasks, name the rule ``evaluated`` in the ``activation`` section of the
  recipe file, or write an ``Evaluation`` that reads the scores of the new version.

Run it
------

The example runs five steps of SDFT on sums, with ``Answer: <number>`` as the demonstration. It needs two GPUs, one to
serve the model and one to train it, inside the
`Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, with
``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``.

The deployment file, `serve.yaml <../../recipes/sdft/examples/quickstart/serve.yaml>`__, names the model and trains
with Slime. The recipe file, `recipe.yaml <../../recipes/sdft/examples/quickstart/recipe.yaml>`__, sets the settings
of the classes:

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

.. code:: yaml

   recipe:
     implementation: recipes.sdft.recipe:SDFTRecipe
     samples:
       # A teacher sequence (the request, the demonstration and the response) longer than the trainer's window
       # does not train.
       max-teacher-tokens: 2048
     jobs:
       # A job starts when four reports wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4
     algorithm:
       # SDFT's own loss: KL(teacher || student) over the whole vocabulary.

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

Notes
-----

**Test without a GPU.** The tests run the classes in memory, with no server and no model. One sends a report and checks
the student's call and the teacher's request (`test_sdft_quickstart.py <../../tests/recipes/sdft/test_sdft_quickstart.py>`__).
Another runs the loss on small tensors on a CPU (`test_sdft_worker.py <../../tests/recipes/sdft/test_sdft_worker.py>`__):

.. code:: bash

   python -m pytest tests/recipes/sdft -q

**Your own model and workload.** `Choose a recipe <recipes.rst>`__ and start from the two files of its example. Keep
their GPU layout, loss flags and batch sizes.

- In ``serve.yaml``, set ``inference.model-path`` and persistent checkpoint paths.
- In ``recipe.yaml``, set ``recipe.jobs.job-samples`` and the
  `checkpoint cadence <operate.rst#set-the-checkpoint-cadence>`__. Mount the file again after each change.
- Use one chat template for training and serving. A sample that does not render does not train.
- Slime trains one scenario per stack. Each job continues from the latest saved checkpoint, served or not. To train
  from another artifact, use `train-from <operate.rst#train-from-an-artifact>`__. See
  `Slime training options <../reference/configuration-training.rst>`__.

**A LoRA adapter.** Start from the `TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__. Reef's SGLang
integration serves adapters; its vLLM integration serves full weights only. Each adapter load pauses generation, and
``inference.max-loaded-adapters`` (default 1) sets how many stay loaded. An imported adapter must declare
``peft_type``, contain weights and match the base model
(`artifact imports <../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__). Poll
``inference/status`` until the new artifact is ``ready``.

**Limits.**

- The teacher of a one-step job is the model as the step starts. Each job starts its own training workers, so
  ``teacher-update-rate`` has an effect only when a job holds several steps.
- A separate teacher (``teacher: separate``), the teacher's values at K tokens (``top-k`` above 0) and score centering
  are options of the shared distillation library. With one of them, the two functions call the library's own.

**More.** `Evolve a harness <evolve-your-harness.rst>`__ and `a memory <evolve-your-harness-memory.rst>`__ evolve a
harness. `The SDFT recipe <../../recipes/sdft/README.md>`__ lists its settings and measured results.
