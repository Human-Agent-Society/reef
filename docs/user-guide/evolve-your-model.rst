Evolve a model: the SDFT example
================================

This page trains a model from demonstrations of good answers. The model answers on its own, then learns to
answer as it would with the demonstration in view. It never trains on the demonstration text itself. The method
is `SDFT <https://arxiv.org/abs/2601.19897>`__, Self-Distillation Fine-Tuning.

- **You will:** train a small model on sums for five steps, and see each new version serve.
- **You need:** two GPUs, one to serve and one to train, in the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__;
  ``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``; `How Reef works <../getting-started/concepts.rst>`__.
- **Time:** about three and a half minutes for each of the five steps, on two H100 GPUs.

Run it
------

The deployment file, `serve.yaml <../../recipes/sdft/examples/quickstart/serve.yaml>`__, names the model and
trains with Slime. The recipe file, `recipe.yaml <../../recipes/sdft/examples/quickstart/recipe.yaml>`__, selects
SDFT and sets its options. This is the whole ``recipe.yaml``, without its header comment:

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
       divergence: forward

.. container:: steps

   #. Start Reef with the deployment file:

      .. code:: bash

         export REEF_TOKEN=reef-local
         reef serve -c recipes/sdft/examples/quickstart/serve.yaml

   #. In a second terminal, `mount <../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__ the
      recipe file on the client's scenario, and run the client:

      .. code:: bash

         export REEF_TOKEN=reef-local
         reef scenario mount sdft-quickstart recipes/sdft/examples/quickstart/recipe.yaml
         python recipes/sdft/examples/quickstart/client.py

For each step, the client asks four questions, reports each answer with its demonstration
``Answer: <number>``, and waits for the new version
(`client.py <../../recipes/sdft/examples/quickstart/client.py>`__):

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

**Expected output.** The client prints the loss of each step, and the model's answer to one question before and
after:

.. code:: text

   before: 'What is 3 + 9?' -> '3 + 9 equals 12.'
   step 1: commit 2, loss 1.2190157175064087
   step 2: commit 5, loss 0.31696051359176636
   step 3: commit 8, loss 0.1347462236881256
   step 4: commit 11, loss 0.11605717986822128
   step 5: commit 14, loss 0.1879480481147766
   after 5 steps: 'What is 3 + 9?' -> "Sure, let's break down the problem step by step:\n\n1. First, I need to ..."

The answer moves toward what the teacher says with the demonstration block in view. The default block asks for
"a response of your own, including the thinking process". Five steps do not teach the model the format of the
demonstration: the example shows the loop, not a result. The
`skill stream <../../recipes/sdft/examples/skill_stream/README.md>`__ has measured results.

Each step saves a checkpoint of about 13 GB under ``work/checkpoints``.

How it works
------------

The SDFT recipe (`recipes/sdft/ <../../recipes/sdft/recipe.py>`__) is four classes. It writes the samples class
and the algorithm, and takes the other two from Reef. `Write a recipe <../developer-guide/write-a-recipe.rst>`__
defines each class.

.. figure:: ../assets/example-sdft-light.svg
   :alt: The ideas of SDFT at the steps of the loop. Inference: the student answers the call without the demonstration. Control: the report holds the demonstration as its teacher_context. Samples: samples.py makes the teacher's request, the student's request with the demonstration block. Control: a job holds the samples as they come. Training: slime/worker.py runs the self-teacher's pass and the KL loss. Control commits a version, and inference serves it.

.. list-table::
   :header-rows: 1

   * - Attribute
     - SDFT's class
     - Written by
     - What it does in SDFT
   * - ``report``
     - ``TeacherContextReport``
     - Reef
     - A report holds the demonstration of a good answer
   * - ``samples``
     - ``SDFTSamples``
     - SDFT
     - A report becomes the student's call and the teacher's request: the same request with the demonstration
   * - ``algorithm``
     - ``SdftAlgorithm``
     - SDFT
     - Every job trains. The loss moves the student's distribution toward the teacher's, at each token of the
       student's answer
   * - ``evaluation``
     - ``AlwaysActivate``
     - Reef
     - Every new version serves at once

The recipe class names them (`recipe.py <../../recipes/sdft/recipe.py>`__):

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

1. The report (control): the demonstration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``TeacherContextReport`` (`teacher_context.py <../../reef/core/reports/teacher_context.py>`__), from
Reef. **Implements:** the fields of a report
(`definition <../developer-guide/write-a-recipe.rst#the-report-control>`__).

For each answer, the client gives a demonstration of a good answer in the field ``teacher_context``:

.. code:: python

   teacher_context: str = ""
   score: float | None = None

The client reports it with the call's receipt:

.. code:: python

   def demonstrate(receipt: str, demonstration: str) -> None:
       """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
       client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])

2. The samples (control): the teacher's request
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``SDFTSamples`` (`samples.py <../../recipes/sdft/samples.py>`__), written by SDFT. **Implements:**
``make_sample(context)`` (`definition <../developer-guide/write-a-recipe.rst#the-samples-control>`__).

The sample is the student's call, with the teacher's request beside it:

.. code:: python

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
   return sample.with_metadata(teacher=teacher.as_json())

The student's sequence is the request and the reply. The teacher's sequence is the teacher's request and the
same reply tokens.

**The data of a job** is the default
(`definition <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__): the samples as they come.
``job-samples`` in the recipe file equals the batch of one optimizer step, so each job is one step.

3. The algorithm (training): the self-teacher and the KL loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``SdftAlgorithm`` (`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__), written by SDFT,
with its loss in `slime/worker.py <../../recipes/sdft/slime/worker.py>`__. **Implements:** ``name`` and the loss,
and keeps the default ``prepare_job``
(`definition <../developer-guide/write-a-recipe.rst#the-algorithm-training>`__).

The class is a ``SlimeAlgorithm``. It names the algorithm and the two functions of the loss:

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

The default ``prepare_job`` trains every job without advantages: the loss computes the signal.
``settings_type`` holds the options of the loss, which the recipe file sets under ``recipe.algorithm``. A
misspelt function name fails when Reef starts.

**Before training,** ``sdft_actor_pre_train`` lets the self-teacher score the student's reply of each sample:

.. code:: python

   # 1. The self-teacher is a copy of the model's weights. Before each pass it moves toward the trained weights
   #    by ``teacher_update_rate``: 0 keeps the weights of the start, and 1 is the trained model itself.
   self_teacher = process_teacher_weights(settings)

   # 2. One forward pass on the teacher's weights over each teacher sequence keeps the teacher's distribution
   #    at each token of the student's reply. After the pass the model holds the trained weights again.
   with timer("distill_teacher"):
       compute_teacher_rows(actor, rollout_data, self_teacher, settings)

**At each optimizer step,** ``sdft_loss`` computes the divergence at each token of the reply:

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

Each step is a function of the shared distillation library
(`reef/train/slime_backend/objectives/distill/ <../../reef/train/slime_backend/objectives/distill/objective.py>`__).

4. The evaluation (evaluation): every version serves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Class:** ``AlwaysActivate`` (`activation.py <../../reef/evaluation/activation.py>`__), from Reef.
**Implements:** ``accepts(scores)``, with no sides
(`definition <../developer-guide/write-a-recipe.rst#the-evaluation-evaluation>`__).

Every new version serves at once, and no evaluation task runs. To serve a version only after it passes tasks,
name the rule ``evaluated`` in the ``activation`` section of the recipe file, or write an ``Evaluation`` that reads
the scores of the new version.

Test it without a GPU
---------------------

The tests run the recipe's classes in memory, with no server and no model.
`test_sdft_quickstart.py <../../tests/recipes/sdft/test_sdft_quickstart.py>`__ checks the sample of a report;
`test_sdft_worker.py <../../tests/recipes/sdft/test_sdft_worker.py>`__ runs the loss on small tensors on a CPU.

.. code:: bash

   python -m pytest tests/recipes/sdft -q

Use your own model and workload
-------------------------------

`Choose a recipe <recipes.rst>`__ and start from the two files of its example. Keep their GPU layout, loss flags
and batch sizes.

- In the deployment file, ``serve.yaml``, set ``inference.model-path`` and persistent checkpoint paths.
- In the recipe file, ``recipe.yaml``, set ``recipe.jobs.job-samples`` (the stored samples per job) and the
  `checkpoint cadence <operate.rst#set-the-checkpoint-cadence>`__. Mount the file again after each change.
- Use one chat template for training and serving. A sample that does not render does not train.

Slime trains one scenario per stack. Each job continues from the latest saved checkpoint, served or not. To train
from another artifact, use `train-from <operate.rst#train-from-an-artifact>`__. See
`Slime training options <../reference/configuration-training.rst>`__ and the recipe's README.

Train a LoRA adapter
--------------------

Start from the `TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__.

- Reef's SGLang integration serves adapters. Its vLLM integration serves full weights only.
- Each adapter load pauses generation. ``inference.max-loaded-adapters`` in ``serve.yaml`` (default 1) sets how
  many adapters stay loaded.
- An imported adapter must declare ``peft_type``, contain weights and match the base model
  (`artifact imports <../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__).
- To check that an adapter serves, poll ``inference/status`` until the new artifact is ``ready``.

Limits
------

- **Slime only.** The loss reads the teacher's whole distribution at each token. Tinker's built-in losses do not
  take it.
- **The teacher of a one-step job is the model as the step starts.** The self-teacher is a copy of the weights that
  the job starts with. ``teacher-update-rate`` moves it between the steps of one job, so it has an effect only when
  a job holds several steps.
- **Options outside the method.** With ``teacher: separate``, ``top-k`` above 0 or score centering, the two
  functions call the shared distillation library's own.

Next steps
----------

- `Evolve a harness <evolve-your-harness.rst>`__ and `a memory <evolve-your-harness-memory.rst>`__: two recipes
  that evolve a harness.
- `The SDFT recipe <../../recipes/sdft/README.md>`__: its settings and its measured results.
