Evolve a model: the SDFT example
================================

`SDFT <https://arxiv.org/abs/2601.19897>`__, Self-Distillation Fine-Tuning, teaches a model from demonstrations
without training on the demonstrations themselves. The model answers a request on its own. The same model then
reads the request with a demonstration added, and the model's own answer is trained toward what it would say with
the demonstration in view.

This page follows the SDFT recipe from the method's ideas to the class and the function that runs each one.
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ gives the contract of each class.

.. figure:: ../assets/example-sdft-light.svg
   :alt: The ideas of SDFT at the steps of the loop. Inference: the student answers the call without the demonstration. Control: the report holds the demonstration as its teacher_context. Samples: samples.py makes the teacher's request, the student's request with the demonstration block. Control: a job holds the samples as they come. Training: slime/worker.py runs the self-teacher's pass and the KL loss. Control commits a version, and inference serves it.

The method in three ideas
-------------------------

#. **A demonstration for each answer.** After the model answers a request, the client gives a demonstration of a
   good answer to that request.
#. **The model is its own teacher.** The teacher is the same model, which reads the request with the demonstration
   added. It scores the student's own answer, token by token.
#. **A KL loss on the student's own answer.** At each token of the answer, the loss moves the student's
   distribution toward the teacher's.

Where each idea runs
--------------------

.. list-table::
   :header-rows: 1

   * - Idea
     - Service
     - Class
     - File
   * - The demonstration arrives
     - control
     - ``TeacherContextReport``
     - ``reef/core/reports/teacher_context.py``
   * - The teacher's request: the student's request with the demonstration
     - samples
     - ``SDFTSamples.make_sample``
     - ``recipes/sdft/samples.py``
   * - A job is one batch of samples
     - control
     - ``DistillJobData``
     - ``reef/train/sample2job/distill.py``
   * - Every job trains; the options of the loss
     - training, in the service
     - ``SdftAlgorithm``, ``SdftSettings``
     - ``recipes/sdft/slime/algorithm.py``
   * - The self-teacher's pass before each step
     - training, on the GPU workers
     - ``sdft_actor_pre_train``
     - ``recipes/sdft/slime/worker.py``
   * - The KL loss of each step
     - training, on the GPU workers
     - ``sdft_loss``
     - ``recipes/sdft/slime/worker.py``

The recipe class
----------------

The recipe class names the four classes (`recipes/sdft/recipe.py <../../recipes/sdft/recipe.py>`__):

.. code:: python

   # control: what a report holds. The demonstration is the report's teacher_context; its references name the
   # one model call that the demonstration answers.
   report = TeacherContextReport
   # samples: what a report becomes. SDFTSamples.make_sample keeps the student's call as the sample and adds the
   # teacher's request: the student's request with the demonstration block.
   samples = SDFTSamples
   # control: the data of one job. DistillJobData holds the samples as they come.
   jobs = DistillJobData
   # training: SdftAlgorithm trains every job. At each optimizer step it sends each sample's teacher sequence to
   # the GPU workers. Its worker module holds the self-teacher's pass before the step and the KL loss of the step.
   algorithm = SdftAlgorithm

1. The demonstration arrives in a report (control)
--------------------------------------------------

The client calls the model through Reef, and gets the call's receipt. It then reports that receipt with the
demonstration (`client.py <../../recipes/sdft/examples/quickstart/client.py>`__):

.. code:: python

   def demonstrate(receipt: str, demonstration: str) -> None:
       """Report on the call ``receipt``: a demonstration of the answer, as the report's ``teacher_context``."""
       client.report(SCENARIO, {"metadata": {"teacher_context": demonstration}}, references=[receipt])

SDFT writes no report type of its own. It names ``TeacherContextReport``, which Reef has for the methods that
give a teacher a text that the student did not read:

.. code:: python

   teacher_context: str = ""
   score: float | None = None

Control refuses a report whose ``teacher_context`` is not a string, with 400.

2. The teacher's request (samples service)
------------------------------------------

For each report, the samples service calls ``SDFTSamples.make_sample``. The method does three things
(`samples.py <../../recipes/sdft/samples.py>`__):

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

The class has two settings, which a deployment sets under ``recipe.samples``: ``context-template``, the text of
the demonstration block, and ``max-teacher-tokens``.

The samples service makes no token. The training service renders both requests with the model's chat template:
the student's sequence is the request and then the reply, and the teacher sequence is the teacher's request and
then the same reply tokens.

3. A job (control)
------------------

SDFT keeps the default ``DistillJobData``: a job holds its samples as they come. The deployment sets the size of a
job to the batch of one optimizer step, so each job is one step
(`serve.yaml <../../recipes/sdft/examples/quickstart/serve.yaml>`__):

.. code:: yaml

   jobs:
     # A job starts when four reports wait: one optimizer step.
     job-samples: ${training.config.global_batch_size}

4. The algorithm (training service)
-----------------------------------

``SdftAlgorithm`` is the class that the training service resolves for each job
(`slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   # The teacher is the policy at the start of the step; a second pass over
   # the data would distil a teacher the first pass already moved away from.
   supports_multiple_epochs = False
   settings_type = SdftSettings
   worker_module = "recipes.sdft.slime.worker"

- ``name`` is the value of each job's ``objective`` parameter, and the prefix of the algorithm's Slime flags.
- The class writes no ``prepare_job``. The default trains every job without advantages: the signal of a sample is
  its teacher's distribution, which the GPU workers compute.
- ``worker_module`` names the module that each GPU worker imports for the loss.
- ``settings_type`` holds the options of the loss, with SDFT's defaults. A deployment sets them under
  ``recipe.algorithm``, with a hyphen for each underscore:

.. code:: python

   teacher: str = "self"
   divergence: str = "forward"
   top_k: int = 0
   teacher_update_rate: float = 0.01
   importance_sampling_cap: float = 2.0
   skip_response_tokens: int = 0

The base class ``DistillAlgorithm`` holds what SDFT shares with the other distillation recipes: it parses the
options, and shapes each sample into the row that the workers get, with the teacher sequence beside the student's.

5. The self-teacher and the loss (GPU workers)
----------------------------------------------

The worker module has two functions (`slime/worker.py <../../recipes/sdft/slime/worker.py>`__). A decorator names
the point of the optimizer step at which the worker calls each one.

**Before each step**, the self-teacher scores the student's reply of every sample:

.. code:: python

   # 1. The self-teacher is a copy of the model's weights. Before each pass it moves toward the trained weights
   #    by ``teacher_update_rate``: 0 keeps the weights of the start, and 1 is the trained model itself.
   self_teacher = process_teacher_weights(settings)

   # 2. One forward pass on the teacher's weights over each teacher sequence keeps the teacher's distribution
   #    at each token of the student's reply. After the pass the model holds the trained weights again.
   with timer("distill_teacher"):
       compute_teacher_rows(actor, rollout_data, self_teacher, settings)

**At each step**, the loss is the divergence between the two distributions at each token of the reply:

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
   #    its probability under the trained weights and q under the weights that the job started with. At the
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
(`reef/train/slime_backend/distill/ <../../reef/train/slime_backend/distill/objective.py>`__), which holds the
tensor-parallel details.

Run it
------

The example runs five steps of SDFT on sums, with ``Answer: <number>`` as the demonstration. It needs two GPUs,
one to serve the model and one to train it, inside the
`Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, with
``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``.

The deployment file selects the recipe and sets the settings of its classes:

.. code:: yaml

   recipe:
     implementation: recipes.sdft.recipe:SDFTRecipe
     samples:
       # A teacher sequence (the request, the demonstration and the response) longer than the trainer's window
       # does not train.
       max-teacher-tokens: 2048
     jobs:
       # A job starts when four reports wait: one optimizer step.
       job-samples: ${training.config.global_batch_size}
     algorithm:
       # SDFT's own loss: KL(teacher || student) over the whole vocabulary.
       divergence: forward

Start Reef, and run the client in a second terminal:

.. code:: bash

   export REEF_TOKEN=reef-local
   reef serve -c recipes/sdft/examples/quickstart/serve.yaml

.. code:: bash

   export REEF_TOKEN=reef-local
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

The client prints the loss of each step, and the model's answer to one question before and after. On two H100
GPUs a step takes about three and a half minutes:

.. code:: text

   before: 'What is 3 + 9?' -> '3 + 9 equals 12.'
   step 1: commit 2, loss 1.2190157175064087
   step 2: commit 5, loss 0.31696051359176636
   step 3: commit 8, loss 0.1347462236881256
   step 4: commit 11, loss 0.11605717986822128
   step 5: commit 14, loss 0.1879480481147766
   after 5 steps: 'What is 3 + 9?' -> "Sure, let's break down the problem step by step:\n\n1. First, I need to ..."

The loss is the divergence between the teacher and the student. The answer moves toward what the teacher says with
the demonstration block in view, and the default block asks for "a response of your own, including the thinking
process". The example shows the loop of the method. Five steps of four reports do not teach the model the format
of the demonstration; the `skill stream <../../recipes/sdft/examples/skill_stream/README.md>`__ has the measured
results of SDFT on Reef.

Each step saves a checkpoint of about 13 GB under ``work/checkpoints``.

Test it without a GPU
---------------------

``OfflinePipeline`` runs the recipe's classes on one report, with no model
(`test_sdft_quickstart.py <../../tests/recipes/sdft/test_sdft_quickstart.py>`__):

.. code:: python

   @pytest.mark.unit
   def test_a_report_with_a_demonstration_becomes_the_student_s_call_and_the_teacher_s_request(pipeline) -> None:
       reported_call(pipeline, "What is 10 + 30?", "10 + 30 equals 40.", "Answer: 40")
       (sample,) = pipeline.samples()

       # The student: the call as the served model answered it, without the demonstration.
       steps = [(step["source"], step["message"]) for step in sample.trajectory["steps"]]
       assert steps == [("user", "What is 10 + 30?"), ("agent", "10 + 30 equals 40.")]
       # The teacher: the same request with the demonstration block at the end of the user message.
       assert sample.metadata["teacher"]["messages"] == [
           {
               "role": "user",
               "content": (
                   "What is 10 + 30?\n\n"
                   "This is an example for a response to the question:\nAnswer: 40\n\n"
                   "Now answer with a response of your own, including the thinking process."
               ),
           }
       ]
       assert sample.metadata["teacher"]["max_tokens"] == 2048

The loss has its own test on a CPU: `test_sdft_worker.py <../../tests/recipes/sdft/test_sdft_worker.py>`__
compares the written-out steps with the library's loss.

Use your own model and workload
-------------------------------

`Choose a recipe <recipes.rst>`__ and start from its configuration; keep its GPU layout, loss flags and batch sizes.

- Set ``inference.model-path`` and persistent checkpoint paths.
- Set ``recipe.jobs.job-samples``, the stored samples per job.
- Use one chat template for training and serving: a sample that does not render does not train.
- Set the `checkpoint cadence <operate.rst#set-the-checkpoint-cadence>`__.

Slime trains one scenario per stack. Each job continues from the latest saved checkpoint, served or not; to train from
another artifact, use `train-from <operate.rst#train-from-an-artifact>`__.
See `Slime training options <../reference/configuration-training.rst>`__ and the recipe's README.

Train a LoRA adapter
--------------------

Start from the `TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__. Reef's SGLang integration serves
adapters; its vLLM integration serves full weights only. Each adapter load pauses generation, and
``inference.max-loaded-adapters`` (default 1) sets how many stay loaded. An imported adapter must declare
``peft_type``, contain weights and match the base model (`artifact imports
<../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__).
To check it, poll ``inference/status`` until the new artifact is ``ready``.

Limits
------

- **Slime only.** The loss reads the teacher's whole distribution at each token, which Tinker's built-in losses do
  not take.
- **The teacher of a one-step job is the model as the step starts.** Each job starts its own training workers,
  and the self-teacher is a copy of the weights that the job starts with. ``teacher-update-rate`` moves the copy
  between the steps of one job, so it has an effect only when a job holds several steps.
- **Options outside the method.** A separate teacher (``teacher: separate``), the teacher's values at K tokens
  (``top-k`` above 0) and score centering are options of the shared distillation library. With one of them, the
  two functions call the library's own.

Next steps
----------

- `Evolve a harness <evolve-your-harness.rst>`__ and `a memory <evolve-your-harness-memory.rst>`__: two recipes
  that evolve a harness.
- `The SDFT recipe <../../recipes/sdft/README.md>`__: its settings and its measured results.
