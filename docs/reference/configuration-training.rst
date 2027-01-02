Slime training options and jobs
===============================

Slime reads its settings from two places. The deployment file (``serve.yaml``) sets the GPUs and the layout of the
workers under ``training.options``. Each training brings the parameters of its job, with the training hyperparameters:
the ``src`` script of a recipe passes them to ``reef.train``, and a person sends them with ``POST /reef/train``. This
page covers both. To choose a training backend, see `Train <../user-guide/production.rst#train>`__.

A minimal example
-----------------

This deployment file (``serve.yaml``) serves on four GPUs and trains on four other GPUs of an eight-GPU host. It
names no model: each scenario names the model that it trains.

.. code:: yaml

   inference:
     num-gpus: 4
   training:
     backend: slime
     options:
       actor-num-nodes: 1
       actor-num-gpus-per-node: 4
       num-gpus-per-node: 8

The recipe sets the hyperparameters. In the `minimal recipe <../../recipes/minimal/README.md>`__, the ``config`` of
``recipe.yml`` has the key ``job_parameters``, and ``src/run.py`` passes its value to each training:

.. code:: python

   reef.train(key="round-0-job", sets=sets, objective="sft", parameters=reef.config["job_parameters"])

A run gives the values with ``--config``. This file (``config.json``) sets Slime's hyperparameters:

.. code:: json

   {
     "job_parameters": {
       "options": {
         "global-batch-size": 32,
         "rollout-batch-size": 32,
         "num-rollout": 100000000,
         "lr": 1e-5,
         "disable-compute-advantages-and-returns": true
       }
     }
   }

.. code:: bash

   reef recipe run my-scenario recipes/minimal/recipe --model Qwen/Qwen3-8B --config @config.json

``job_parameters`` is a name that the recipe chose: Reef's own recipes that train weights use it. For complete files,
see the minimal recipe's `config.json <../../recipes/minimal/examples/slime/config.json>`__ and `deployment file
<../../recipes/minimal/examples/slime/serve.yaml>`__.

Set Slime's options
-------------------

Slime's native flags go in two places, without the leading ``--``:

- The training hyperparameters go in the job parameter ``options``. They are the batch sizes and iterations, the
  optimizer and learning rate, the loss and advantage flags, and the rollout sampling flags. The list is
  ``SLIME_JOB_OPTIONS`` in `parameters.py <../../reef/train/slime_backend/parameters.py>`__. Set them in ``options`` of
  the parameters that the training gets.
- All other flags go under ``training.options`` of the deployment file. They set the GPUs, the parallelism, the
  memory use, the checkpoints, the model architecture and Slime's rollout engines.

``reef serve`` refuses a hyperparameter in ``training.options``, and a job refuses another flag in its ``options``.
A malformed deployment option fails startup. A job whose options Slime cannot parse fails its check, before its
driver starts. A worker-specific error fails the job.

Reef warns at submission when a known option belongs to another job kind. These settings still pass
through to Slime during the transition. Remove them before a future release refuses them.

- For trajectories, remove ``over-sampling-batch-size``, ``rollout-top-k``, ``rollout-max-response-len``
  and ``rollout-max-context-len``. They control generation. Temperature and top-p can affect training
  on existing samples.
- For file datasets and Harbor tasks, remove ``critic-lr``, ``critic-steps-per-actor`` and
  ``num-critic-only-steps``. These jobs train only an actor. The task-specific checks below still apply.

The options that most deployments set:

.. list-table::
   :header-rows: 1

   * - Options
     - Where
     - What they set
   * - ``global-batch-size``
     - Job
     - Samples per optimizer step. Set it for every job of trajectories.
   * - ``rollout-batch-size``, ``num-rollout``
     - Job
     - Prompts or tasks per rollout, and the rollout count of the learning-rate schedule. Slime requires both.
   * - ``lr``, ``optimizer``, ``advantage-estimator``, ``loss-type``
     - Job
     - The optimizer, the learning rate and the loss.
   * - ``actor-num-nodes``, ``actor-num-gpus-per-node``
     - Deployment
     - The training GPUs.
   * - ``num-gpus-per-node``
     - Deployment
     - The physical GPU count of each node.
   * - ``rollout-num-gpus``, ``colocate``, ``sglang-*``, ``router-*``
     - Deployment
     - Slime's own rollout engines. Configure the serving engines under ``inference.options``
       (`Inference serving <configuration-inference.rst>`__).

The job parameters
------------------

These are the parameters of a Slime job. Pass them in ``parameters`` of `reef.train <recipe-script-api.rst#train>`__, or
in ``parameters`` of a `training request <http-api-training.rst#set-the-job-parameters>`__. ``reef.train`` also takes
the objective in its own argument, ``objective``.

.. list-table::
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Meaning
   * - ``objective``
     - string
     - Required
     - The algorithm that trains: the name of a built-in algorithm of Slime, such as ``sft`` or ``slime_dataset``. A
       recipe can name only the objectives that ``permissions.objectives`` of its ``recipe.yml`` lists. A training
       request can also name the class of an algorithm, as ``package.module:Name``.
   * - ``options``
     - object
     - ``{}``
     - The training hyperparameters (`Set Slime's options`_).
   * - ``algorithm_options``
     - object
     - ``{}``
     - The options of the algorithm. Each option is the worker flag ``--<loss family>-<name>``. For example, ``sdft``
       takes ``{"divergence": "forward"}``. Tinker takes no ``algorithm_options``.
   * - ``save_interval``
     - integer
     - Unset
     - Steps between two saved checkpoints: optimizer steps, or rollout iterations in a task job. Unset saves
       only at the end of the job.
   * - ``resume_step``
     - integer
     - 0
     - Completed batches of trajectories, or completed rollouts of a fixed-consumption dataset or a task job.
       See `Continue an input plan`_.
   * - ``scheduling``
     - object
     - ``{}``
     - How the samples become optimizer steps: ``epochs`` (default 1), ``shuffle`` (default false), ``remainder`` and
       ``packing_length``. ``remainder`` says what to do with a last step that is not full: ``partial`` (default) trains
       it, ``drop`` leaves it out, and ``error`` refuses the job. ``packing_length`` packs the samples into packs of at
       most that many tokens, and a step then counts packs.
   * - ``learning_rate_schedule``
     - object
     - The active schedule
     - A schedule over several jobs: ``name`` and ``peak_learning_rate`` (required), ``warmup_steps``, ``decay_style``
       (``constant``, ``linear`` or ``cosine``), ``decay_steps``, ``min_learning_rate`` and ``initial_learning_rate``. A
       job with the active schedule continues it. Another schedule starts at step 0.
   * - ``load_optimizer_state``
     - boolean
     - Unset
     - ``true`` needs a start checkpoint that holds the optimizer state, and ``false`` starts Adam again. Unset loads the
       state when the checkpoint holds it.
   * - ``harbor``
     - object
     - Unset
     - Runs the tasks of a task job. Required there (`Task jobs on Slime`_).

A flag that both ``algorithm_options`` and ``training.options`` set fails the job's check. Keep it in
``algorithm_options``.

Continue an input plan
----------------------

Use ``resume_step`` only with weights from the same input plan. Keep the original rows, order, batching, epochs,
reference model and schedule horizon. A local checkpoint of the job takes precedence. A step at the end of the
plan runs no more batches. An offset beyond the end fails the job.

Count a partial final batch as one input step. Count a batch even when the optimizer skips its update.
A dataset rollout must consume a fixed number of prompts. An external offset cannot restore a partial rollout,
dynamic filtering, oversampling or a custom rollout function. A task job whose rollouts overlap training continues only
from a checkpoint of such a job, which records the tasks that it trained (`Overlap rollouts with training`_).

For file datasets, ``best_reward`` ranks checkpoints by ``rollout/trained_reward``. Each distinct
rollout with at least one planned token with loss contributes once, even when its segments span
several ranks. Removed and fully masked samples cannot change the score. The metric
``rollout/trained_rollouts`` counts these outcomes. Slime's ``rollout/raw_reward`` remains the
whole-batch diagnostic. If a save is interrupted, the driver restores the diagnostic and the trained
score separately. Older journals keep their single reported reward. Workers predating the trained
metrics still use their reported reward.
Harbor task jobs continue to use verifier scores.

The input step alone cannot restore the learning rate. For a standalone runner, keep the result of
``SaveRoot.schedule_progress(rollout_id)`` beside the matching weights. On a fresh worker, call
``SaveRoot.write_base_start(schedule_progress=progress)`` before submitting the job. The record carries the
actor's scheduler sample count, any recipe schedule with its confirmed updates, and the next rollout ID.
An actor can have zero samples after several critic-only rollouts. SAO uses the rollout ID to continue critic
warm-up. For a positive offset during a run with critic warm-up, supply this record and the matching critic
weights. Keep the original save interval. One trajectory rollout can span several input batches.
Set ``--hf-checkpoint`` and ``--load`` to the exported actor. You can set ``--ref-load`` to a separate reference.
If Slime selects a different checkpoint, the job refuses the startup schedule.
A fresh start from weights resets Adam and random generator state. Use a full checkpoint to keep optimizer state.

With ``--override-opt-param-scheduler``, a local optimizer resume uses the new schedule settings at the saved
sample count. If an older checkpoint lacks that count, an optimizer resume keeps the position Megatron loads.
A weights-only resume from such a checkpoint estimates the count from the rollout size. These older checkpoints
cannot export exact progress. Start a new input plan at zero if you cannot verify the original progress.

Rollout limits in the training image
-----------------------------------

Rebuild the Slime training image and restart its serving session to apply these limits.

- Slime's synchronous loop can draw up to ten times the larger of ``rollout-batch-size`` and
  ``over-sampling-batch-size`` prompt groups per rollout. This leaves room for rejected groups and
  always allows the configured initial draw. If a filter still cannot fill the batch, the job fails
  before training. Check the filter acceptance rate and the dataset before restarting.
- The built-in HTTP client allows 30 minutes per generation POST, including connection waits and retries.
  It makes at most three attempts and retries only connection setup and pool acquisition failures.
  A read failure, an HTTP error or a failed distributed request may follow generation, so Slime
  propagates the error without sending the prompt again. Custom generators supply their own limits.
- For custom rollout functions the workers compare the samples converted for training with the
  samples assigned to optimizer steps across all data-parallel ranks. A mismatch fails the rollout
  before training. Return complete steps for ``global-batch-size``. The ``rollout/dropped_samples``
  metric remains zero on successful rollouts.

What a job of trajectories trains
---------------------------------

A trajectory set gives a job whole conversations. In each conversation, the turns of the agent train, and the other
turns are context. These turns of the agent do not train:

- A turn with ``is_copied_context: true``.
- A turn whose model call ended abnormally. ``metrics.extra.finish_reason`` is then a truncation (``length``,
  ``max_tokens``, ``max_output_tokens`` or ``model_context_window_exceeded``), a stop-string match
  (``stop_sequence``, so the turn stays as context and does not train an unsampled end-of-turn token), ``abort``,
  ``content_filter``, ``refusal``, ``error``, ``failed`` or ``cancelled``. A turn without a finish reason trains.

A trajectory that cannot train is skipped with a warning. A turn can hold an image when the training backend trains on
images (`Upload trajectories <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__). Serve and
train with one chat template, thinking mode included.

How the jobs run
----------------

The model
~~~~~~~~~

- Each scenario trains the model that it names (`The model of a scenario
  <http-api-scenarios.rst#the-model-of-a-scenario>`__). Its jobs load the model's Hugging Face config, tokenizer and
  weights as ``hf-checkpoint``. ``training.options`` cannot set ``hf-checkpoint``.
- Reef derives the architecture flags that ``training.options`` leaves out from the model's config. It knows the layout
  of Llama, Qwen2 and Qwen3 models, dense and MoE, and the ``llama3`` rotary scaling of Llama 3.1, 3.2 and
  3.3. It refuses a model with a rotary scaling that Megatron does not compute, such as ``yarn``, unless
  ``training.options`` sets ``custom-model-provider-path``.
- The architecture flags of ``training.options``, such as ``num-layers`` or ``swiglu``, describe the model of each
  scenario. A model of another type trains when ``training.options`` sets its layout, ``swiglu`` and
  ``normalization``. Otherwise its job fails.
- Of the bundled objectives, ``sft``, ``sao`` and ``slime_dataset`` work with ``context-parallel-size`` above 1. A job
  of another one is refused. An objective of a plugin says so itself
  (``SlimeAlgorithm.supports_context_parallel``).
- A job whose ``options`` turn on ``entropy-coef``, ``kl-coef``, ``use-kl-loss`` or ``use-tis`` is refused when its
  objective does not train that term. ``slime_dataset`` trains ``kl-coef`` only with an ``advantage-estimator`` that reads
  it, such as ``reinforce_plus_plus``: with ``grpo``, ``gspo`` and ``cispo``, set ``use-kl-loss`` and ``kl-loss-coef``.
- A job with a KL term (``kl-coef`` other than 0, or ``use-kl-loss``) takes its model as the reference model, unless
  ``training.options`` names ``ref-load``.

Turns and checkpoints
~~~~~~~~~~~~~~~~~~~~~

- The deployment runs one Slime job at a time: the jobs of its scenarios take turns on the training GPUs. A task
  job of another scenario stops the rollout engines of the scenario before it.
- ``save``, ``save-hf`` and ``critic-save`` name the deployment's save root. Each scenario trains in a save root of
  its own under ``reef-scenarios/`` there, with the same layout, so its checkpoint retention keeps its own rollouts.
  A ``load`` in the save root moves with it; a ``load`` elsewhere, such as converted starting weights, stays.
- On a fresh start, ``load`` can name a supported local Hugging Face actor. A separate ``ref-load`` supplies the
  reference model. If Slime substitutes another path for an explicit actor directory with ``config.json``, Reef
  stops before it allocates workers. An empty save root still uses the configured starting weights.
- A scenario that trained before this layout keeps the deployment's save root. A deleted scenario's save root moves
  to ``reef-scenarios-archive/``.
- For multi-node training, use a checkpoint directory that the training host can read. See
  `checkpoint cadence <../user-guide/operate.rst#set-the-checkpoint-cadence>`__.

Publish full weights from a standalone runner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a full-weight job, pass a synchronous ``publish_checkpoint(job_id, checkpoint)`` function to
``start_single_job`` or ``start_slime_runner``. The second argument is the job's ``SavedCheckpoint``. Read its
``artifact_path`` without modifying it. Return ``None`` only after the destination durably holds the export.
Use the job ID and ``checkpoint.step`` as an idempotency key. A crash after upload can repeat the call.
Set a deadline on the transfer and check for cancellation in the publisher. The runner waits for the call
before training again or reporting success. An exception stops the job and keeps the export pinned.

Retention counts the checkpoint pair against the usual cap. While the publisher runs, other jobs can reserve
space and evict unpinned pairs. A blocked reservation names the pending job, step and rollout. When the
publisher returns, Reef records its acknowledgement and permits eviction. A job's recorded paths can then
expire. Use the durable copy after that point.

A restarted job offers a pending checkpoint before continuing. To resolve a recorded checkpoint after a
terminal failure or with no space to start workers, use the same ``SaveRoot.of_options(save_hf, save)``:

- Call ``root.retry_publication(job_id, rollout_id, step, publish_checkpoint=publish)`` to retry just the transfer.
  After an interrupted save, first confirm the previous workers have stopped. Reef finishes the matching
  save record if the native checkpoint and export are complete. When both the save intent and receipt
  remain, they must agree on the save, including its optimizer flag, reward, schedule and publication.
  If the job entry is missing, Reef can restore missing start files and metrics. It checks the rollout,
  objective, algorithm state, schedule and native sample counts before and after the transfer. A mismatch
  keeps the export pinned. Restore the original state before retrying. The retry preserves the job's
  checkpoint list and result. On a shared save root, the export marker records the root ID so a worker
  can finish the save on another mount even before the start link exists. Keep the root ID file when
  moving the save. An older marker without a root ID needs the original path or a matching start link.
- Only if the export is no longer needed, call ``root.abandon_publication(job_id, rollout_id, step)``. This
  records abandonment before allowing eviction. If the save receipt remains but the export marker is
  missing, Reef still checks the owner, step and saved state before accepting abandonment. Neither operation
  can interrupt a publisher already running.

Without a publisher, new saves use the existing retention policy. Upgrade every runner sharing a root before
enabling the hook. Resolve all pending transfers before rolling back.

Checks that fail a job
~~~~~~~~~~~~~~~~~~~~~~

- A step in which zero tokens contribute to the loss fails the job before the iteration trains. The error names the
  Slime options that remove, select or mask samples.
- For sample jobs, Slime checks each unstarted optimizer step against the workers' data-parallel and virtual
  pipeline layout before it trains. When a partial step cannot fill the required microbatches, the error reports
  its row count and the required minimum or alignment.

.. warning::

   With ``colocate``, ``offload``, ``offload-train`` or ``advantage-estimator: ppo``, the sleeping workers keep no
   CPU copy of their buffers. Their optimizer step can then write zeros into the weights with expandable segments,
   so Reef refuses expandable segments: ``expandable_segments:True`` in ``PYTORCH_CUDA_ALLOC_CONF`` or
   ``PYTORCH_ALLOC_CONF``, or ``SLIME_ENABLE_EXPANDABLE_SEGMENTS=1``. This check permits ``use-critic`` alone, but
   task jobs refuse it (`Engines and estimator <#engines-and-estimator>`__).

Train without an inference engine
---------------------------------

For supervised fine-tuning on uploaded trajectories or imported records, set ``inference.backend: none`` in the
deployment file.

- Upload trajectories with the `trajectory upload <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__,
  or import records with ``POST /reef/records``.
- Name the starting weights with the model of the scenario: ``--model`` of ``reef recipe run``, or ``model`` of
  ``POST /reef/scenarios``. The trainer uses the GPUs of ``training.options.actor-*``.
- Leave out the inference engine settings and the ``teacher`` section.
- Inference routes return 404.

Task jobs on Slime
------------------

A task job runs Harbor tasks on Slime's rollout engines and trains on the verifier rewards. The tasks are the ``train``
tasks of a benchmark that the scenario uses. A recipe can make tasks with ``register_tasks`` and train on them, as the
`continual environments recipe <../../recipes/beta/continual_envs/README.md>`__ does. Start the rollout
engines in the deployment file (``serve.yaml``):

.. code:: yaml

   training:
     backend: slime
     options:
       colocate: true
       rollout-num-gpus-per-engine: 1
       use-dynamic-batch-size: true
       max-tokens-per-gpu: 4096

Give the training its tasks and the objective ``slime_dataset``, in ``src`` of the recipe:

.. code:: python

   # "tasks/fix-parser" is the directory of one Harbor task.
   tasks = reef.register_tasks(key="tasks-0", directories=["tasks/fix-parser"], split="train")
   reef.train(key="job-0", sets=[tasks], objective="slime_dataset", parameters=reef.config["job_parameters"])

Set the parameters in the recipe's ``config``, here in a file for ``--config`` (``config.json``):

.. code:: json

   {
     "job_parameters": {
       "save_interval": 10,
       "harbor": {"sandbox": "modal", "concurrency": 8},
       "options": {
         "advantage-estimator": "grpo",
         "num-rollout": 100000000,
         "rollout-batch-size": 4,
         "n-samples-per-prompt": 4,
         "global-batch-size": 16,
         "rollout-max-response-len": 2048
       }
     }
   }

Set the optimizer and learning-rate flags in ``options`` too.

``harbor`` has these keys. Each one is optional:

.. list-table::
   :header-rows: 1
   :widths: 25 12 13 50

   * - Key
     - Type
     - Default
     - Meaning
   * - ``sandbox``
     - string
     - ``docker``
     - Where the tasks run: ``docker``, ``e2b`` or ``modal``.
   * - ``concurrency``
     - integer
     - ``2``
     - The most rollouts that run at once. When the sandbox provider refuses a sandbox for want of capacity, that
       rollout fails, and the job runs fewer at once until the provider accepts more.
   * - ``agent``
     - object
     - Terminus 2
     - A Harbor agent config, with the placeholders ``{model}``, ``{base_url}`` and ``{api_key}``.
   * - ``agent_host``
     - string
     - Unset
     - The host at which an agent in the sandbox reaches the training host. Unset is for an agent on that host.
   * - ``verifier_timeout_reward``
     - number
     - Unset
     - The score of a rollout whose verifier timed out. Unset leaves it without a score.
   * - ``scaffold_tolerance``
     - integer
     - ``8``
     - The most tokens at the end of a prompt that the next prompt may drop while the rollout stays in one training row.
   * - ``max_weights_age``
     - integer
     - Unset
     - For `Overlap rollouts with training`_: the most steps between the weights that sample a task and its step.

**Training rows.** A rollout trains as one row while each prompt of its model calls extends the calls before it. A
prompt that does not, such as one whose chat template drops earlier thinking or whose history the agent compacted,
starts another row with its full prompt. So every sampled token trains once, after the prompt that its sampler read.
The exception is a prompt that drops tokens within ``scaffold_tolerance`` and then repeats the previous output exactly:
the row continues and keeps those tokens, which the later sampler did not read. The rows of one rollout share its score
and advantage, count as one rollout in the loss, and train in one optimizer step. On Tinker, the single step needs an
objective whose ``rollout_unit`` is ``"attempt"`` or ``"comparison_set"``. With ``"sample"``, which ``sft`` uses, the
rows can train in separate steps. Each further row repeats prompt tokens, which costs training time. The job metrics
``rollout_rows`` and ``multi_row_rollouts`` count the rows, and the rollouts with more than one.

**Waiting agents.** While an agent runs a tool, its conversation stays in the KV cache of an engine only as long as there
is room. After that the engine computes the whole conversation again at the agent's next call. The job metric
``reusable_prompt_tokens`` counts the prompt tokens that the engines had computed for the same agent before, and
``recomputed_prompt_share`` is the share of them that they computed again. The first calls after a weight update do not
count, because the update always clears the cache. With few reusable tokens the share says little. Above 0.15 the job
logs a warning. A share can also rise without a full cache: the router moved an agent to another engine, the prefix
cache is off, or a hybrid model such as Qwen3.5 can resume only at some positions. The engines also keep the
conversations in the host's memory where they can. When that is full too, or off, give it more memory (`Keep
conversations in host memory <configuration-inference.rst#keep-conversations-in-host-memory>`__).

**Several engines.** All calls of one rollout go to one engine, which already holds its conversation. A new rollout
starts on the engine that answers the fewest rollouts at that moment. To choose the engines another way, set
``router-policy``, ``router-assignment-mode``, ``router-balance-abs-threshold`` or ``router-balance-rel-threshold`` in
``training.options``. Jobs that sample a prompt dataset keep Slime's policy, ``cache_aware``. Engines
restart when the policy changes, so they do between a task job and a job of another kind.

**On Tinker.** A task job on Tinker takes the parameter ``rollout`` in place of ``harbor``, with the same keys
except ``max_weights_age``, and these:

- ``rollouts_per_task``, at least 2, in place of Slime's option ``n-samples-per-prompt``. It is required.
- ``max_failed_fraction``, between 0 and 1: the job fails before it trains when a larger share of its rollouts failed.
- ``step_deadline_seconds`` sets the cutoff for starting the next task. The first task always runs.
  Every task that starts finishes all of its rollouts, which can extend the step past the cutoff.
  Slime's ``harbor`` refuses this setting.

The objective is then an algorithm of Tinker, such as ``group_mean_baseline``. Tinker trains a task only when at least
two of its rollouts give a training sample.

A task job refuses these settings, because Reef supplies the tasks, the rollouts and the scores:

- the job parameters ``scheduling`` and ``learning_rate_schedule``;
- ``rollout-top-p`` other than 1, and ``over-sampling-batch-size`` other than ``rollout-batch-size``;
- a fixed ``micro-batch-size``, because the training rows of a step vary: set ``use-dynamic-batch-size`` with
  ``max-tokens-per-gpu``;
- ``log-passrate``, because Slime counts one reward per rollout and a rollout can train as several rows;
- ``group-rm``, ``reward-key``, ``data-source-path``, ``custom-generate-function-path``, ``partial-rollout``,
  ``dynamic-sampling-filter-path`` and ``use-rollout-routing-replay``;
- ``rollout-function-path``, except for the function of `Overlap rollouts with training`_.

Engines and estimator
~~~~~~~~~~~~~~~~~~~~~

- Set ``rollout-num-gpus`` for separate rollout GPUs, or ``colocate`` to share the training GPUs. LoRA actors cannot
  use rollout engines.
- Task jobs need an estimator without a critic, such as ``grpo``. They refuse
  ``advantage-estimator: ppo`` and ``use-critic``.
- With Harbor and ``advantage-estimator: reinforce_plus_plus``, ``gamma`` discounts once per sampled token
  with an active loss mask, also across the training rows of one rollout. The last active token receives the
  verifier reward. A ``kl-coef`` penalty is summed within its own row only. Masked observations and
  prompts consume no discount steps. A fully masked trial contributes zero. The default ``gamma: 1`` keeps
  its existing behavior. Upgrading the training image changes non-unit discounts on jobs with masked
  context between actions. Prompt datasets and custom advantage functions keep their own rules.
- An estimator that compares the samples of a prompt needs ``n-samples-per-prompt`` of at least 2 in a task job:
  ``grpo``, ``gspo``, ``cispo`` and ``reinforce_plus_plus_baseline``. With ``disable-rewards-normalization``, one
  sample is enough.

Batches and iterations
~~~~~~~~~~~~~~~~~~~~~~

- Slime runs each task ``n-samples-per-prompt`` times. The verifier rewards of a task form a group for
  ``advantage-estimator`` and ``policy_loss``.
- With Slime's built-in rollout function, ``global-batch-size`` must divide
  ``rollout-batch-size * n-samples-per-prompt``, or the job's check fails. Otherwise Slime would drop the samples after the
  last full optimizer step.
- Each job runs ``ceil(tasks / rollout-batch-size)`` rollout iterations. The last batch repeats tasks to fill it.
  ``save_interval`` counts iterations.
- If an iteration has no trainable group, the job fails with its first rollout error.

Overlap rollouts with training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, an iteration trains after all of its tasks end, so one slow task holds up the step. To train on the tasks
that end first, while the others go on, set this under ``training.options``:

.. code-block:: yaml

   rollout-num-gpus: 1
   rollout-function-path: reef.train.slime_backend.fully_async_tasks.generate_task_batch
   fully-async-group-prefetch-factor: 1

- ``fully-async-group-prefetch-factor`` is the number of further batches of tasks that run during a step.
- A model call that a weight update interrupts continues with the new weights, so one rollout can hold tokens of several
  versions. ``trained-groups.jsonl`` in the job's directory lists, for each trained task, the steps whose weights
  generated it. The metrics ``rollout/weights_age_mean`` and ``rollout/weights_age_max`` count the steps trained since
  the oldest of them.
- Slime's ``use-tis`` is on, so the loss of each token is weighted by its probability under the current weights over the
  one that sampled it, at most ``tis-clip``. Turn it off with ``use-tis: false`` in the job's options. It stays off with
  ``use-rollout-logprobs``, except for the ``reinforce`` loss.
- ``harbor.max_weights_age`` in the job's parameters limits the age. A step then waits for a slow task that would pass
  it. The limit is at least ``1 + fully-async-group-prefetch-factor``. There is none by default.
- A checkpoint does not wait for running tasks. After a restart, the job runs each task that its last checkpoint did
  not train again from its start. Each task still trains once.
- Dataset jobs do not support this function, so the job's check refuses them.
- Rollouts need their own GPUs: the job's check refuses ``colocate``, ``offload-rollout`` and a
  ``flush-cache-interval`` other than 1.

Sampling and chat
~~~~~~~~~~~~~~~~~

- The engines accept system, user and assistant text only.
- Slime supplies the temperature, top-p, top-k, stop conditions and the trial seed. Trial settings override matching
  agent options.
- The smallest response-token limit of the agent, the trial and the job applies.
- ``rollout-max-context-len`` and ``sglang-context-length`` limit the prompt and reply together. If both are set,
  the smaller limit applies. When the prompt fills the window, the default agent stops and the verifier scores
  its work so far.
- A reply that ends at a ``rollout-stop`` string that is not a special token keeps that string, unlike an OpenAI
  reply. The text then matches the tokens that train.
- The text of a reply has no special tokens, also with ``rollout-skip-special-tokens: false``. The chat template puts
  the end-of-turn token back in the next prompt, so that token still trains. An earlier reply with another special
  token, such as ``<|endoftext|>`` at its end, differs from its form in the next prompt, which then starts another
  training row.
- Set the chat template defaults with ``apply-chat-template-kwargs``. An agent can override single keys.

Scores and excluded rollouts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- A numeric zero counts as a score.
- Reef excludes a rollout when the model aborts a response, the final response ends before it is complete, or the
  verifier returns no finite primary reward.
- Reef excludes a rollout when a model call returns HTTP 401 or 402, or its final call returns 403, 429 or a 5xx
  status. Reef checks the agent's requests that declared tools. When the trial reports an error, Reef also checks
  its final request.
- Verifier timeouts are unscored by default. Set ``harbor.verifier_timeout_reward`` to a number to score them.
- The job metrics ``failed_rollouts`` and ``scored_share`` give the count of the rollouts that failed and the share
  that has a score.
- ``rollout/raw_reward`` and ``best_reward`` checkpoint retention use the mean of the iteration's verifier scores.
  A scored zero counts in this mean. An unscored trial contributes no score.
- Score centering records the top ``score-centering-top-k`` log probabilities of each sampled token.

Hosts and credentials
~~~~~~~~~~~~~~~~~~~~~

- Install the support of ``harbor.sandbox`` on the host of the Ray actor: Docker, ``reef-infra[e2b]`` or
  ``reef-infra[modal]``.
- Set ``harbor.agent_host`` for sandboxed agents.
- A killed job leaves its Docker containers running. Its next driver removes them before it starts rollouts. E2B and
  Modal sandboxes end at their time limit.
- The actor inherits from the training service the E2B credentials, API and sandbox URLs and domain, and the Modal
  credentials.
