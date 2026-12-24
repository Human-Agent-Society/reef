Slime training options and jobs
===============================

Slime reads its settings from two places. The deployment file (``serve.yaml``) sets the GPUs and the layout of the
workers under ``training.options``. The recipe sets the parameters of each job, with the training hyperparameters. This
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

The recipe sets the hyperparameters. A recipe file (``recipe.yaml``) has them in
``recipe.config.job-parameters.options``, here of `SFT
<../user-guide/recipes/sft.rst>`__, whose page has the whole file:

.. code:: yaml

   model: Qwen/Qwen3-8B
   recipe:
     config:
       job-parameters:
         options:
           global-batch-size: 32
           rollout-batch-size: 32
           num-rollout: 100000000
           lr: 1e-5

In a recipe directory, ``src`` gives the parameters to each training that it starts. For example, the `minimal
recipe <../../recipes/minimal/README.md>`__ takes them from ``job_parameters`` of its `config.json
<../../recipes/minimal/examples/slime/config.json>`__, beside its `deployment file
<../../recipes/minimal/examples/slime/serve.yaml>`__.

Set Slime's options
-------------------

Slime's native flags go in two places, without the leading ``--``:

- The training hyperparameters go in the job parameter ``options``. They are the batch sizes and iterations, the
  optimizer and learning rate, the loss and advantage flags, and the rollout sampling flags. The list is
  ``SLIME_JOB_OPTIONS`` in `parameters.py <../../reef/train/slime_backend/parameters.py>`__. Set them in the recipe, or
  in ``parameters.options`` of a training request.
- All other flags go under ``training.options`` of the deployment file. They set the GPUs, the parallelism, the
  memory use, the checkpoints, the model architecture and Slime's rollout engines.

``reef serve`` refuses a hyperparameter in ``training.options``, and a job refuses another flag in its ``options``.
A malformed deployment option fails startup. A job whose options Slime cannot parse fails its check, before its
driver starts. A worker-specific error fails the job.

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

These are the parameters of a Slime job. Set them in ``recipe.config.job-parameters`` of a recipe file, or in
``parameters`` of a `training request <http-api-training.rst#set-the-job-parameters>`__:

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
     - The algorithm that trains: a built-in name, such as ``sft`` or ``slime_dataset``, or a ``package.module:Name``
       reference.
   * - ``options``
     - object
     - ``{}``
     - The training hyperparameters (`Set Slime's options`_).
   * - ``algorithm_options``
     - object
     - ``{}``
     - The options of the algorithm, by name without its prefix.
   * - ``save_interval``
     - integer
     - Unset
     - Steps between two saved checkpoints: optimizer steps, or rollout iterations in a task or dataset job. Unset saves
       only at the end of the job.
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
     - ``true`` needs a start checkpoint that holds the optimizer state, and ``false`` starts Adam again. Unset keeps the
       live state when the job continues on the same workers. New workers load the state when the checkpoint holds it.
       With a weights-only checkpoint, they start Adam again.
   * - ``harbor``
     - object
     - Unset
     - Runs the tasks of a task job. Required there (`Task jobs on Slime`_).
   * - ``dataset``
     - object
     - Unset
     - The prompts of a dataset job (`Dataset jobs on Slime`_).

How the jobs run
----------------

The model
~~~~~~~~~

- Each scenario trains the model that it names (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__). Its
  jobs load the model's Hugging Face config, tokenizer and weights as ``hf-checkpoint``. ``training.options`` cannot set
  ``hf-checkpoint``.
- Reef derives the architecture flags that ``training.options`` leaves out from the model's config. It knows the layout
  of Llama, Mistral, Qwen2 and Qwen3 models, dense and MoE.
- The architecture flags of ``training.options``, such as ``num-layers`` or ``swiglu``, describe the model of each
  scenario. A model of another type trains when ``training.options`` sets its layout, ``swiglu`` and
  ``normalization``. Otherwise its job fails.
- A job with a KL term (``kl-coef`` other than 0, or ``use-kl-loss``) takes its model as the reference model, unless
  ``training.options`` names ``ref-load``.

Turns and checkpoints
~~~~~~~~~~~~~~~~~~~~~

- The deployment runs one Slime job at a time: the jobs of its scenarios take turns on the training GPUs. A task or
  dataset job of another scenario stops the rollout engines of the scenario before it. Slime may keep the training
  GPUs allocated between jobs.
- ``save``, ``save-hf`` and ``critic-save`` name the deployment's save root. Each scenario trains in a save root of
  its own under ``reef-scenarios/`` there, with the same layout, so its checkpoint retention keeps its own rollouts.
  A ``load`` in the save root moves with it; a ``load`` elsewhere, such as converted starting weights, stays.
- A scenario that trained before this layout keeps the deployment's save root. A deleted scenario's save root moves
  to ``reef-scenarios-archive/``.
- For multi-node training, use a checkpoint directory that the training host can read. See
  `checkpoint cadence <../user-guide/operate.rst#set-the-checkpoint-cadence>`__.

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
   task and dataset jobs refuse it (`Engines and estimator <#engines-and-estimator>`__).

Train without an inference engine
---------------------------------

For supervised fine-tuning on uploaded trajectories or imported records, set ``inference.backend: none`` in the
deployment file.

- Upload trajectories with the `trajectory upload <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__,
  or import records with ``POST /reef/records``.
- Name the starting weights with the recipe file's ``model``. The trainer uses the GPUs of
  ``training.options.actor-*``.
- Leave out the inference engine settings, the ``teacher`` section and the ``generator`` section.
- Mount no composite recipe on the scenarios.
- Inference routes return 404.

Task jobs on Slime
------------------

A task job runs Harbor tasks on Slime's rollout engines and trains on the verifier rewards. Start the rollout
engines in the deployment file (``serve.yaml``):

.. code:: yaml

   training:
     backend: slime
     options:
       colocate: true
       rollout-num-gpus-per-engine: 1

Set the job parameters in the recipe file (``recipe.yaml``), here of a
`generated-task recipe <../user-guide/recipes/generated-tasks.rst>`__:

.. code:: yaml

   recipe:
     implementation: reef.plugins.samples:WeightTrainingRecipe
     report: reef.plugins.samples:ScoredRolloutReport
     config:
       job-parameters:
         objective: slime_dataset
         save_interval: 10
         harbor:
           sandbox: modal
           concurrency: 8
         options:
           advantage-estimator: grpo
           loss-type: policy_loss
           num-rollout: 100000000
           rollout-batch-size: 4
           n-samples-per-prompt: 4
           global-batch-size: 16
           rollout-max-response-len: 2048
   pipeline:
     samples:
       module: reef.plugins.samples:GeneratedTaskSamples
     jobs:
       module: reef.plugins.samples:GeneratedTaskJobData

Name the built-in algorithm ``slime_dataset`` as the ``objective``. It accepts task and dataset jobs. Set the
optimizer and learning-rate flags in ``options``.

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
     - The rollouts that run at once.
   * - ``agent``
     - object
     - Terminus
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
     - The most tokens at the end of a prompt that the next prompt may drop, while the response after them still trains.

``step_deadline_seconds`` is a key of Tinker's ``rollout`` only. Slime's ``harbor`` refuses it.

A task job refuses these settings, because Reef supplies the tasks, the rollouts and the scores:

- the job parameters ``scheduling`` and ``learning_rate_schedule``;
- ``rollout-top-p`` other than 1, and ``over-sampling-batch-size`` other than ``rollout-batch-size``;
- ``group-rm``, ``reward-key``, ``data-source-path``, ``custom-generate-function-path``, another
  ``rollout-function-path``, ``partial-rollout``, ``dynamic-sampling-filter-path`` and ``use-rollout-routing-replay``.

Engines and estimator
~~~~~~~~~~~~~~~~~~~~~

- Set ``rollout-num-gpus`` for separate rollout GPUs, or ``colocate`` to share the training GPUs. LoRA actors cannot
  use rollout engines.
- Task and dataset jobs need an estimator without a critic, such as ``grpo``. They refuse
  ``advantage-estimator: ppo`` and ``use-critic``.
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
- With another rollout function, the workers report the dropped samples as the ``rollout/dropped_samples`` metric,
  and warn when the count is not zero.
- Each job runs ``ceil(tasks / rollout-batch-size)`` rollout iterations. The last batch repeats tasks to fill it.
  ``save_interval`` counts iterations.
- If an iteration has no trainable group, the job fails with its first rollout error.

Sampling and chat
~~~~~~~~~~~~~~~~~

- The engines accept system, user and assistant text only.
- Slime supplies the temperature, top-p, top-k, stop conditions and the trial seed. Trial settings override matching
  agent options.
- The smallest response-token limit of the agent, the trial and the job applies.
- ``rollout-max-context-len`` and ``sglang-context-length`` limit the prompt and reply together. If both are set,
  the smaller limit applies. When the prompt fills the window, the default agent stops and the verifier scores
  its work so far.
- A reply that ends at a ``rollout-stop`` string keeps that string, unlike an OpenAI reply. The text then matches the
  tokens that train.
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
- ``rollout/raw_reward`` and ``best_reward`` checkpoint retention use the mean of the iteration's verifier scores.
  A scored zero counts in this mean. An unscored trial contributes no score.
- Score centering records the top ``score-centering-top-k`` log probabilities of each sampled token.

Hosts and credentials
~~~~~~~~~~~~~~~~~~~~~

- Install the support of ``harbor.sandbox`` on the host of the Ray actor: Docker, ``reef-infra[e2b]`` or
  ``reef-infra[modal]``.
- Set ``harbor.agent_host`` for sandboxed agents.
- The actor inherits from the training service the E2B credentials, API and sandbox URLs and domain, and the Modal
  credentials.

Dataset jobs on Slime
---------------------

A dataset job trains on a Slime prompt dataset, on request. Mount a recipe file (``recipe.yaml``) whose jobs class
is ``DatasetJobData``, with the objective ``slime_dataset``. The recipe makes no samples:

.. code:: yaml

   recipe:
     implementation: reef.plugins.samples:WeightTrainingRecipe
     config:
       training-mode: manual
       job-parameters:
         objective: slime_dataset
         options:
           advantage-estimator: grpo
           num-rollout: 100000000
           rollout-batch-size: 32
           n-samples-per-prompt: 8
           global-batch-size: 256
   pipeline:
     jobs:
       module: reef.plugins.samples:DatasetJobData

``DatasetJobData`` implements only ``manual``, so the recipe sets ``training-mode: manual``. Reef refuses the
recipe with ``auto``.

Send ``POST /reef/train`` with the dataset:

.. code:: json

   {"text": "GRPO on the prompts", "session": "s", "artifact_id": "artifact-1",
    "parameters": {"dataset": {"path": "/data/prompts.jsonl", "epochs": 1}, "save_interval": 10}}

- Use an absolute ``dataset.path`` on the Ray cluster. Reef sets ``data-source-path`` from the request.
- Set Slime's dataset and reward plugin options under ``training.options`` in the deployment file. Set the batch
  sizes and the estimator in the job's ``options``.
- Each epoch budgets one rollout per ``rollout-batch-size`` usable prompts. Reef counts the prompts after Slime
  applies its length limit. Choose a batch size that divides that count.
- An incompatible dataset fails before generation. Oversampling and rollout filters can change which prompts train.
- ``save_interval`` counts rollout iterations. Omit it to save only at the end of the job.
- Startup cannot check a custom ``rollout-function-path``, because it can return any number of samples. When Slime
  drops samples of such a rollout after the last full optimizer step, the worker logs the planned and converted
  sample counts.
