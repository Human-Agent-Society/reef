Write an algorithm
==================

An algorithm is the class of a recipe that the training service runs. Once for each job it says what the job
trains, and at each optimizer step it gives the loss. A recipe names it in its attribute ``algorithm``
(`Write a recipe <write-a-recipe.rst#the-algorithm-training>`__).

The base class is ``Algorithm`` (`objectives.py <../../reef/train/objectives.py>`__): it defines the name and
``prepare_job``. The loss runs in the training backend, so ``Algorithm`` has one subclass for each backend, which
says how a class gives its loss: ``TinkerAlgorithm`` for Tinker and Spindle, and ``SlimeAlgorithm`` for Slime. An
algorithm is one class for each backend that the method supports. This page gives every member of the three
classes.

What the training service calls
-------------------------------

.. code:: text

   # training service, once for each job
   signal = algorithm.prepare_job(data, state)       # train or skip, the advantages, the next state
   if signal.action == "skip":
       return                                        # the job trains nothing and saves no checkpoint

   # Tinker: for each optimizer step of the job
   inputs = algorithm.inputs(rows, base_logprobs, kl_coef=...)
   tinker.forward_backward(algorithm.loss_fn, inputs)

   # Slime: for each optimizer step of the job
   rows = [algorithm.shape_sample_row(sample) for sample in step]       # in the training service
   batch = algorithm.build_rollout_data(payload, rows)                  # in the training service
   actor_pre_train(actor, batch)                                        # on the GPU workers, a worker hook
   loss, metrics = loss_hook(args, micro_batch, logits, ...)            # on the GPU workers, a worker hook

The base class: ``Algorithm``
-----------------------------

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``name``
     - Yes
     - The algorithm's name. The parameter ``objective`` of each job holds it. On Slime it is also the prefix of
       the algorithm's flags.
   * - ``prepare_job(data, state)``
     - No
     - Called once for each job, with all the samples of the job and the state that the job before returned.
       Returns a ``TrainingSignal``: ``train`` or ``skip``, the next state, metrics, and optionally one advantage
       for each trajectory. It changes neither argument, and it runs without a GPU. The default trains every job
       without advantages.
   * - ``supports_multiple_epochs``
     - No
     - Whether a job may train its data more than once. The default is ``False``: Reef refuses a job with
       ``epochs`` above 1.
   * - ``rollout_unit``
     - No
     - The rows that one optimizer step keeps together: ``"sample"``, the default, or ``"comparison_set"``.

``prepare_job`` gets the complete data of the job. A statistic over a group of samples, such as an advantage
relative to the group's mean, is computed there, so that it does not depend on how the backend cuts the job into
steps. This class gives each run its score as the advantage
(`test_offline_pipeline.py <../../tests/recipe/test_offline_pipeline.py>`__):

.. code:: python

   class ScoredRuns(ImportanceSamplingLoss):
       """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

       name = "scored"

       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           # The state is what the job before returned: here the count of the jobs.
           jobs = int(state.get("jobs", 0)) + 1
           # One advantage for each trajectory of the job, in the order of the job's data.
           advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
           return TrainingSignal("train", {"jobs": jobs}, {"jobs": jobs}, advantages)

On Tinker and Spindle: ``TinkerAlgorithm``
------------------------------------------

Tinker computes the loss on its side. The class names a loss of Tinker and shapes the values that the loss reads
(`losses.py <../../reef/train/tinker_backend/losses.py>`__).

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``loss_fn``
     - Yes
     - The name of a built-in loss of Tinker, such as ``cross_entropy`` or ``importance_sampling``.
   * - ``inputs(rows, base_logprobs, kl_coef)``
     - Yes
     - The ``loss_fn_inputs`` of each row: one dictionary for each row of ``rows``, in their order.
   * - ``uses_rollout_log_probs``, ``uses_advantages``
     - No
     - Whether ``inputs`` reads each row's rollout log probabilities and its advantage. Both default to ``True``.
   * - ``needs_base_logprobs``, ``check_kl_coef``
     - No
     - For a loss with a KL penalty to the base model.

The built-in ``sft`` algorithm on Tinker is the whole contract in one class:

.. code:: python

   class CrossEntropyLoss(TinkerAlgorithm):
       """Supervised fine-tuning: Tinker's ``cross_entropy`` on every response token the loss mask selects."""

       name = "sft"
       loss_fn = "cross_entropy"
       uses_rollout_log_probs = False
       uses_advantages = False
       # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
       supports_multiple_epochs = True

       def check_kl_coef(self, kl_coef: float) -> None:
           if kl_coef:
               raise ValueError("sft trains no KL penalty; set kl-coef to 0")

       def inputs(
           self, rows: Sequence[TokenRow], base_logprobs: Sequence[Sequence[float]], *, kl_coef: float
       ) -> list[dict[str, list[Any] | MatrixInput]]:
           # Position i predicts token i+1; prompt positions weigh 0.
           return [
               {
                   "target_tokens": list(row.tokens[1:]),
                   "weights": [0.0] * (len(row.tokens) - len(row.mask) - 1) + [float(mask) for mask in row.mask],
               }
               for row in rows
           ]

`recipes/tttd/tinker.py <../../recipes/tttd/tinker.py>`__ is an algorithm with its own ``prepare_job`` and
``inputs``.

On Slime: ``SlimeAlgorithm``
----------------------------

On Slime the loss runs in the GPU workers of Megatron, in another process than the training service. So a Slime
algorithm has two files:

.. code:: text

   recipes/<name>/slime/
     algorithm.py    the algorithm class and its settings; runs in the training service; imports no torch
     worker.py       the functions that the GPU workers call; imports torch

**The class** (`algorithm.py <../../reef/train/slime_backend/algorithm.py>`__ is the base class):

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``loss_type``
     - Yes
     - The ``--loss-type`` of Slime: ``custom_loss`` for a loss of your own, ``policy_loss`` or ``sft_loss`` for
       one of Slime's. Reef sets the option for the deployment.
   * - ``validate_specific_args(args, source)``
     - Yes
     - Checks the backend's arguments for this algorithm, and raises for a deployment that the loss cannot train.
   * - ``worker_module``
     - For a loss of your own
     - The dotted path of the module with the worker functions, such as ``recipes.sdft.slime.worker``.
   * - ``parse_specific_options``, ``apply_driver_options``
     - No
     - Parse the algorithm's own flags, ``--<name>-<option>``, which a deployment sets under ``recipe.algorithm``.
   * - ``shape_sample_row``, ``build_rollout_data``
     - No
     - The row of one sample, and the batch of one step. The default row is the tokens, the loss mask, the rollout
       log-probabilities and the reward.
   * - ``advantages``
     - No
     - ``"required"``, ``"forbidden"`` or ``"optional"``: whether ``prepare_job`` gives advantages.
   * - ``train``
     - No
     - Runs one optimizer step on the worker groups. Override it for an algorithm with a second model, such as
       a critic.

SDFT's class sets only the names, because its base class ``DistillAlgorithm`` holds the rest
(`recipes/sdft/slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   # The teacher is the policy at the start of the step; a second pass over
   # the data would distil a teacher the first pass already moved away from.
   supports_multiple_epochs = False
   settings_type = SdftSettings
   worker_module = "recipes.sdft.slime.worker"

**The worker functions.** A decorator names the point of the step at which the worker calls a function:

.. list-table::
   :header-rows: 1

   * - Decorator argument
     - The worker calls the function
   * - ``custom_loss_function_path``
     - For each micro-batch, for the loss. The algorithm's ``loss_type`` is ``custom_loss``.
   * - ``custom_pg_loss_function_path``
     - For each micro-batch, for the per-token term of Slime's ``policy_loss``.
   * - ``custom_advantage_function_path``
     - Before the loss, for advantages that need the model, such as a critic's values.
   * - ``reef_actor_pre_train_hook_path``
     - Once before each optimizer step, with the samples of the step.
   * - ``reef_actor_init_hook_path``
     - Once when the worker starts.

SDFT's loss function (`recipes/sdft/slime/worker.py <../../recipes/sdft/slime/worker.py>`__):

.. code:: python

   @worker_hook("custom_loss_function_path")
   def sdft_loss(
       args: Namespace,
       batch: dict[str, Any],
       logits: torch.Tensor,
       sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
   ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

`Example: SDFT <../user-guide/evolve-your-model.rst>`__ goes through both files.

An algorithm with a second model
--------------------------------

- **A critic.** SAO trains a value model beside the policy. The deployment turns the critic on with Slime's option
  ``training.options.use-critic``, and ``SaoAlgorithm`` refuses a deployment without it. The class's ``train``
  method runs the critic's updates and then the policy's update
  (`recipes/sao/slime/algorithm.py <../../recipes/sao/slime/algorithm.py>`__).
- **A teacher.** A distillation algorithm reads a teacher's distribution. The teacher is the model itself (SDFT),
  a checkpoint that the workers load, or a teacher engine that the deployment starts with its ``teacher`` section
  (`recipes/opd/slime/algorithm.py <../../recipes/opd/slime/algorithm.py>`__).

The GPUs and the engine of a second model are settings of the deployment. The algorithm says what it needs, and
checks that the deployment gives it.

Rules
-----

- The module of the class imports no torch, Ray, Slime or Tinker at module scope: a process without the GPU stack
  imports it, to read the algorithm's name and to check a job.
- The class has a constructor without arguments: each process that needs it builds it from its reference.
- On Slime, name the algorithm's own flags ``--<name>-<option>``. A deployment sets a flag in one section only,
  ``recipe.algorithm`` or ``training.options``.
- A ``loss-type`` that a deployment sets must agree with the algorithm's ``loss_type``, or the training service
  does not start.
- The jobs of one deployment can name different algorithms. Reef refuses a second distillation algorithm in one
  run, and an algorithm that gives a data column of another algorithm another type.
- An algorithm supports `score centering <../../reef/train/slime_backend/score_centering/__init__.py>`__ only
  when it declares ``policy_gradient_weight``.

Test it
-------

- ``prepare_job`` without a GPU: ``OfflinePipeline.prepare(job, backend)``
  (`Write a recipe <write-a-recipe.rst#run-the-recipe>`__).
- The loss on small tensors on a CPU, as `test_sdft_worker.py <../../tests/recipes/sdft/test_sdft_worker.py>`__
  does.
- The conventions of a Slime algorithm: add its name to
  `test_slime_algorithm_contract.py <../../tests/slime_backend/test_slime_algorithm_contract.py>`__.
- One job on the GPU stack.
