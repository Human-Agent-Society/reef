Write an algorithm
==================

An algorithm is the part of a recipe that trains each job
(`Write a recipe <write-a-recipe.rst#the-algorithm-training>`__): it decides what the job trains, and gives the loss
of each optimizer step. This page shows the smallest algorithm, then each member of the base classes.

- **You will:** write an algorithm class, name it in a recipe, and test it without a GPU.
- **You need:** a recipe (`Write a recipe <write-a-recipe.rst>`__). To train: a deployment with the class's
  ``training.backend``, and on Slime the `GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__.

The smallest algorithm
----------------------

This class gives each run its score as the advantage. It subclasses ``ImportanceSamplingLoss``, Tinker's
importance-sampling loss that Reef has, and writes only ``prepare_job``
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

The recipe names the class in its attribute ``algorithm``:

.. code:: python

   name: str = "checked"
   report = CheckedReport
   samples = CheckedRuns
   jobs = DistillJobData
   algorithm = ScoredRuns

Each job of the recipe then names the class in its ``objective`` parameter. The test reads a job and the
algorithm's result for it, without a GPU:

.. code:: python

   first = pipeline.next_job()
   assert first is not None and first.parameters == {"objective": f"{__name__}:ScoredRuns"}
   signal = pipeline.prepare(first)
   assert signal.advantages == (0.5, 1.0)
   assert signal.next_algorithm_state == {"jobs": 1}

Compute a group statistic, such as an advantage relative to the group's mean, in ``prepare_job``. It gets the
whole job, so the result does not depend on how the backend cuts the job into steps.

What the training service calls
-------------------------------

The base class is ``WeightAlgorithm`` (`objectives.py <../../reef/train/objectives.py>`__). The loss runs in the
training backend, so an algorithm subclasses the class of its backend: ``TinkerAlgorithm`` (Tinker and Spindle) or
``SlimeAlgorithm``. For both backends, write one class for each.

.. code:: text

   # training service, once for each job
   signal = algorithm.prepare_job(data, state)       # train or skip, the advantages, the next state
   if signal.action == "skip":
       return                                        # the job trains nothing and saves no checkpoint

   # Tinker: for each optimizer step of the job
   inputs = algorithm.inputs(rows, base_logprobs, kl_coef=...)
   tinker.forward_backward(algorithm.loss_fn, inputs)

   # Slime: once for each job, then for each optimizer step of the job
   rows = [algorithm.shape_sample_row(sample) for sample in data]       # in the training service
   batch = algorithm.build_rollout_data(payload, rows)                  # in the training service
   before_train(actor, batch)                                           # on the GPU workers: algorithm.before_train
   for step in steps:
       loss, metrics = loss(args, micro_batch, logits, ...)             # on the GPU workers: algorithm.loss

The members of every algorithm
------------------------------

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``name``
     - Yes
     - The algorithm's name. On Slime it is also the prefix of the algorithm's flags. A job selects a built-in
       algorithm by this name, and your class by its reference: the parameter ``objective`` of each job of the
       recipe holds ``package.module:Class``.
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

Train on Tinker or Spindle: ``TinkerAlgorithm``
-----------------------------------------------

Tinker computes the loss on its side. The class names a loss of Tinker and shapes the values that the loss reads
(`base.py <../../reef/train/tinker_backend/objectives/base.py>`__).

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

Train on Slime: ``SlimeAlgorithm``
----------------------------------

On Slime the loss runs in Megatron's GPU workers, outside the training service. So a Slime algorithm has two
files, and the class names each function of the second one:

.. code:: text

   recipes/<name>/slime/
     algorithm.py    the algorithm class and its settings; runs in the training service; imports no torch
     worker.py       the functions that the GPU workers call; imports torch

**The class** (`base.py <../../reef/train/slime_backend/objectives/base.py>`__ holds the base class). Its members
are in three layers. Most algorithms write only the first:

.. list-table::
   :header-rows: 1

   * - Layer
     - Member
     - What it is
   * - The contract
     - ``name``, ``prepare_job``
     - As on every backend (see above).
   * - The contract
     - ``loss_type``
     - The ``--loss-type`` of Slime: ``custom_loss`` for a loss of your own, ``policy_loss`` or ``sft_loss`` for
       one of Slime's. Reef sets the option for the deployment. Required.
   * - The contract
     - ``loss``, ``token_loss``, ``token_advantages``, ``before_train``, ``at_worker_start``
     - The worker functions. Each attribute names one function as a reference ``package.module:function``, such
       as ``recipes.sdft.slime.worker:sdft_loss``. ``loss`` is required for ``custom_loss``.
   * - The contract
     - ``settings_type``
     - The algorithm's options: a frozen dataclass. Each field ``name`` is the flag ``--<algorithm>-<name>``.
       The recipe file sets the options under ``recipe.algorithm``, and each job of the algorithm carries them in
       its ``algorithm_options`` parameter. A ``bool`` field is a switch, another field takes one value of its type.
       The driver of a job gives the job's options to the workers as these flags. The base class parses the flags,
       checks the type of ``bind``'s config, and writes each value on Slime's arguments as ``<algorithm>_<name>``,
       where the worker functions read it.
   * - The contract
     - ``validate_specific_args(args, source)``
     - Checks the backend's arguments for this algorithm, and raises for a deployment that the loss cannot train.
       Required.
   * - Data shaping
     - ``advantages``, ``shape_sample_row``, ``build_rollout_data``, ``rollout_data_keys``,
       ``rollout_tensor_dtypes``, ``external_batch_keys``
     - Whether ``prepare_job`` gives advantages (``"required"``, ``"forbidden"`` or ``"optional"``); the row of one
       sample and the batch of one step, for an algorithm whose loss reads more than the tokens, the loss mask,
       the rollout log-probabilities and the reward.
   * - Backend plumbing
     - ``train``, ``bind``, ``prepare_rollout``, ``configure_backend_args``, ``configure_critic_args``,
       ``rollout_metrics`` and the ``critic_*`` attributes
     - For an algorithm with a second model, such as a critic (SAO), or a teacher engine (the distillation
       base): how one job runs on the worker groups.

SDFT's class sets only names: its base class ``DistillAlgorithm`` holds the rest
(`recipes/sdft/slime/algorithm.py <../../recipes/sdft/slime/algorithm.py>`__):

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "recipes.sdft.slime.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "recipes.sdft.slime.worker:sdft_loss"

**The worker functions.** The training service sends a job to the workers in one call for each checkpoint that the
job saves. A call holds one or more optimizer steps.

.. list-table::
   :header-rows: 1

   * - Attribute
     - The worker calls the function
     - Signature
   * - ``loss``
     - For each micro-batch, for the loss. The algorithm's ``loss_type`` is ``custom_loss``.
     - ``loss(args, batch, logits, sum_of_sample_mean)`` returns the loss and its metrics.
   * - ``token_loss``
     - For each micro-batch, for the per-token term of Slime's ``policy_loss``, which Reef keeps for an algorithm
       that names ``token_loss``.
     - ``token_loss(args, ppo_kl, log_probs, advantages)`` returns the loss of each token and the clipped
       fraction.
   * - ``token_advantages``
     - Once in each call, before the first optimizer step, for advantages that need the model, such as a critic's
       values. The class sets ``allows_slime_advantage_computation``.
     - ``token_advantages(args, rollout_data)`` sets ``advantages`` and ``returns`` in ``rollout_data``.
   * - ``before_train``
     - Once at the start of each call, with the samples of the call: before the first optimizer step of the call,
       not before each step.
     - ``before_train(actor, rollout_data)`` adds to ``rollout_data`` what the loss reads.
   * - ``at_worker_start``
     - Once when the worker starts.
     - ``at_worker_start(actor)``

Only the workers import the worker module. The training service reads its source and checks that each named
function exists, and that the class names the functions it needs: ``loss`` for ``loss_type = "custom_loss"``,
``token_loss`` for ``uses_pg_loss_primitive``, and the attributes of ``required_worker_functions``.

So a misspelt reference fails when Reef starts, with an error that names the class, the attribute and the reference.

SDFT's loss function (`recipes/sdft/slime/worker.py <../../recipes/sdft/slime/worker.py>`__):

.. code:: python

   def sdft_loss(
       args: Namespace,
       batch: dict[str, Any],
       logits: torch.Tensor,
       sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
   ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

`Evolve a model <../user-guide/evolve-your-model.rst>`__ goes through both files.

An algorithm with a second model
--------------------------------

The GPUs and the engine of a second model are settings of the deployment. The algorithm checks that the deployment
gives what it needs.

- **A critic.** SAO trains a value model beside the policy. ``SaoAlgorithm`` refuses a deployment without
  ``training.options.use-critic``. Its ``train`` runs the critic's updates, then the policy's
  (`recipes/sao/slime/algorithm.py <../../recipes/sao/slime/algorithm.py>`__).
- **A teacher.** A distillation algorithm reads a teacher's distribution: the model itself (SDFT), a checkpoint
  that the workers load, or the deployment's ``teacher`` engine
  (`recipes/opd/slime/algorithm.py <../../recipes/opd/slime/algorithm.py>`__).

Rules
-----

- The module of the class imports no torch, Ray, Slime or Tinker at module scope. A process without the GPU stack
  imports it to read the algorithm's name and to check a job.
- The class has a constructor without arguments: each process that needs it builds it from its reference.
- Install the class's package, or put it on ``PYTHONPATH``, for the training service and, on Slime, the GPU
  workers.
- On Slime, name the algorithm's own flags ``--<name>-<option>``. Set each flag in one file only: the recipe file
  (``recipe.algorithm``) or the deployment file (``training.options``). The training service refuses a job whose
  ``algorithm_options`` set a flag that ``training.options`` also sets.
- A ``loss-type`` in ``training.options`` must agree with the algorithm's ``loss_type``, or the training service
  refuses the algorithm's jobs.
- The jobs of one deployment can name different algorithms, one for each scenario's recipe. On Slime, each job's
  driver starts the workers with the job's algorithm and ``algorithm_options``. The training service refuses a job
  whose algorithm cannot run with the deployment's options, such as a critic when the deployment starts none.
- An algorithm supports `score centering <../../reef/train/slime_backend/objectives/score_centering/__init__.py>`__ only
  when it declares ``policy_gradient_weight``.

Test it
-------

- ``prepare_job``: ``OfflinePipeline(recipe, backend="slime").prepare(job)``, as above.
- The loss on small CPU tensors, as `test_sdft_worker.py <../../tests/recipes/sdft/test_sdft_worker.py>`__ does.
- A Slime algorithm's conventions: add its name to
  `test_slime_algorithm_contract.py <../../tests/slime_backend/test_slime_algorithm_contract.py>`__.
- One job on the GPU stack.
