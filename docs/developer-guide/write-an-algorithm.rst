Write an algorithm
==================

A recipe chooses which runs to train on. A weight algorithm decides how those runs affect the model.
Here you will use the score of each run as its advantage in Tinker's importance-sampling loss.

- **You will have:** an algorithm class, a recipe class that names it, and a test that runs both.
- **You need:** a `development checkout <../contributing/development.rst#setup>`__, and the idea of `recipe classes
  <write-a-recipe.rst#recipe-classes>`__. The test needs no GPU and no Tinker account.
- **To train a model with it,** you also need a deployment with the matching `training backend
  <../reference/configuration-training.rst>`__.

A recipe directory trains only the built-in algorithms. So name your own algorithm in a recipe class, or add it to
Reef as a built-in (`Add a built-in algorithm`_).

Your algorithm reads `JobData <../reference/python-protocols.rst#training>`__ from ``reef.protocol.training``.
It returns a ``TrainingSignal`` from ``reef.train.objectives``. Each advantage must correspond to the
trajectory at the same position in the job. The backend runs the loss at each optimizer step.

To edit prompts, skills or tools, use a `harness algorithm <../user-guide/recipes/recipe-classes.rst#harness-algorithm>`__.

The smallest algorithm
----------------------

Write the class, name it in a recipe class, and test both. Keep the three Python blocks in one module, such as
``tests/recipes/<name>/test_algorithm.py``. The finished module is `test_algorithm.py
<../../tests/recipes/minimal/test_algorithm.py>`__.

**1. Write the algorithm.** Start with ``ImportanceSamplingLoss``: reuse its loss, and override only
``prepare_job``.

.. code:: python

   from collections.abc import Mapping
   from dataclasses import dataclass
   from pathlib import Path
   from typing import Any

   import pytest

   from reef.control.recipe.base import WeightTrainingRecipe
   from reef.core.trajectory.atif import trajectory_reward
   from reef.protocol.training import JobData, trajectories
   from reef.samples.reports import ReportSamples
   from reef.testing import OfflinePipeline
   from reef.train.objectives import TrainingSignal
   from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss


   class ScoredRuns(ImportanceSamplingLoss):
       """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

       name = "scored"

       def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
           # The state is what the job before returned: here the count of the jobs.
           jobs = int(state.get("jobs", 0)) + 1
           # One advantage for each trajectory of the job, in the order of the job's data.
           advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
           return TrainingSignal(
               action="train", next_algorithm_state={"jobs": jobs}, metrics={"jobs": jobs}, advantages=advantages
           )

**2. Name it in a recipe class.** The recipe names the class in its attribute ``algorithm``. Each job of the recipe then names the class in its
``objective`` parameter, as ``package.module:ScoredRuns``:

.. code:: python

   @dataclass(frozen=True, kw_only=True)
   class ScoredRecipe(WeightTrainingRecipe):
       """Train each reported run with ScoredRuns."""

       name: str = "scored"
       samples = ReportSamples
       algorithm = ScoredRuns

**3. Test it.** ``OfflinePipeline.from_deployment`` loads the recipe with the settings that it has when a scenario
mounts it. Match the deployment to the base class. This example uses the Tinker deployment from ``minimal``.
For a ``SlimeAlgorithm``, use a Slime deployment. The test reports two runs with scores 0.5 and 1.0. The algorithm must
return the advantages ``(0.5, 1.0)`` in that order and record one completed preparation in its state.

.. code:: python

   EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples" / "tinker"


   @pytest.mark.unit
   def test_each_run_trains_with_its_score_as_the_advantage(monkeypatch, tmp_path):
       # The variables that serve.yaml reads. Nothing starts, so the values are placeholders.
       monkeypatch.setenv("REEF_TOKEN", "test-token")
       monkeypatch.setenv("TINKER_API_KEY", "test-key")
       monkeypatch.setenv("REEF_MINIMAL_STATE_DIR", str(tmp_path))
       # A recipe file that names the recipe of this module, with two samples in each job.
       recipe_file = tmp_path / "recipe.yaml"
       recipe_file.write_text(f"recipe:\n  implementation: {__name__}:ScoredRecipe\n  jobs:\n    job-samples: 2\n")
       # The deployment trains on Tinker, so the jobs are for the tinker backend, as ScoredRuns is.
       pipeline = OfflinePipeline.from_deployment(EXAMPLE / "serve.yaml", recipe_file)
       for question, score in (("a", 0.5), ("b", 1.0)):
           receipt = pipeline.call([{"role": "user", "content": question}], f"answer to {question}")
           pipeline.report([receipt], score=score)

       job = pipeline.next_job()
       assert job is not None and job.parameters == {"objective": f"{__name__}:ScoredRuns"}
       signal = pipeline.prepare(job)
       assert signal.advantages == (0.5, 1.0)
       assert signal.next_algorithm_state == {"jobs": 1}

Run your module from the repository root, with the name of your recipe in place of ``<name>``:

.. code:: bash

   python -m pytest tests/recipes/<name>/test_algorithm.py -q

Expect ``1 passed``. To run the finished module, give ``tests/recipes/minimal/test_algorithm.py``.

**4. Train with it.** Put the two classes in a package that control and the training service can import (`Rules`_). `Mount
<write-a-recipe.rst#mount-a-recipe-class>`__ a recipe file that names the recipe class
(`its keys <../user-guide/recipes/recipe-file.rst#the-recipe-section>`__).

Compute a group statistic, such as an advantage relative to the group's mean, in ``prepare_job``. It gets the
whole job, so the result does not depend on how the backend cuts the job into steps.

When a step fails
-----------------

.. list-table::
   :header-rows: 1

   * - What you see
     - Cause
     - What to do
   * - ``the recipe's algorithm has a class for tinker (...), and none for slime``
     - The deployment trains on a backend for which the recipe names no class
     - Use a deployment of the other backend, or write a class for this one too
   * - The first job fails, and its error names your class, an attribute and a reference
     - A worker function of a Slime algorithm does not exist
     - Correct the reference ``package.module:function``
   * - The first job fails with an import error
     - The training service, or a GPU worker, cannot import the package of the class
     - Install the package there, or put it on ``PYTHONPATH``
   * - Reef refuses a job with ``epochs`` above 1
     - ``supports_multiple_epochs`` is ``False``
     - Set it to ``True`` only when the loss stays right for data that already trained

Add a built-in algorithm
------------------------

An algorithm that Reef ships goes in its backend, and its name goes in the
backend's table of built-ins:

- Slime: ``reef/train/slime_backend/objectives/<name>/``, in ``BUILTIN_LOSS_FAMILIES`` of
  `loss_families.py <../../reef/train/slime_backend/objectives/loss_families.py>`__ and in ``BUILTIN_ALGORITHMS`` of
  `objectives/__init__.py <../../reef/train/slime_backend/objectives/__init__.py>`__.
- Tinker: ``reef/train/tinker_backend/objectives/``, in ``BUILTIN_ALGORITHMS`` of
  `objectives/__init__.py <../../reef/train/tinker_backend/objectives/__init__.py>`__.

A recipe directory then names it in ``permissions.objectives`` and in ``reef.train(objective=...)``. A recipe class
names it in ``algorithm``, such as ``algorithm = "sft"``. A recipe file names it in
``recipe.config.job-parameters.objective``, with ``reef.plugins.samples:WeightTrainingRecipe``. The algorithm's
examples go in ``recipes/<name>/examples/``, beside a README (`recipes/AGENTS.md <../../recipes/AGENTS.md>`__). Do not
put the class in ``recipes/``: the Reef wheel does not hold that directory, so a deployment that installs the wheel
could not train the algorithm. A class in a package of your own is named by its reference ``package.module:Class``
(`Rules`_).

What the training service calls
-------------------------------

The base class is ``WeightAlgorithm`` (`objectives.py <../../reef/train/objectives.py>`__). The loss runs in the
training backend, so an algorithm subclasses the class of its backend: ``TinkerAlgorithm`` (Tinker and Spindle) or
``SlimeAlgorithm``. For both backends, write one class for each, and name them together:
``algorithm = (MySlimeAlgorithm, MyTinkerAlgorithm)``. A built-in algorithm that both backends hold, such as
TTT-Discover's ``tttd``, is named by its name: ``algorithm = "tttd"``.
Reef refuses to mount a recipe that has no class for the backend of the deployment.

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
     - The algorithm's name. On Slime it is also the prefix of the algorithm's flags, unless the class inherits
       another ``loss_family``. A job's ``objective`` selects a built-in algorithm by this name, and your class by
       its reference ``package.module:Class``.
   * - ``prepare_job(data, state)``
     - No
     - Called once for each job, with all the samples of the job and the state that the job before returned.
       Returns a ``TrainingSignal``: ``train`` or ``skip``, the next state, metrics, and optionally one advantage
       for each trajectory. It changes neither argument, and it runs without a GPU. The default trains every job
       without advantages.
   * - ``supports_multiple_epochs``
     - No
     - Whether a job may train its data more than once. The default is ``False``: Reef refuses a job with
       ``epochs`` above 1. A job's ``epochs`` is in its ``scheduling`` parameter, which the recipe file sets in
       ``recipe.config.job-parameters`` (``scheduling: {epochs: 2}``) and a training request in its parameters.
   * - ``rollout_unit``
     - No
     - The rows that one optimizer step keeps together: ``"sample"``, the default, or ``"comparison_set"``.
   * - ``max_artifact_lag``
     - No
     - How many versions the data of a job may lag behind the served one: an integer of at least 0, or ``None``
       for data of any age. The default, 0, trains only the data of the served version. The recipe file sets
       another bound as ``recipe.algorithm.max-artifact-lag``.

Train on Tinker or Spindle: ``TinkerAlgorithm``
-----------------------------------------------

Tinker computes the loss on its side. `Spindle <../user-guide/production.rst#train-all-parameters-on-spindle>`__,
a full-parameter engine that you deploy on Modal, takes the same classes. The class names a loss of Tinker and shapes the values that the loss reads
(`base.py <../../reef/train/tinker_backend/objectives/base.py>`__).

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - What it is
   * - ``loss_fn``
     - Yes
     - The name of a built-in loss of Tinker, such as ``cross_entropy`` or ``importance_sampling``. A class can inherit
       it from another algorithm. Reef refuses a named class without it when Python defines the class.
   * - ``inputs(rows, base_logprobs, *, kl_coef)``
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

The built-in ``tttd`` algorithm
(`tinker_backend/objectives/tttd.py <../../reef/train/tinker_backend/objectives/tttd.py>`__) is an algorithm with its
own ``prepare_job`` and ``inputs``.

Train on Slime: ``SlimeAlgorithm``
----------------------------------

On Slime the loss runs in Megatron's GPU workers, outside the training service. So a Slime algorithm has two
files, and the class names each function of the second one:

.. code:: text

   reef/train/slime_backend/objectives/<name>/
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
       as ``reef.train.slime_backend.objectives.sdft.worker:sdft_loss``. ``loss`` is required for ``custom_loss``.
   * - The contract
     - ``settings_type``
     - The algorithm's options: a frozen dataclass. Each field ``name`` is the flag ``--<algorithm>-<name>``,
       where ``<algorithm>`` is the ``loss_family``.
       The recipe file sets the options under ``recipe.algorithm``, or, for a built-in algorithm that it names by
       ``objective``, under ``recipe.config.job-parameters.algorithm_options``. Each job of the algorithm carries
       them in its ``algorithm_options`` parameter. A ``bool`` field is a switch, another field takes one value of its type.
       The job's driver, the process that runs one job on the GPU workers, gives the job's options to the workers
       as these flags. The base class parses the flags,
       checks the type of ``bind``'s config, and writes each value on Slime's arguments as ``<algorithm>_<name>``,
       where the worker functions read it. ``settings_attribute_prefix`` replaces ``<algorithm>`` there: the
       distillation base writes ``distill_<name>``.
   * - The contract
     - ``validate_specific_args(args, source)``
     - Checks the backend's arguments for this algorithm, and raises for a deployment that the loss cannot train.
       Required.
   * - The contract
     - ``required_worker_functions``
     - For a base class, such as ``DistillAlgorithm``: the worker-function attributes that each subclass must set.
       The training service refuses a subclass that leaves one unset.
   * - The contract
     - ``uses_pg_loss_primitive``
     - Set by the base class, not by you: ``True`` for a class that names ``token_loss``. Reef then keeps Slime's
       ``policy_loss`` and puts the ``token_loss`` function in place of its per-token term.
   * - Data shaping
     - ``allows_slime_advantage_computation``
     - Whether the job keeps Slime's own advantage pass. The default is ``False``: Reef gives the advantages, and
       refuses a job without ``disable-compute-advantages-and-returns`` in its ``options``. Set it to ``True``
       for an algorithm with ``token_advantages``.
   * - Data shaping
     - ``advantages``, ``shape_sample_row``, ``build_rollout_data``, ``rollout_data_keys``,
       ``rollout_tensor_dtypes``, ``external_batch_keys``
     - Whether ``prepare_job`` gives advantages (``"required"``, ``"forbidden"`` or ``"optional"``); the row of one
       sample and the batch of one step, for an algorithm whose loss reads more than the tokens, the loss mask,
       the rollout log-probabilities and the reward.
   * - Backend plumbing
     - ``policy_gradient_weight(args)``
     - For a policy-gradient loss of the form ``-A * f(p / q) * log p``, where ``q`` is the rollout engine's
       probability: the weight ``f``. Score centering reads it to correct the loss. The default, ``None``, refuses
       score centering.
   * - Backend plumbing
     - ``train``, ``bind``, ``prepare_rollout``, ``configure_backend_args``, ``configure_critic_args``,
       ``rollout_metrics`` and the ``critic_*`` attributes
     - For an algorithm with a second model, such as a critic (SAO), or a teacher engine (the distillation
       base): how one job runs on the worker groups.

The class of the built-in ``sdft`` algorithm sets only names: its base class ``DistillAlgorithm`` holds the rest
(`sdft/algorithm.py <../../reef/train/slime_backend/objectives/sdft/algorithm.py>`__):

.. code:: python

   name = "sdft"
   settings_type = SdftSettings
   # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
   before_train = "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train"
   # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
   loss = "reef.train.slime_backend.objectives.sdft.worker:sdft_loss"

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

So a misspelt reference fails when the training service resolves the algorithm, before any GPU worker starts: at
the first job of the algorithm. The error names the class, the attribute and the reference. Mounting the recipe
checks only that the recipe has a class for the deployment's backend, and that each ``objective`` that is a name is
a built-in algorithm of that backend.

SDFT's loss function (`sdft/worker.py <../../reef/train/slime_backend/objectives/sdft/worker.py>`__):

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
  (`reef/train/slime_backend/objectives/sao/algorithm.py
  <../../reef/train/slime_backend/objectives/sao/algorithm.py>`__).
- **A teacher.** A distillation algorithm reads a teacher's distribution: the model itself (SDFT), a checkpoint
  that the workers load, or the deployment's ``teacher`` engine
  (`opd/algorithm.py <../../reef/train/slime_backend/objectives/opd/algorithm.py>`__).

Rules
-----

- The module of the class imports no torch, Ray, Slime or Tinker at module scope. A process without the GPU stack
  imports it to read the algorithm's name and to check a job.
- The class has a constructor without arguments: each process that needs it builds it from its reference.
- Install the class's package, or put it on ``PYTHONPATH``, for the training service and, on Slime, the GPU
  workers.
- On Slime, name the algorithm's own flags ``--<name>-<option>``. Set each flag in one file only: the recipe file
  (``recipe.algorithm`` or ``algorithm_options`` in ``recipe.config.job-parameters``) or the deployment file
  (``training.options``). The training service refuses a job whose
  ``algorithm_options`` set a flag that ``training.options`` also sets.
- A ``loss-type`` in the job's ``options`` must agree with the algorithm's ``loss_type``, or the training service
  refuses the algorithm's jobs.
- The jobs of one deployment can name different algorithms, one for each scenario's recipe. On Slime, each job's
  driver starts the workers with the job's algorithm and ``algorithm_options``. The training service refuses a job
  whose algorithm cannot run with the deployment's options, such as a critic when the deployment starts none.
- An algorithm supports `score centering <../../reef/train/slime_backend/objectives/score_centering/__init__.py>`__ only
  when its ``policy_gradient_weight`` returns a weight.

Test it
-------

- ``prepare_job``: ``OfflinePipeline.from_deployment(serve, recipe).prepare(job)``, with a deployment file of the
  backend that your class subclasses, as in `The smallest algorithm`_. ``OfflinePipeline(recipe, backend=...)``
  takes a recipe object and the key of the backend's algorithm classes instead: ``slime``, or ``tinker`` for
  Tinker and Spindle.
- The loss on small CPU tensors, as `test_sdft_worker.py <../../tests/slime_backend/test_sdft_worker.py>`__ does.
- A Slime algorithm's conventions: add its name to
  `test_slime_algorithm_contract.py <../../tests/slime_backend/test_slime_algorithm_contract.py>`__.
- One job on the GPU stack.

Next steps
----------

- `Algorithms <../user-guide/recipes.rst#algorithms>`__: the built-in algorithms, which you may be able to use as they
  are.
- `Python protocols <../reference/python-protocols.rst>`__: the values that ``prepare_job`` reads.
- `Training backend <production-interfaces.rst#training-backend>`__: to train on another engine.
