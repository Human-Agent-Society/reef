Write an algorithm
==================

A recipe chooses which runs to train on. A weight algorithm decides how those runs affect the model.
Here you will use the score of each run as its advantage in Tinker's importance-sampling loss.

- **You will have:** an algorithm class, a test of it, and a recipe directory that trains with it.
- **You need:** a `development checkout <../contributing/development.rst#setup>`__. The test needs no GPU and no
  Tinker account.
- **To train a model with it,** you also need a deployment with the matching `training backend
  <../user-guide/production.rst#train>`__, which runs Reef from your checkout.

A recipe directory trains only the algorithms that are built into the deployment's training backend. So you add your
algorithm to the backend in your checkout of Reef, under a name of its own. A recipe then trains it by that name.

Your algorithm reads `JobData <../reference/python-protocols.rst#training>`__ from ``reef.protocol.training``.
It returns a ``TrainingSignal`` from ``reef.train.objectives``. Each advantage must correspond to the
trajectory at the same position in the job. The backend runs the loss at each optimizer step.

To edit prompts, skills or tools instead of weights, `evolve a harness <../user-guide/evolve-your-harness.rst>`__.

The smallest algorithm
----------------------

Write the class and its test in one module first. The finished module is `test_algorithm.py
<../../tests/recipes/minimal/test_algorithm.py>`__.

**1. Write the algorithm.** Start with ``ImportanceSamplingLoss``: reuse its loss, and override only
``prepare_job``.

.. code:: python

   from collections.abc import Mapping
   from typing import Any

   import pytest
   from hypothesis import example, given, settings
   from hypothesis import strategies as st

   from reef.core.trajectory.atif import make_trajectory, trajectory_reward
   from reef.protocol.records import AgentRecord, RequestType
   from reef.protocol.samples import TrajectorySample
   from reef.protocol.training import JobData, trajectories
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

``register_set`` of a recipe's script gives each run the score of its report as the reward, which
``trajectory_reward`` reads.

**2. Test it.** Generate batches of scores, reverse each batch and restore its original order.
The advantages must follow the scores, while the job count advances on every call.
The explicit example checks the pair 0.5 and 1.0 on every run.

.. code:: python

   def scored_run(question: str, answer: str, score: float) -> TrajectorySample:
       """The trajectory of a run with one model call, whose report gave ``score``."""
       messages = [{"role": "user", "content": question}]
       response = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
       payload = {"messages": messages, "response": response}
       call = AgentRecord.create(scenario="demo", request_type=RequestType.INFERENCE, payload=payload)
       return make_trajectory([call], score)


   @pytest.mark.property
   @settings(deadline=None)
   @given(st.lists(st.integers(-100, 100), min_size=1, max_size=15))
   @example([50, 100])
   def test_job_advantages_follow_score_order_while_only_the_job_index_advances(points):
       scores = tuple(value / 100 for value in points)
       state = {}
       for index, order in enumerate((scores, scores[::-1], scores), 1):
           data = JobData(
               f"demo:request:{index}",
               tuple(scored_run(f"question {i}", "answer", score) for i, score in enumerate(order)),
           )
           prepared = ScoredRuns().prepare_job(data, state)
           assert prepared.action == "train"
           assert prepared.advantages == order
           assert prepared.next_algorithm_state == {"jobs": index}
           state = prepared.next_algorithm_state

Run it from the root of the checkout:

.. code:: bash

   python -m pytest tests/recipes/minimal/test_algorithm.py -q

Expect ``1 passed``. For a module of your own, give its path.

**3. Add it to the backend.** Move the class to a module of its own in the Tinker backend, such as
``reef/train/tinker_backend/objectives/scored_runs.py``. Then import it in `objectives/__init__.py
<../../reef/train/tinker_backend/objectives/__init__.py>`__, and add its name to ``BUILTIN_ALGORITHMS`` there:

.. code:: text

   "scored": class_reference(ScoredRuns),

The key must equal ``name`` of the class. `Add a built-in algorithm`_ has the places for Slime and the tests to
update.

**4. Train with it.** `Copy the minimal recipe <write-a-recipe.rst#start-your-own-recipe>`__, and change three places
of the copy:

- ``permissions.objectives`` in ``recipe.yml``: ``[scored]``. Reef refuses each objective that this list leaves out.
- ``config.min_score`` in ``recipe.yml``: ``0.0``, so that runs with a low score train too.
- The call of ``reef.train`` in ``src/run.py``: ``objective="scored"``.

Restart ``reef serve`` from your checkout with a Tinker deployment, and `run the recipe
<write-a-recipe.rst#run-the-recipe>`__.

Compute a group statistic, such as an advantage relative to the group's mean, in ``prepare_job``. It gets the
whole job, so the result does not depend on how the backend cuts the job into steps. The built-in
``group_mean_baseline`` does this (`group_mean_baseline.py
<../../reef/train/tinker_backend/objectives/group_mean_baseline.py>`__).

When a step fails
-----------------

.. list-table::
   :header-rows: 1

   * - What you see
     - Cause
     - What to do
   * - ``reef recipe run`` answers 400: ``permissions.objectives`` names an objective that the weights backend does
       not have
     - The deployment runs a Reef without your algorithm, or trains on another backend. A class reference
       ``package.module:Class`` gets the same answer.
     - Add the algorithm to the table of the deployment's backend, name it as the table does, and restart Reef from
       your checkout
   * - ``reef.train`` answers 403
     - ``permissions.objectives`` does not list the objective
     - Add it to ``recipe.yml``, and start a new run
   * - The training fails: ``unknown Tinker objective 'scored'``
     - The training service runs a Reef without your algorithm
     - Install the same Reef for every service
   * - The training fails, and its error names your class, an attribute and a reference
     - A worker function of a Slime algorithm does not exist
     - Correct the reference ``package.module:function``
   * - The training fails: ``objective 'scored' does not support 2 epochs per job``
     - ``supports_multiple_epochs`` is ``False``
     - Set it to ``True`` only when the loss stays right for data that already trained

A script reads the error of a failed training from ``reef.training(key).error`` (`training
<../reference/recipe-script-api.rst#training>`__).

Add a built-in algorithm
------------------------

An algorithm goes in its backend, and its name goes in the backend's table of built-ins:

- Slime: ``reef/train/slime_backend/objectives/<name>/``, in ``BUILTIN_LOSS_FAMILIES`` of
  `loss_families.py <../../reef/train/slime_backend/objectives/loss_families.py>`__ and in ``BUILTIN_ALGORITHMS`` of
  `objectives/__init__.py <../../reef/train/slime_backend/objectives/__init__.py>`__.
- Tinker and Spindle: ``reef/train/tinker_backend/objectives/``, in ``BUILTIN_ALGORITHMS`` of
  `objectives/__init__.py <../../reef/train/tinker_backend/objectives/__init__.py>`__.

The backend's tests list the built-in names. Add yours to them: `test_slime_objectives.py
<../../tests/slime_backend/test_slime_objectives.py>`__ and `test_slime_algorithm_contract.py
<../../tests/slime_backend/test_slime_algorithm_contract.py>`__ for Slime, and `test_tinker_objectives.py
<../../tests/tinker_backend/test_tinker_objectives.py>`__ for Tinker.

A recipe directory names the algorithm in ``permissions.objectives`` and in ``reef.train(objective=...)``. Reef checks
the name twice: at the start of a run against the backend's table, and at each ``reef.train`` against the manifest.

The recipe and the examples of the algorithm go in ``recipes/<name>/``, beside a README such as `SDPO's
<../../recipes/sdpo/README.md>`__. Do not put the class in ``recipes/``: the Reef wheel does not hold that directory.

What the training service calls
-------------------------------

The base class is ``WeightAlgorithm`` (`objectives.py <../../reef/train/objectives.py>`__). The loss runs in the
training backend, so an algorithm subclasses the class of its backend: ``TinkerAlgorithm`` (Tinker and Spindle) or
``SlimeAlgorithm``. For both backends, write one class for each, and give both the same name, as TTT-Discover's
``tttd`` does. A recipe that names it then trains on either backend.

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
       another ``loss_family``. A recipe selects the algorithm by this name, the ``objective`` of ``reef.train``.
   * - ``prepare_job(data, state)``
     - No
     - Called once for each job, with all the samples of the job and a state. The state is what the job that made
       the start checkpoint returned, and is empty when that job trained another objective. Returns a
       ``TrainingSignal``: ``train`` or ``skip``, the next state, metrics, and optionally one advantage for each
       trajectory. It changes neither argument, and it runs without a GPU. The default trains every job
       without advantages.
   * - ``supports_multiple_epochs``
     - No
     - Whether a job may train its data more than once. The default is ``False``: Reef refuses a job with
       ``epochs`` above 1. The script sets it in the job parameter ``scheduling``:
       ``reef.train(parameters={"scheduling": {"epochs": 2}}, ...)``.
   * - ``rollout_unit``
     - No
     - The rows that one optimizer step keeps together: ``"sample"``, the default, ``"attempt"`` or
       ``"comparison_set"``. An attempt is one trajectory or task rollout, which trains as several rows when its
       prompts stop extending each other.

The members do not say how old the runs of a job may be: the recipe's script does. Reef refuses a class that declares
``max_artifact_lag``. ``reef.train`` trains every
trajectory of its sets, whichever version made it. For a loss that needs data of the serving version, leave older runs
out of ``register_set``, as the script of `TTT-Discover <../../recipes/tttd/recipe/src/run.py>`__ does with its config
key ``max_artifact_lag``.

Train on Tinker or Spindle: ``TinkerAlgorithm``
-----------------------------------------------

Tinker computes the loss on its side. `Spindle <../user-guide/production.rst#train-all-parameters-on-spindle>`__,
a full-parameter engine that you deploy on Modal, takes the same classes. The class names a loss of Tinker and shapes
the values that the loss reads (`base.py <../../reef/train/tinker_backend/objectives/base.py>`__).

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
       The script gives the options, by field name, in the job parameter ``algorithm_options`` of ``reef.train``.
       A ``bool`` field is a switch, another field takes one value of its type.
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

Slime's shared ``rollout_log_probs`` column is present only when every row has recorded values.
For mixed batches, distillation algorithms carry ``distill_sampler_present`` for each row and
``distill_sampler_log_probs`` for each response token. Missing rows use zero padding so that
context slices stay aligned. Only the row flag selects the recorded values. A recorded row
requires one finite value per response token. Score centering with importance sampling still
requires a complete shared column. Upgrade the driver and workers together. Neither the submitted
rows nor the checkpoints need migration.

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
the first job of the algorithm. The error names the class, the attribute and the reference. The start of a recipe run
checks only that the name is in the backend's table.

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
- The class has a constructor without arguments: each process that needs it builds it.
- Control, the training service and, on Slime, the GPU workers run the same Reef, with your algorithm in it.
- The settings have two places. The script sets the parameters of a job with ``reef.train(parameters=...)``. The
  recipes of the cookbook read them from ``job_parameters`` of their config, so that ``reef recipe run --config`` can
  change them. The deployment file sets the backend itself, such as its GPUs, under ``training.options``.
- On Slime, the training hyperparameters are in the job parameter ``options``, and the algorithm's own options in
  ``algorithm_options`` (`the job parameters <../reference/configuration-training.rst#the-job-parameters>`__). The
  training service refuses a job whose ``algorithm_options`` set a flag that ``training.options`` also sets.
- On Tinker and Spindle, a job takes no ``algorithm_options``. Its parameters include ``batch_size``,
  ``learning_rate`` and ``kl_coef``. ``training.options`` holds their defaults.
- A ``loss-type`` in the job's ``options`` must agree with the algorithm's ``loss_type``, or the training service
  refuses the algorithm's jobs.
- The jobs of one deployment can name different algorithms, also the jobs of one recipe. On Slime, each job's
  driver starts the workers with the job's algorithm and ``algorithm_options``. The training service refuses a job
  whose algorithm cannot run with the deployment's options, such as a critic when the deployment starts none.
- An algorithm supports `score centering <../../reef/train/slime_backend/objectives/score_centering/__init__.py>`__ only
  when its ``policy_gradient_weight`` returns a weight.

Test it
-------

- ``prepare_job``: make a ``JobData`` and call the method, as in `The smallest algorithm`_. It needs no GPU, on either
  backend.
- ``inputs`` of a Tinker algorithm: give it ``TokenRow`` values, and compare the dictionaries that it returns.
- The loss on small CPU tensors, as `test_sdft_worker.py <../../tests/slime_backend/test_sdft_worker.py>`__ does.
- The conventions of a Slime algorithm: add its name to
  `test_slime_algorithm_contract.py <../../tests/slime_backend/test_slime_algorithm_contract.py>`__.
- One job on the real backend, with a recipe directory.

Next steps
----------

- `Write a recipe <write-a-recipe.rst>`__: to choose the runs that your algorithm trains on.
- `Algorithms <../user-guide/recipes.rst#algorithms>`__: the built-in algorithms, which you may be able to use as they
  are.
- `Python protocols <../reference/python-protocols.rst>`__: the values that ``prepare_job`` reads.
- `Training backend <production-interfaces.rst#training-backend>`__: to train on another engine.
