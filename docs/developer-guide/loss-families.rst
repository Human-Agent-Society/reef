Write a loss family
===================

A loss family computes the loss of each optimizer step on one training backend.
A `training objective <write-a-recipe.rst#training-the-objective>`__ prepares the job's data and names the family in ``loss_family``.

What you implement
------------------

Slime family
~~~~~~~~~~~~

- **Hook:** a ``SlimeAlgorithm`` subclass, and its worker hooks, registered with ``@worker_hook(channel)`` in
  ``objective.py``, or in the module that the class names in ``worker_module``.
- **Called by:** the `training service <../reference/services.rst#training>`__: the training component runs the
  checks and the batch build, and the Megatron workers run the worker hooks.
- **Selected by:** the objective's ``loss_family``: a name in the recipe's ``objectives``
  (`Training objective <write-a-recipe.rst#training-the-objective>`__), a built-in name
  (``sft``, ``importance_sampling``, ``slime``), or a ``package.module:ClassName`` reference.
- **Contract:** `algorithm.py <../../reef/train/slime_backend/algorithm.py>`__.
  A distillation family, such as SDFT, SDPO or OPD, subclasses ``DistillAlgorithm`` in
  `distill/algorithm.py <../../reef/train/slime_backend/distill/algorithm.py>`__.

Tinker family
~~~~~~~~~~~~~

- **Hook:** a ``TinkerLoss`` subclass with ``loss_fn`` and ``inputs``.
- **Called by:** the training service, for each optimizer step of a Tinker job.
- **Selected by:** the objective's ``loss_family``, as on Slime. The built-in names are ``importance_sampling`` and ``sft``.
- **Contract:** `losses.py <../../reef/train/tinker_backend/losses.py>`__.

A minimal example
-----------------

``recipes/<name>/slime/__init__.py``:

.. code:: python

   from reef.train.slime_backend.algorithm import SlimeAlgorithm


   class MyAlgorithm(SlimeAlgorithm):
       loss_family = "my"
       loss_type = "custom_loss"
       advantages = "required"
       required_objective_hooks = ("custom_loss_function_path",)

       def validate_specific_args(self, args, source):
           if args.kl_coef <= 0:
               raise RuntimeError(f"{source} requires --kl-coef > 0")

``recipes/<name>/slime/objective.py``:

.. code:: python

   from reef.train.slime_backend.algorithm import worker_hook


   @worker_hook("custom_loss_function_path")
   def my_loss(args, batch, logits, sum_of_sample_mean): ...

Rules
-----

- Keep ``slime/__init__.py`` free of torch imports; put torch code in ``objective.py``. Import public backend modules, not ``reef_adapters``.
- A family whose class is not in ``slime/__init__.py`` names the module of its worker hooks in ``worker_module``,
  as `SDFT <../../recipes/sdft/slime/algorithm.py>`__ does. The module of the class stays free of torch imports.
- Declare the class by its reference, and give it a constructor without arguments: a worker imports it.
- Reef sets ``training.options.loss-type`` to the family's ``loss_type``:
  ``sft_loss`` for ``sft``; ``policy_loss`` for ``slime`` and ``sao``; ``custom_loss`` for ``importance_sampling``,
  ``tttd``, ``openclawrl``, ``sdft``, ``sdpo`` and ``opd``. A ``loss-type`` that a deployment sets must agree,
  or the training service does not start.
- Name the family's own flags ``--<loss_family>-<name>``, and parse them in ``parse_specific_options``.
  A deployment sets them as ``recipe.objective.<name>``
  (`Recipe configuration <../reference/configuration-recipe.rst>`__).
- Only ``slime`` accepts ``--use-rollout-logprobs``.
- Jobs can switch families. Reef refuses a second distillation family in one run,
  and a family that gives a data column of another family another dtype.
- A family supports `score centering <../../reef/train/slime_backend/score_centering/__init__.py>`__
  only when it declares ``policy_gradient_weight``.

Test it
-------

`test_slime_algorithm_contract.py <../../tests/slime_backend/test_slime_algorithm_contract.py>`__ checks the naming rules of
every family. Test the loss on small tensors, then run one job on the GPU stack.
