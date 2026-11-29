SDPO: self-distillation policy optimization
===========================================

`SDPO <https://arxiv.org/abs/2601.20802>`__ samples each question several times and makes the correct attempts teachers for the others.

What it trains
--------------

The weights, on the student's own tokens. Each report gives an attempt's receipt, score and grid position:

.. code:: json

   {"references": ["<inference receipt>"], "score": 1.0, "metadata": {"step": 3, "group": 12, "rollout": 5}}

The teacher reads the question with a correct sibling. The ``sdpo`` loss is the Jensen-Shannon divergence over the student's top 100 tokens
plus a bucket for the rest. An attempt without a correct sibling has weight 0 but stays in the step's mean.

When to use it
--------------

When each question gets several scored attempts. For one attempt per prompt, use `SAO <sao.rst>`__.

Requirements
------------

Slime (`Train model weights <../evolve-your-model.rst>`__) with eight GPUs, four to train and four to serve.

Run the example
---------------

.. code:: bash

   cd recipes/sdpo/examples/sciknoweval
   hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
   ./run.sh

The `SciKnowEval example <../../../recipes/sdpo/examples/sciknoweval/README.md>`__ samples 32 Chemistry questions eight times per step
and scores the test split every five steps.

Configuration
-------------

- ``pipeline.record2sample.config.groups_per_step`` and ``rollouts_per_group``: the grid, 32 by 8 by default.
- ``pipeline.sample2job.config.job_samples`` and ``global-batch-size``: groups times rollouts. A job is one grid; sample the next after the new artifact serves.
- ``pipeline.sample2job.config.success_reward_threshold``: the score of a correct attempt, 0.5 by default.
- ``pipeline.record2sample.config.max_teacher_tokens``: fit it to the trainer's context. ``training.options``: the ``sdpo-*`` flags, dropout 0.

Results
-------

One 100-step run: test avg@8, the mean accuracy, goes from 41.2% to 74.4% at step 75 and ends at 71.7%
(`results <../../../recipes/sdpo/examples/sciknoweval/README.md#results>`__).

Code
----

`recipes/sdpo/ <../../../recipes/sdpo/README.md>`__ and `tests/recipes/sdpo/ <../../../tests/recipes/sdpo>`__.
