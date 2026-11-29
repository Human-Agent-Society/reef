SAO: single-rollout asynchronous optimization
=============================================

`SAO <https://arxiv.org/abs/2607.07508>`__ trains on single scored rollouts; a rollout joins the next step without waiting for siblings.

What it trains
--------------

The weights. Each report gives one rollout's finite ``score``. The ``sao`` objective trains a critic beside the policy
and calibrates the policy gradient with the DIS ratio.

When to use it
--------------

When each prompt has one scored attempt. For groups of attempts, use `SDPO <sdpo.rst>`__.

Requirements
------------

Slime (`Train model weights <../evolve-your-model.rst>`__), Docker and two GPUs: the actor and critic share one, serving uses the other.

Run the example
---------------

.. code:: bash

   cd recipes/sao/examples/imo_answerbench
   uv pip install -e .
   hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
   ./run.sh

The `IMOAnswerBench example <../../../recipes/sao/examples/imo_answerbench/README.md>`__ runs three problems six times each.
With a batch of one, each rollout makes a job and a snapshot; the first ten steps train only the critic.
`CEO-Bench <../../../recipes/sao/examples/ceobench/README.md>`__ is a long-conversation example.

Configuration
-------------

- ``pipeline.sample2job.config.job_samples``: Slime's ``global-batch-size`` (the paper: 128).
- ``pipeline.record2sample.config.max_artifact_lag``: how many newer artifacts a rollout may lag and still train; 0 (default) trains only the served one.
- ``training.options``: ``use-critic``, ``eps-clip``, ``critic-lr``, the ``sao-*`` flags; see the example's ``serve.yaml``.

Results
-------

On Qwen3-30B-A3B-Thinking-2507, batches of 128 and no tools: 99 stable steps and 2 to 4 points on AIME and IMO-AnswerBench
(`results <../../../recipes/sao/examples/imo_answerbench/README.md#results>`__).

Code
----

`recipes/sao/ <../../../recipes/sao/README.md>`__ and `tests/recipes/sao/ <../../../tests/recipes/sao>`__.
