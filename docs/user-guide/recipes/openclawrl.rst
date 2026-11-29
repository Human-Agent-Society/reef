OpenClaw-RL: learn from agent conversations
===========================================

`OpenClaw-RL <https://arxiv.org/abs/2603.10165>`__ trains an agent from its use: a judge reads the user's next message as feedback on the last reply.

What it trains
--------------

The weights, while the model serves. The agent sends no report. The record-to-sample stage rebuilds sessions from recorded traffic,
a judge (PRM) scores each turn, and the ``openclawrl`` objective combines the rewards with distillation from accepted hints.

When to use it
--------------

When users' reactions show what they want. When tasks score each attempt, use `SAO <sao.rst>`__.

Requirements
------------

Slime (`Train model weights <../evolve-your-model.rst>`__), Docker, and a judge on SGLang, which Reef does not start.
The example needs seven GPUs: four train, and one each for the policy, the judge and the simulated student.

Run the example
---------------

.. code:: bash

   docker build -f docker/Dockerfile.reef -t reef-openclawrl .
   hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir ~/models/Qwen3-4B-Thinking-2507
   hf download Qwen/Qwen3-32B --local-dir ~/models/Qwen3-32B
   bash recipes/openclawrl/examples/openclawrl/run.sh

The `homework example <../../../recipes/openclawrl/examples/openclawrl/README.md>`__ runs 72 GSM8K sessions of Hermes with a simulated student.

Configuration
-------------

- The agent sends an ``x-reef-tag-session`` header, stable in a conversation and unique in the scenario. Without it, the stage matches
  transcripts, which identical histories or compaction can break. Unmatched turns, and turns without a renderable hint, do not train.
- ``pipeline.record2sample.config.prm_url`` and ``prm_tokenizer_path``: the judge; an empty ``prm_url`` trains nothing.
  The same section holds the judge's limits and ``session_ttl_s``.
- ``pipeline.sample2job.config.job_samples``: Slime's ``global-batch-size``. Serving and training share one chat template.

Results
-------

One recorded run: the agent passed three sessions in a row, the paper's criterion, at session 14
(`results <../../../recipes/openclawrl/examples/openclawrl/README.md#results>`__).

Code
----

`recipes/openclawrl/ <../../../recipes/openclawrl/README.md>`__ and `tests/recipes/openclawrl/ <../../../tests/recipes/openclawrl>`__.
