TTT-Discover: train a model at test time
========================================

`TTT-Discover <https://arxiv.org/abs/2601.16175>`__ makes repeated attempts at one hard problem and trains the model while it searches.

What it trains
--------------

The weights, as a LoRA adapter. Each step scores a grid of sibling rollouts, trains on the grid, and commits the program archive.
Each report gives a score and the rollout's grid position:

.. code:: json

   {"references": ["<inference receipt>"], "score": 1.0,
    "metadata": {"step": 0, "group": 0, "rollout": 0, "groups_per_step": 8, "rollouts_per_group": 64}}

When to use it
--------------

For one problem with a score and no known answer. To train a guide for a frozen executor, use `Guidance-TTT <guidance-ttt.rst>`__.

Requirements
------------

Linux, Docker and the `GPU environment <../../getting-started/installation.rst>`__ with four GPUs, two to train and two to serve.
On `Tinker <../tinker.rst>`__, use ``serve-tinker.yaml`` after the `two-rollout smoke <../../../tutorials/tinker/README.md>`__.

Run the example
---------------

.. code:: bash

   cd recipes/tttd/examples/tttd
   ./run.sh

It runs one step of Erdős minimum overlap on Qwen3-8B with eight groups of 64, and exits successfully when the commits exist.
``TTTD_TASK=circle_packing_26`` or ``circle_packing_32`` runs a packing problem; give each problem its own scenario and state directory.
The `example README <../../../recipes/tttd/examples/tttd/README.md>`__ covers program contracts, memory and restarts.

Configuration
-------------

- ``pipeline.record2sample.config.groups_per_step`` and ``rollouts_per_group``: the grid, at least one group of two.
  Report positions are inside the grid, and ``step`` is at least 0.
- ``pipeline.sample2job.config.job_samples`` and ``global-batch-size``: groups times rollouts. A job is one grid of one artifact;
  sample the next after the new artifact serves.

Track the best archived score; the mean reward can fall while it rises.

Results
-------

One Slime run per task: Erdős reached 0.38094 in 25 steps against the paper's 0.38093
(`Erdős <../../../recipes/tttd/examples/tttd/results/formal-8x64-v3-erdos/README.md>`__,
`packing <../../../recipes/tttd/examples/tttd/results/formal-8x64-v3-packing/README.md>`__).

Code
----

`recipes/tttd/ <../../../recipes/tttd/README.md>`__ and `tests/recipes/tttd/ <../../../tests/recipes/tttd>`__.
