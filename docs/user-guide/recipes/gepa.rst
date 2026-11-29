GEPA: reflective harness optimization
=====================================

`GEPA <https://arxiv.org/abs/2507.19457>`__ rewrites harness text with a reflection model and keeps the candidates that score better.

What it trains
--------------

The harness: rules, skills and commands. The reflection model rewrites one file of a Pareto-front parent from its traces on a minibatch.
A child that beats its parent there is validated; Reef publishes a tree whose mean validation score beats the served tree's.

When to use it
--------------

To improve harness text on fixed tasks with a scorer. To change the whole tree, use `Meta-Harness <../../../recipes/meta_harness/README.md>`__.

Requirements
------------

No GPU: a model endpoint and a reflection-model API key. The example needs Pi 0.84.2.
GEPA puts trace text into its prompt unfenced: use trusted traffic, or have a person activate each tree (``review_kinds``).

Run the example
---------------

.. code:: bash

   cd recipes/gepa/examples/aime
   uv pip install -e .
   REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
   export OPENAI_API_KEY=...
   REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh

The dry run makes no model calls. The `AIME example <../../../recipes/gepa/examples/aime/README.md>`__ scores the first and final trees
on a held-out split. ``--seed`` and ``--budget`` change the search; ``REEF_GEPA_WORKERS`` defaults to 128.

Configuration
-------------

- ``recipe.config.evolution.method``: ``recipes.gepa:GEPA`` with ``minibatch_size`` (default 3), ``max_metric_calls`` and
  ``components`` (default ``[rules, skill]``; text, skill and command files only).
- ``recipe.config.evolution.evaluation``: ``policy: compare`` with ``statistic: mean``; the default statistic is ``wins``.
- ``pipeline.sample2job.config.job_samples``: ``minibatch_size``. Start from the example's ``gepa.yaml``.

Results
-------

Two seeds on AIME 2025: mean held-out gain of 16.00 points against 12.67 for upstream GEPA; the order changes between seeds
(`validation contract <../../../recipes/gepa/examples/aime/README.md#the-validation-contract>`__).

Code
----

`recipes/gepa/ <../../../recipes/gepa/README.md>`__ and `tests/recipes/gepa/ <../../../tests/recipes/gepa>`__.
