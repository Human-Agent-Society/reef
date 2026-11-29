Guidance-TTT: train the guide, keep the executor frozen
=======================================================

Guidance-TTT trains a small guidance model while a frozen executor writes the programs. It runs on the `TTT-Discover <tttd.rst>`__ recipe.

What it trains
--------------

The guide's weights, as a LoRA adapter. The guide reads the task and the parent's summary and score; the executor turns the parent
program and the guidance into a program; the judge scores it. Reef gets only the guidance receipt, in a `TTT-Discover report <tttd.rst#what-it-trains>`__.

When to use it
--------------

To improve a search with a strong executor that you do not train.

Requirements
------------

The `GPU environment <../../getting-started/installation.rst>`__ with four GPUs, two to train and two to serve; Docker;
a GPT-OSS-120B executor that you serve, or GLM-5.2 through OpenRouter (``OPENROUTER_API_KEY``); and the task's
`judge <../../../recipes/tttd/examples/guidance_ttt/judges/README.md>`__.

Run the example
---------------

.. code:: shell

   uv pip install -e . -e recipes/tttd/examples/guidance_ttt
   cd recipes/tttd/examples/guidance_ttt
   export GUIDANCE_TASK=lasso_path
   python prepare.py "$GUIDANCE_TASK"
   # start the judge, then check it: python smoke.py
   export GUIDANCE_EXECUTOR=local GUIDANCE_EXECUTOR_URL=http://127.0.0.1:8000/v1
   ./run.sh

Tasks: ``polyomino_packing`` (default), ``lasso_path``, ``ahc058``, ``trimul``. ``GUIDANCE_EXECUTOR=openrouter`` selects GLM-5.2.
The default run trains Qwen3-8B for one update of two groups of four.

Configuration
-------------

- The grid is ``pipeline.record2sample.config`` in ``serve.yaml``; ``job_samples`` and ``global-batch-size`` are groups times rollouts.
  The paper's budget: an 8 by 16 grid, ``global-batch-size`` 128, ``steps`` 30.
- Guidance ends with one non-empty ``<guidance>`` block, or it scores 0 without an executor call.
- A missing judge, a malformed score or an executor error stops the step.
- Rank programs by the archive's raw metric: the training reward can use another scale.

The `example README <../../../recipes/tttd/examples/guidance_ttt/README.md>`__ covers judge addresses, variables and restarts.

Results
-------

See the `paper results <../../../recipes/tttd/examples/guidance_ttt/results/paper/README.md>`__ (a larger budget than the default run)
and `earlier Reef runs <../../../recipes/tttd/examples/guidance_ttt/results/README.md>`__.

Code
----

`recipes/tttd/examples/guidance_ttt/ <../../../recipes/tttd/examples/guidance_ttt/README.md>`__ and
``tests/recipes/tttd/test_guidance_ttt*.py``.
