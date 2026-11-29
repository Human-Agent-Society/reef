SDFT: self-distillation fine-tuning
===================================

`SDFT <https://arxiv.org/abs/2601.19897>`__ learns demonstrations on the model's own responses.

What it trains
--------------

The weights. Each report references one receipt and gives a demonstration:

.. code:: json

   {"references": ["<inference receipt>"], "metadata": {"teacher_context": "<demonstration>"}}

The model that reads the demonstration is the teacher; the same model without it is the student. The ``sdft`` loss is forward KL
over the whole vocabulary along the student's response, and the teacher moves 1% toward the policy each step. Scores do not enter the loss.

When to use it
--------------

To learn skills from demonstrations and forget less than with `SFT <sft.rst>`__, which trains on the demonstration tokens.

Requirements
------------

Slime (`Train model weights <../evolve-your-model.rst>`__) with eight GPUs, four to train and four to serve, and one chat template for both.

Run the example
---------------

.. code:: bash

   cd recipes/sdft/examples/skill_stream
   hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
   ./run.sh

The `skill-stream example <../../../recipes/sdft/examples/skill_stream/README.md>`__ trains Tool Use, then Science Q&A, and scores both every ten steps.

Configuration
-------------

- ``pipeline.sample2job.config.job_samples``: Slime's ``global-batch-size``. Sample after the new artifact serves: older responses do not train.
- ``pipeline.record2sample.config.max_teacher_tokens``: the longest teacher sequence that trains; 0 (default) sets no limit.
- ``training.options``: the ``sdft-*`` flags. The example sets ``sdft-teacher-update-rate: 0``; its moving-teacher runs collapsed.

Results
-------

One run each on Qwen2.5-7B-Instruct: after both stages, Tool Use falls from 67% to 61% with SDFT and from 70% to 56% with SFT
(`results <../../../recipes/sdft/examples/skill_stream/README.md#results>`__).

Code
----

`recipes/sdft/ <../../../recipes/sdft/README.md>`__ and `tests/recipes/sdft/ <../../../tests/recipes/sdft>`__.
