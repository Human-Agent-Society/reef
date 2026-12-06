SFT: supervised fine-tuning
===========================

Supervised fine-tuning trains target responses with token cross-entropy. ``reef.recipe.sft:SFTRecipe`` ships with Reef.

What it trains
--------------

The weights. Each report references one recorded request; the target is its ``metadata.teacher_context`` or the recorded response.
Scores do not filter or weight targets, so report only what should train. Targets still train after new weights serve.

When to use it
--------------

For demonstrations, imported responses or uploaded conversations. To learn on the model's own responses, use `SDFT <../../../recipes/sdft/README.md>`__.

Requirements
------------

Slime (`Train model weights <../evolve-your-model.rst>`__) or `Tinker <../production.rst#train-with-tinker>`__, and one chat template, thinking mode included,
for serving and training.

Run the example
---------------

The deployment file, ``serve.yaml``, trains with Slime:

.. code:: yaml

   training:
     backend: slime
     options:
       global-batch-size: 64
       disable-compute-advantages-and-returns: true

The recipe file, ``recipe.yaml``, selects SFT. Mount it on the scenario with
``reef scenario mount my-agent recipe.yaml``
(`Mount a recipe on a scenario <../../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__):

.. code:: yaml

   recipe:
     implementation: reef.recipe.sft:SFTRecipe
     samples:
       target: response
       max-tokens: 8192
     jobs:
       job-samples: 64

Write an inference record and a report that references it for each example, and import them
(`file format <../../reference/http-api-records.rst#post-reef-records>`__):

.. code:: jsonl

   {"agent_record_id": "sft-0001", "request_type": "inference", "payload": {"model": "served-model", "messages": [{"role": "user", "content": "What is 2 + 2?"}], "response": {"choices": [{"message": {"role": "assistant", "content": "4"}}]}}}
   {"agent_record_id": "sft-0001-report", "request_type": "report", "payload": {"references": ["sft-0001"]}}

.. code:: bash

   reef-client import records.jsonl --url http://127.0.0.1:8900 --scenario my-agent

A job starts when ``job-samples`` reports are ready. To train again, import with new record IDs.

Configuration
-------------

These keys are in the recipe file:

- ``recipe.samples.target``: ``demonstration`` (default) or ``response``. A report references exactly one request.
- ``recipe.samples.max_tokens``: the longest rendered segment, prompt included, that trains; 0 sets no limit.
- ``recipe.jobs.job_samples`` (required); ``recipe.config.job_parameters``
  (`job parameters <../../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__).
- Whole conversations: `upload ATIF trajectories <../../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__.
  Agent turns train unless ``is_copied_context: true``; images are refused. A trajectory with a segment over ``max_tokens``
  does not train, and SFT skips untrainable ones with a warning.

Results
-------

No measured results.

Code
----

`reef/recipe/sft.py <../../../reef/recipe/sft.py>`__ and `tests/recipe/test_sft_recipe.py <../../../tests/recipe/test_sft_recipe.py>`__.
