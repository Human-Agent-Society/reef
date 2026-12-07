SFT: supervised fine-tuning
===========================

SFT trains the model's weights on target responses, with token cross-entropy. Use it for demonstrations, imported
responses or uploaded conversations; for the model's own responses, use `SDFT <../../../recipes/sdft/README.md>`__.
``reef.control.recipe.sft:SFTRecipe`` ships with Reef.

- **You need:** Slime (`Train model weights <../evolve-your-model.rst>`__) or
  `Tinker <../production.rst#train-with-tinker>`__.
- **You need:** one chat template, thinking mode included, for serving and training.

Run the example
---------------

The deployment file, ``serve.yaml``, trains with Slime:

.. code:: yaml

   training:
     backend: slime

The recipe file, ``recipe.yaml``, selects SFT and sets Slime's training hyperparameters of each job
(`Set Slime's options <../../reference/configuration-training.rst#set-slime-s-options>`__). Mount it with
``reef scenario mount my-agent recipe.yaml``
(`Mount a recipe on a scenario <../../reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__):

.. code:: yaml

   recipe:
     implementation: reef.control.recipe.sft:SFTRecipe
     config:
       job-parameters:
         options:
           global-batch-size: 64
           rollout-batch-size: 64
           num-rollout: 100000000
           disable-compute-advantages-and-returns: true
     samples:
       target: response
       max-tokens: 8192
     jobs:
       job-samples: 64

Write an inference record and a report for each example
(`file format <../../reference/http-api-records.rst#post-reef-records>`__):

.. code:: jsonl

   {"agent_record_id": "sft-0001", "request_type": "inference", "payload": {"model": "served-model", "messages": [{"role": "user", "content": "What is 2 + 2?"}], "response": {"choices": [{"message": {"role": "assistant", "content": "4"}}]}}}
   {"agent_record_id": "sft-0001-report", "request_type": "report", "payload": {"references": ["sft-0001"]}}

Import the file:

.. code:: bash

   reef-client import records.jsonl --url http://127.0.0.1:8900 --scenario my-agent

Result: a job starts when ``job-samples`` reports are ready. To train again, import with new record IDs.

What it trains
--------------

- Each report references exactly one recorded request. The target is the report's ``metadata.teacher_context``,
  or the recorded response.
- Scores do not filter or weight the targets, so report only what should train.
- Targets still train after new weights serve.

Configuration
-------------

These keys are in the recipe file:

- ``recipe.samples.target``: ``demonstration`` (default) or ``response``.
- ``recipe.samples.max_tokens``: the longest rendered segment, prompt included, that trains. 0 sets no limit.
- ``recipe.jobs.job_samples`` (required), and ``recipe.config.job_parameters``
  (`job parameters <../../developer-guide/write-a-recipe.rst#the-job>`__).

To train on whole conversations,
`upload ATIF trajectories <../../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__:

- Agent turns train, except turns with ``is_copied_context: true``.
- Reef refuses images.
- A trajectory with a segment over ``max_tokens`` does not train. SFT skips untrainable ones with a warning.

Results and code
----------------

No measured results yet. Code: `reef/control/recipe/sft.py <../../../reef/control/recipe/sft.py>`__; tests:
`tests/control/recipe/test_sft_recipe.py <../../../tests/control/recipe/test_sft_recipe.py>`__.
