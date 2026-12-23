SFT: supervised fine-tuning
===========================

SFT trains the model's weights on target responses, with token cross-entropy. Use it for demonstrations, imported
responses or uploaded conversations; for the model's own responses, use `SDFT <../../../recipes/sdft/README.md>`__.
Its classes ship with Reef: a recipe file names them, with no recipe class of its own.

- **You need:** Slime (`Train model weights <../evolve-your-model.rst>`__) or
  `Tinker <../production.rst#train-with-tinker>`__.
- **You need:** one chat template, thinking mode included, for serving and training.

Run the example
---------------

The deployment file, ``serve.yaml``, trains with Slime:

.. code:: yaml

   training:
     backend: slime

The recipe file, ``recipe.yaml``, makes SFT and sets Slime's training hyperparameters of each job
(`Set Slime's options <../../reference/configuration-training.rst#set-slime-s-options>`__). Mount it with
``reef scenario mount my-agent recipe.yaml``
(`Mount a recipe on a scenario <recipe-file.rst#mount-a-recipe-on-a-scenario>`__):

.. code:: yaml

   recipe:
     implementation: reef.plugins.samples:WeightTrainingRecipe
     report: reef.plugins.samples:TeacherContextReport
     config:
       job-parameter-kinds: [trajectory]
       job-parameters:
         objective: sft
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
   pipeline:
     samples:
       module: reef.plugins.samples:SFTSamples
     jobs:
       module: reef.plugins.samples:SFTJobData

What each part of SFT does:

- ``report``: the reports hold a demonstration (`What it trains`_).
- ``pipeline.samples``: ``SFTSamples`` puts the target response after the recorded request, as the only turn that
  trains.
- ``pipeline.jobs``: ``SFTJobData`` holds the samples as they come. It also takes uploaded trajectories and imported
  train tasks.
- ``job-parameters.objective``: ``sft``, the token cross-entropy of each turn that trains, on Slime or Tinker.
- ``job-parameter-kinds``: only trajectory jobs get the parameters. An imported train task trains only for a training
  request that gives its objective and its rollouts.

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
- A report without its target does not train: its demonstration is missing or blank, its request has no recorded reply,
  or it references several requests. The reports after it train. Reef logs a warning with the report's ID and the
  reason, in the process that makes the samples.
- Scores do not filter or weight the targets, so report only what should train.
- Targets still train after new weights serve.

Configuration
-------------

These keys are in the recipe file:

- ``recipe.samples.target``: ``demonstration`` (default) or ``response``.
- ``recipe.samples.max-tokens``: the longest rendered segment, prompt included, that trains. 0 sets no limit.
- ``recipe.jobs.job-samples`` (required), and ``recipe.config.job-parameters``
  (`job parameters <../../developer-guide/write-a-recipe.rst#the-job>`__).

To train on whole conversations,
`upload ATIF trajectories <../../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__:

- Agent turns train, except turns with ``is_copied_context: true`` and turns whose call ended abnormally:
  ``metrics.extra.finish_reason`` is a truncation (``length``, ``max_tokens``, ``max_output_tokens``,
  ``model_context_window_exceeded``), ``abort``, ``content_filter``, ``refusal``, ``error``, ``failed`` or
  ``cancelled``. These turns stay in the conversation as context. A turn without a finish reason trains.
- A turn can hold a JPEG, PNG, GIF or WebP image as a base64 ``data:`` URI, when the deployment's training backend
  trains on images. Otherwise Reef refuses the upload (400).
- A trajectory with a segment over ``max-tokens`` does not train. SFT skips untrainable ones with a warning.

Results and code
----------------

No measured results yet. Code: `reef/samples/sft.py <../../../reef/samples/sft.py>`__ and
`reef/train/jobs/sft.py <../../../reef/train/jobs/sft.py>`__; tests:
`tests/control/recipe/test_sft_recipe.py <../../../tests/control/recipe/test_sft_recipe.py>`__.
