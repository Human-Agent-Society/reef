Train model weights from agent feedback
=======================================

Use Slime to train model weights on your own GPUs and serve the checkpoints Reef selects.
For hosted LoRA training, use `Tinker <tinker.rst>`__; to change an agent's files, use
`harness evolution <evolve-your-harness.rst>`__.

Before you start
----------------

Start the `GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__ with persistent
model and checkpoint directories; the base installation has no Slime or CUDA stack. The example needs two GPUs.

Run the example
---------------

From the checkout inside the container:

.. code:: bash

   reef serve -c recipes/sao/examples/imo_answerbench/serve.yaml \
     --inference.model-path ~/models/Qwen2.5-1.5B-Instruct
   # in another terminal:
   curl -f http://127.0.0.1:8900/healthz
   curl -H "Authorization: Bearer reef-local" http://127.0.0.1:8900/reef/status

Follow the `quickstart <../getting-started/quickstart.rst>`__ scenario and feedback steps with ``model: active``.
A job starts when enough eligible samples arrive. Each saved checkpoint becomes an artifact, and the
`activation rule <operate.rst#activation-rule>`__ decides whether it serves.
To check it, find ``operation: training`` in ``GET /reef/scenarios/hello-reef/artifacts``.

Adapt the configuration
-----------------------

`Choose a recipe <recipes.rst>`__ and start from its configuration; keep its GPU layout, loss flags and batch sizes.

- Set ``inference.model-path`` and persistent checkpoint paths.
- Set ``pipeline.sample2job.config.job_samples``, the stored samples per job.
- Use one chat template for training and serving: a sample that does not render does not train.
- Set the `checkpoint cadence <operate.rst#set-the-checkpoint-cadence>`__.

Slime trains one scenario per stack. Each job continues from the latest saved checkpoint, served or not; to train from
another artifact, use `train-from <operate.rst#train-from-an-artifact>`__.
See `Slime training options <../reference/configuration-training.rst>`__ and the recipe's README.

Train a LoRA adapter
--------------------

Start from the `TTT-Discover example <../../recipes/tttd/examples/tttd/README.md>`__. Reef's SGLang integration serves
adapters; its vLLM integration serves full weights only. Each adapter load pauses generation, and
``inference.max-loaded-adapters`` (default 1) sets how many stay loaded. An imported adapter must declare
``peft_type``, contain weights and match the base model (`artifact imports
<../reference/http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__).
To check it, poll ``inference/status`` until the new artifact is ``ready``.

Related
-------

`Recipe catalog <recipes.rst>`__ and `Operate a deployment <operate.rst>`__.
