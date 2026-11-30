Train with Tinker
=================

Use Tinker to train LoRA adapters from a CPU host: Tinker trains and samples remotely; Reef keeps records, feedback
and artifacts. Spindle, a Tinker-compatible service, trains all parameters.

Before you start
----------------

You need a Reef checkout (Python 3.12+, Git LFS) and a Tinker API key with access to the model.

Run the smoke test
------------------

.. code:: bash

   uv pip install -e '.[tinker]'
   export TINKER_API_KEY="..."
   export REEF_TOKEN=reef-local
   export REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
   reef serve -c tutorials/tinker/serve.yaml
   # when /healthz answers, in another terminal with the same environment:
   python tutorials/tinker/smoke.py

The paid test trains one step on synthetic rewards; run it once per new state directory. It prints
``Committed one Tinker update`` on success. See the `example <../../tutorials/tinker/README.md>`__.

Configure a deployment
----------------------

Set ``training.backend: tinker``, a Tinker model, and a persistent ``training.options.state-dir`` for this deployment
alone (`training settings <../reference/configuration-settings.rst#training>`__). Tinker then serves one training
scenario; to serve more, `serve on SGLang <#serve-on-sglang>`__.

- The Tinker sampler takes text messages on ``/v1/chat/completions`` only. Tools, multimodal content, other routes,
  several outputs and unknown options return 400.
- A stream arrives as one SSE reply when the answer is complete.
- With no token limit, the answer can fill the context window (1024 tokens when the service states none). A prompt that
  fills the window returns 400 ``context_length_exceeded``.
- Use one chat template for training and serving: a sample that does not render or fit does not train.
- Tinker trains ``sft`` and `TTT-Discover <../../recipes/tttd/README.md>`__. SAO, SDFT, SDPO, OPD and OpenClaw-RL need Slime.

To check it, ``GET /reef/scenarios/{scenario}/artifacts`` lists a new artifact after a job.

Jobs, checkpoints and recovery
------------------------------

A new scenario serves the base model. A job restores weights and optimizer state, saves at its end, and saves every
``recipe.config.job_parameters.save_interval`` optimizer steps when set. The next job, and a restart, continue from
the last save, served or not (`train-from <operate.rst#train-from-an-artifact>`__ changes this).

An artifact references a remote checkpoint: keep the account, project, service and checkpoints. Reef never deletes
them and rejects checkpoints of another service. An API call with an unknown result can cost credits or leave a
checkpoint that no artifact names.

Serve on SGLang
---------------

.. code:: yaml

   inference:
     model-path: Qwen/Qwen3-8B
     backend: sglang
     num-gpus: 2
     max-loaded-adapters: 2
   training:
     backend: tinker
     options:
       state-dir: /var/lib/reef/tinker
       lora-rank: 32

Reef converts each checkpoint to a PEFT adapter. Give one adapter slot per scenario, plus one for an update. Match the
base model, tokenizer and chat template; SGLang must support ``lm_head`` adapters. Spindle checkpoints cannot serve this
way, and only stub-engine tests cover this setup. To check it, poll ``inference/status`` until ``state`` is ``ready``.

Serve from a remote GPU host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a GPU host with Reef and SGLang, run ``python -m reef.inference.remote --port 8000`` with
``REEF_REMOTE_CONTROL_TOKEN`` and ``REEF_REMOTE_INFERENCE_TOKEN`` set to two different values. Set the same variables on the Reef host, and
``inference.remote.url`` (prefer HTTPS). The control token can start model code and replace weights. One runtime
controls the component, and stopping it stops the engines. Reef checks the component every 30 seconds and reloads
adapters after a restart.

Train all parameters on Spindle
-------------------------------

Deploy a `Spindle <https://github.com/modal-projects/spindle>`__ full-parameter engine for the exact base revision,
install ``reef-infra[modal]``, and supply Modal credentials, the Spindle key in ``TINKER_API_KEY`` and an
``HF_TOKEN`` that reads the base:

.. code:: yaml

   inference:
     model-path: org/model
   training:
     backend: spindle_full
     options:
       state-dir: /var/lib/reef/spindle-full
       base-url: https://<workspace>--spindle-server.modal.run
       base: hf://org/model@0123456789abcdef0123456789abcdef01234567
       release-repo: org/model-releases
       modal-environment: spindle
       learning-rate: 1.0e-6

Each checkpoint exports weights, tokenizer and templates to a new release commit. Spindle serves it by default, and
Reef's engines can load it. An import must match the base or hold a full-parameter manifest of the same service; other
weights return 400. Use one engine and scenario per base. Each job pays for GPU startup and export. The `training settings
<../reference/configuration-settings.rst#training>`__ describe each key, ``score-centering`` included.

Related
-------

`Train model weights from agent feedback <evolve-your-model.rst>`__, for Slime on your own GPUs.
