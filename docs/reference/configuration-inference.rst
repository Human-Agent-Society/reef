Inference serving
=================

This page covers the ``inference`` section of the deployment file (``serve.yaml``) when SGLang or vLLM engines serve
the trained weights. The `inference settings <configuration-settings.rst#inference>`__ list every key and default.

A minimal example
-----------------

This ``inference`` section of a deployment file (``serve.yaml``) serves each scenario on one SGLang engine. The same
file sets ``training.backend``, because engines serve the weights of a weight-training deployment. It names no model:
each engine group runs the model of its scenario's recipe file.

.. code:: yaml

   inference:
     serving: engines
     backend: sglang
     num-gpus: 1
     tensor-parallel-size: 1
     options:
       mem-fraction-static: 0.8
     handler-config:
       tool_call_parser: qwen25

Choose where the engines run
----------------------------

.. list-table::
   :header-rows: 1

   * - The engines run on
     - Set
     - Limits
   * - This host's GPUs, SGLang (default)
     - ``inference.backend: sglang``, ``inference.num-gpus``, ``inference.tensor-parallel-size``
     - Set the engine GPUs independently of the training GPUs.
   * - This host's GPUs, vLLM
     - ``inference.backend: vllm``
     - Each engine group runs one engine: its GPU count equals its tensor parallel size.
   * - Other GPU hosts
     - ``inference.remote.components``
     - A trainer's rollout engines need exactly one component.
   * - No engine (supervised training only)
     - ``inference.backend: none``
     - See `Train without an inference engine <configuration-training.rst#train-without-an-inference-engine>`__.

To set up the remote host, see `Serve from a remote GPU host
<../user-guide/production.rst#serve-from-a-remote-gpu-host>`__.

Share the GPUs among scenarios
------------------------------

An engine group is the engines that serve one set of weights on GPUs of their own. Each group runs the model of
its scenario: the model that the scenario names, else the deployment's ``inference.model-path``. A recipe file names
the scenario's model (`The model <configuration-recipe.rst#the-model>`__).

- With full-weight snapshots, Reef starts a group for each version that a scenario serves: its active version, and
  each version that it serves beside that one. A group starts when its version first serves, and stops when no
  route uses the version any more. So scenarios that train full weights share one deployment, each on its own
  engines.
- With adapter snapshots, Reef starts a group for each model when a scenario of that model first serves. The group
  serves the adapters of every scenario of its model, and runs until Reef stops.

The profile sets the size of each group, and ``inference.num-gpus`` the GPUs that the groups on this host share:

.. code:: yaml

   inference:
     num-gpus: 8              # this host's serving GPUs: room for four groups
     profiles:
       qwen-7b:
         num-gpus: 2          # the GPUs of one group
         tensor-parallel-size: 2
         options:
           mem-fraction-static: 0.85

- A deployment names one profile. With a profile, set ``tensor-parallel-size`` and ``options`` in the profile only.
- Without a profile, ``inference.num-gpus``, ``tensor-parallel-size`` and ``options`` describe the one group, and
  the host has room for that group only.
- On other hosts, each entry of ``inference.remote.components`` has its ``url`` and, optionally, ``num-gpus``. A
  component without ``num-gpus`` has room for one group. Start each host with the same ``--num-gpus``.
- When no GPUs are free, a version that needs a new group does not serve: the serving status reports the error,
  and the scenario keeps the version that it served. Stop serving another version to free its group. An adapter
  group frees its GPUs only when Reef stops.
- The older ``inference.remote.url`` and ``slot-urls`` still work. Each URL is a component without ``num-gpus``.

Pass native engine options
--------------------------

Put native engine flags under ``inference.options``, without the leading ``--``. For SGLang, omit the ``sglang-``
prefix but keep ``router-``. On the command line:

.. code:: bash

   reef serve --inference.model-path Qwen/Qwen2.5-1.5B-Instruct \
     --inference.options.mem-fraction-static 0.8

- Set the model, the parallel sizes, the bind address and the API key with Reef settings, not with options.
- A flag such as ``--inference.options.mem-fraction-static`` changes one option. A whole object, such as
  ``--inference.options '{}'``, replaces all options.
- External KV stores are not supported.
- For prefix caching of SGLang adapter snapshots, the adapters need adapter-specific cache keys.

Set the chat handler
--------------------

The chat handler turns each chat request into engine input. Configure it under ``inference.handler-config``, with
underscore keys:

.. list-table::
   :header-rows: 1

   * - Key
     - What it does
   * - ``tool_call_parser``
     - Parses tool calls. Set it for requests that use tools.
   * - ``sampling_defaults``
     - Fills sampling fields that a request omits. Scenario serving settings can override ``temperature``,
       ``top_p`` and ``top_k``.
   * - ``chat_template_kwargs``
     - Arguments of the model's chat template. Request values override single keys.
   * - ``force_reasoning``
     - ``true`` or ``false`` fixes whether each reply starts in reasoning. Unset, the handler reads it from the
       prompt (`Reasoning in chat answers <#reasoning-in-chat-answers>`__).

Training renders each exchange again, so give training the same chat template arguments as serving:
``training.options.apply-chat-template-kwargs`` for Slime, or ``training.options.chat-template-kwargs`` for Tinker.

Reasoning in chat answers
-------------------------

The chat handlers of SGLang, vLLM and Tinker put a thinking model's reasoning in ``reasoning_content`` and its answer
in ``content``. Buffered and streamed answers get the same split. The split does not change the recorded tokens or
the training loss mask.

The handler reads the prompt that the model saw to decide whether the reply starts in reasoning:

.. list-table::
   :header-rows: 1

   * - The prompt
     - Examples
     - The reply starts in
   * - Ends with an open ``<think>``
     - Qwen3.5, Kimi-K2.5, GLM-4.7, MiniMax-M2, DeepSeek-V3.1 with ``thinking: true``
     - Reasoning
   * - Ends with ``</think>``
     - ``enable_thinking: false``, DeepSeek-V3.1 by default
     - The answer
   * - Has no think tag at its end
     - Qwen3 and GLM-4.5 hybrid templates
     - The answer
   * - Ends with an assistant prefill that holds a think tag (Tinker only)
     - A prefill ``<think>\nLet me check`` (open), or ``<think>a</think>The`` on GLM-4.7 (closed)
     - Reasoning if the prefill's last ``<think>`` is not closed, else the answer

Then:

- A reply that starts with ``<think>`` starts in reasoning in each case.
- The reasoning ends at the first ``</think>`` or ``<tool_call>``. A reply that ends before either tag is all
  reasoning.
- A reply that starts in the answer keeps a later ``</think>`` in ``content``. The handler logs a warning once, with
  the request ID.

Hybrid models without ``<think>``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SGLang's and vLLM's own chat endpoints follow the template's default instead. For a Qwen3 or GLM-4.5 model, they
start each reply in reasoning unless the request turns thinking off. Such a model sometimes writes its reasoning and
``</think>`` without ``<think>``. Reef then keeps that reasoning in ``content``, with the warning.

For SGLang and vLLM, set ``force_reasoning: true`` for such a model only when every request thinks. With it, a
reply to an ``enable_thinking: false`` request is all reasoning. Tinker has no ``force_reasoning``.
