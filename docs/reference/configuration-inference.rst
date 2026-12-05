Inference serving
=================

Set ``inference.serving: engines`` to serve published weights with SGLang or vLLM.
Set the engine's GPU allocation independently of training. For vLLM, GPU count must equal the tensor parallel size.
See the `inference settings <configuration-settings.rst#inference>`__ for defaults.

Use ``inference.remote`` to serve from another GPU host. Each component serves one full-weight checkpoint.
Use ``inference.remote.slot-urls`` for extra slots. Slots do not accept adapters or training rollout engines.
Follow the `remote GPU setup <../user-guide/production.rst#train-with-tinker>`__.

Native backend options
----------------------

Use native flag names without ``--`` under ``inference.options``. For SGLang, omit the ``sglang-`` prefix but keep ``router-``.

.. code:: bash

   reef serve --inference.model-path Qwen/Qwen2.5-1.5B-Instruct \
     --inference.options.mem-fraction-static 0.8

Use Reef settings for the model, parallel sizes, bind address and API key. An option override changes one key.
Passing a whole object, such as ``--inference.options '{}'``, replaces all options.
External KV stores are unsupported. SGLang adapter snapshots need adapter-specific cache keys for prefix caching.

Chat template arguments
-----------------------

Configure the handler under ``inference.handler-config``. Use underscores in key names.

- Set ``tool_call_parser`` for requests that use tools.
- Set ``sampling_defaults`` for omitted fields. Scenario serving settings can override ``temperature``, ``top_p`` and ``top_k``.
- Set ``chat_template_kwargs`` for the model's chat template. Request values override individual keys.
- Set ``force_reasoning`` to ``true`` or ``false`` to fix whether each reply starts in reasoning.
  Leave it unset to read this from each request's prompt, as described below.

Training renders the exchange again. Match its chat template arguments to serving:
set ``training.options.apply-chat-template-kwargs`` for Slime or ``training.options.chat-template-kwargs`` for Tinker.

Reasoning in chat answers
-------------------------

The chat handlers of SGLang, vLLM and Tinker put a thinking model's reasoning in ``reasoning_content`` and its answer
in ``content``. A buffered answer and a streamed answer get the same split.

The handler decides from the prompt that the model saw whether the reply starts in reasoning:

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

A reply that starts with ``<think>`` starts in reasoning in each case. The reasoning ends at the first ``</think>``
or ``<tool_call>``. A reply that ends before either tag is all reasoning. A reply that starts in the answer keeps a
later ``</think>`` in ``content``, and the handler logs a warning once with the request ID.

SGLang's and vLLM's own chat endpoints follow the template's default instead. For a Qwen3 or GLM-4.5 model, they
start each reply in reasoning unless the request turns thinking off. Such a model sometimes writes its reasoning
and ``</think>`` without ``<think>``. Reef then keeps that reasoning in ``content``, with the warning. For SGLang and
vLLM, set ``force_reasoning: true`` for such a model only when every request thinks: with it, a reply to an
``enable_thinking: false`` request is all reasoning. Tinker has no ``force_reasoning``. The split does not change the
recorded tokens or the training loss mask.
