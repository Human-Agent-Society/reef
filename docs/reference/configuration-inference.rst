Inference serving
=================

This page covers the ``inference`` section of the deployment file (``serve.yaml``) when SGLang or vLLM engines serve
the trained weights: where the engines run, how scenarios share the GPUs, and how the engines answer chat requests.
A deployment that trains no weights serves through a provider or one local engine (`What the deployment declares
<configuration.rst#what-the-deployment-declares>`__). Every deployment can also `name models outside Reef`_ for the
scripts of its recipes.

A minimal example
-----------------

This deployment file (``serve.yaml``) serves on one GPU with one SGLang engine, and trains on another GPU. It names no
model: each engine group runs the model of its scenario.

.. code:: yaml

   training:
     backend: slime
     options:
       actor-num-nodes: 1
       actor-num-gpus-per-node: 1
       num-gpus-per-node: 2
   inference:
     serving: engines
     backend: sglang
     num-gpus: 1
     tensor-parallel-size: 1
     options:
       mem-fraction-static: 0.8
     handler-config:
       tool_call_parser: qwen25

The keys
--------

These keys configure the engines. The `inference settings <configuration-settings.rst#inference>`__ list every key of
the section.

.. list-table::
   :header-rows: 1
   :widths: 30 13 20 37

   * - Key
     - Type
     - Default
     - Meaning
   * - ``inference.serving``
     - string
     - ``engines`` when an engine key is set, else the training backend's own
     - How a weight-training deployment serves: ``engines``, ``trainer`` (the training backend serves), ``none``
       (nothing serves) or a ``module:Factory`` runtime. Without ``training.backend``, ``reef serve`` refuses this
       key, ``inference.serving-config``, ``inference.prefix-sharing`` and an ``inference.max-loaded-adapters``
       above 1, because no engine reads them.
   * - ``inference.backend``
     - string
     - ``sglang``
     - The engine: ``sglang``, ``vllm`` or ``none``.
   * - ``inference.num-gpus``
     - integer
     - The tensor parallel size, or the profile's ``num-gpus``
     - The GPUs that the engine groups on this host hold together.
   * - ``inference.tensor-parallel-size``
     - integer
     - ``1``
     - The GPUs of one engine. It must divide the GPU count of a group.
   * - ``inference.options``
     - object
     - ``{}``
     - Native engine flags (`Pass native engine options`_).
   * - ``inference.profiles``
     - object
     - ``{}``
     - The size of an engine group (`Share the GPUs among scenarios`_).
   * - ``inference.remote``
     - object
     - ``{}``
     - Runs the engines on other hosts (`Choose where the engines run`_).
   * - ``inference.max-loaded-adapters``
     - integer
     - ``2``
     - The adapters that an engine keeps loaded. Set at least the number of training scenarios. One more lets a new
       adapter load beside the served one, without a pause of generation. A value above 1 is an engine setting: it
       selects Reef's engines.
   * - ``inference.prefix-sharing``
     - boolean
     - ``true``
     - Shares the prefix cache among requests on the same snapshot. ``false`` turns the prefix cache off.
   * - ``inference.handler-config``
     - object
     - ``{}``
     - How the engines answer chat requests (`Set the chat handler`_).
   * - ``inference.models``
     - object
     - ``{}``
     - The models outside Reef that recipe scripts call by name (`Name models outside Reef`_).
   * - ``inference.timeout-s``
     - number
     - ``300``
     - The time limit of a request in seconds.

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

``inference.remote`` has these keys:

.. list-table::
   :header-rows: 1
   :widths: 25 15 25 35

   * - Key
     - Type
     - Default
     - Meaning
   * - ``components``
     - list
     - Required
     - The components, each with its ``url`` and, optionally, ``num-gpus``: the GPUs that the engine groups may hold
       on it together. Without ``num-gpus``, a component has room for one group.
   * - ``control-token-env``
     - string
     - ``REEF_REMOTE_CONTROL_TOKEN``
     - The environment variable of the token for control calls.
   * - ``inference-token-env``
     - string
     - ``REEF_REMOTE_INFERENCE_TOKEN``
     - The environment variable of the token for inference calls. It must be another variable than
       ``control-token-env``.
   * - ``startup-timeout-s``
     - number
     - ``3600``
     - The time limit of one engine start in seconds, with the model download.
   * - ``shared-filesystem``
     - boolean
     - ``false``
     - ``true`` when the components see the files of the Reef host at the same paths. A full-weight load then sends the
       path and not the files. Start each component with ``--shared-filesystem``.

During the transition release, the older ``inference.remote.url`` and ``slot-urls`` still work.
Each process logs a warning once per old key. Migrate before the next release. Put the first
URL first, then each slot URL in its original order. Omit ``num-gpus`` to keep the same capacity.
Replace both old keys together. For example, a primary URL ``https://a.example`` and a slot URL
``https://b.example`` become

.. code:: yaml

   inference:
     remote:
       components:
         - url: https://a.example
         - url: https://b.example

To set up the remote host, see `Serve from a remote GPU host
<../user-guide/production.rst#serve-from-a-remote-gpu-host>`__.

Share the GPUs among scenarios
------------------------------

An engine group is the engines that serve one set of weights on GPUs of their own. Each group runs the model of
its scenario (`The model of a scenario <http-api-scenarios.rst#the-model-of-a-scenario>`__).

- With full-weight snapshots, Reef starts a group for each version that a scenario serves: its active version, and
  each version that it serves beside that one. When no route uses a version any more, its group stays paused on its
  GPUs. The next version of the same model loads into that group, without an engine start. A paused group stops when
  a version of another model needs its GPUs. So scenarios that train full weights share one deployment, each on its own
  engines.
- With adapter snapshots, Reef starts a group for each model when a scenario of that model first serves. The group
  serves the adapters of every scenario of its model, and runs until Reef stops.

The profile sets the size of each group, and ``inference.num-gpus`` the GPUs that the groups on this host share.
This fragment goes beside the ``training`` section:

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
- On other hosts, start each component with a ``--num-gpus`` equal to the ``num-gpus`` of its entry in
  ``inference.remote.components``.
- When no GPUs are free, a version that needs a new group does not serve: the serving status reports the error,
  and the scenario keeps the version that it served. Stop serving another version to free its group. An adapter
  group frees its GPUs only when Reef stops.

Pass native engine options
--------------------------

Put native engine flags under ``inference.options``, without the leading ``--``. For SGLang, omit the ``sglang-``
prefix but keep ``router-``. On the command line:

.. code:: bash

   reef serve --inference.backend sglang \
     --inference.options.mem-fraction-static 0.8

- Set the model, the parallel sizes, the bind address and the API key with Reef settings, not with options.
- For SGLang adapter snapshots, set ``inference.max-loaded-adapters`` to the number of adapters to keep in CPU memory.
  By default SGLang can use that many in one batch. To keep three loaded but use only one per batch, set
  ``inference.max-loaded-adapters: 3`` and ``inference.options.max-loras-per-batch: 1``. A base-only request also
  counts toward the batch limit. With ``enable-lora-overlap-loading``, keep at most twice the batch limit loaded.
- A flag such as ``--inference.options.mem-fraction-static`` changes one option. A whole object, such as
  ``--inference.options '{}'``, replaces all options.
- With SGLang, ``router-*`` options set the router in front of the engines, such as
  ``router-balance-abs-threshold: 64`` in the deployment file. Set a whole number there, without quotes: a single
  flag of the command line gives text, and the router refuses it. Reef sets these when you do not:

  - With several engines, the router sends a request to the engine that holds its prompt prefix. It takes the engine with
    the fewest requests when the loads differ by more than ``router-balance-abs-threshold`` (10) and
    ``router-balance-rel-threshold`` (1.2). Without a prefix cache, it always takes the engine with the fewest requests.
  - ``router-request-timeout-secs`` is 14400, or 60 seconds more than ``inference.timeout-s`` when that is longer. Keep
    it above the time of your longest generation, also of one whose client gave up.
- External KV stores are not supported.
- For prefix caching of SGLang adapter snapshots, the adapters need adapter-specific cache keys.

Keep conversations in host memory
---------------------------------

An agent that waits for a tool has no request in the engine, so the engine can drop its conversation from the GPU's KV
cache and compute it again at the next call. SGLang's option ``enable-hierarchical-cache`` keeps a copy in the host's
memory instead. Reef turns it on for its SGLang engines and for Slime's rollout engines, with up to half of the host's
free memory. An engine that cannot build it, for lack of memory or because SGLang does not support it for the model,
logs the reason and starts with its GPU cache only.

To turn it off, set ``enable-hierarchical-cache: false`` under ``inference.options``, or
``sglang-enable-hierarchical-cache: false`` for Slime's rollout engines. With ``true``, all engines together take up to
75% of the free memory, and an engine that cannot build the cache fails to start. Reef leaves the option as it is:

- for engines that share their GPUs with the training or go to host memory between steps, and with ``sglang-config``
- with an option that excludes it or sets its size, such as ``disable-radix-cache``, ``enable-lmcache`` or
  ``hicache-size``
- for the local engine of a deployment that trains no weights

The size:

- Without a size, each engine takes the share of the host's free memory that matches its share of the host's GPUs, and
  at most twice its GPU cache. SGLang first keeps 10 GiB free. ``hicache-size`` sets the gigabytes of each engine, and
  ``hicache-ratio`` the multiple of its GPU cache. Each needs ``enable-hierarchical-cache: true``.
- Containers that share one host's memory without a memory limit of their own do not see each other's engines. Set
  ``hicache-size`` there.
- Size it for all open conversations: agents at once, times the tokens of a conversation, times the KV bytes of a token.
  For Qwen3-4B, which has 147 kB per token, 10,000 tokens take 1.5 GB.
- The engine reserves the memory when it starts. Two engines on one host took 14 seconds for 110 GB each.
- A weight update clears this copy too, so no call uses KV of earlier weights.

One RTX 4090 with Qwen3-4B, SGLang 0.5.23 and 3-second tools ran this many calls per second. Each rollout has 12 calls
and grows by 1,200 tokens a call. The share is the prompt tokens that the engine computed again:

.. list-table::
   :header-rows: 1

   * - Agents at once
     - GPU cache only
     - 24 GB of host memory
     - 34 GB of host memory
   * - 10
     - 1.5 (12%)
     - 1.6 (0%)
     - Not measured
   * - 16
     - 0.95 (85%)
     - 1.9 (0.3%)
     - Not measured
   * - 24
     - 0.95 (89%)
     - 1.3 (32%)
     - 1.8 (2%)
   * - 32
     - 0.93 (89%)
     - 1.1 (47%)
     - 1.4 (18%)

The 24 GB hold about 17 of these agents and the 34 GB about 24.

Set the chat handler
--------------------

The chat handler turns each chat request into engine input. Configure it under ``inference.handler-config``, with
underscore keys:

.. list-table::
   :header-rows: 1

   * - Key
     - Type
     - Default
     - Meaning
   * - ``tool_call_parser``
     - string
     - Unset
     - Parses tool calls. Set it for requests that use tools.
   * - ``sampling_defaults``
     - object
     - ``{}``
     - Fills sampling fields that a request omits. Scenario serving settings can override ``temperature``,
       ``top_p`` and ``top_k``. Reef refuses a default or a setting that the engine refuses in a request; vLLM
       takes no ``top_p`` below 1 and no positive ``top_k``.
   * - ``chat_template_kwargs``
     - object
     - ``{}``
     - Arguments of the model's chat template. Request values override single keys.
   * - ``force_reasoning``
     - boolean
     - Unset
     - ``true`` or ``false`` fixes whether each reply starts in reasoning. Unset, the handler reads it from the
       prompt (`Reasoning in chat answers <#reasoning-in-chat-answers>`__).

Training renders each exchange again, so give training the same chat template arguments as serving:
``training.options.apply-chat-template-kwargs`` for Slime, or ``training.options.chat-template-kwargs`` for Tinker.

Only the chat template writes control tokens, such as ``<|im_start|>``, into the prompt. The same characters in a
message, a tool result or a tool definition are ordinary text there, in serving and in training.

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

Name models outside Reef
------------------------

``inference.models`` gives a name to a model at a provider, such as a judge. The ``src`` script of a recipe's round
calls it by that name. Reef adds the address, the model ID and the key, so the script needs none of them.

.. code:: yaml

   inference:
     models:
       judge:
         url: https://api.openai.com
         model: gpt-5
         api-key-env: OPENAI_API_KEY

- A name has letters, digits, ``_`` and ``-``, and starts with a letter or a digit. Reef refuses ``active`` and
  ``served``.
- An entry has the keys of ``harness.models`` (`The models <configuration-harness.rst#the-models>`__). ``timeout-s`` is
  the time limit of a whole call, with its stream.
- A script can call each entry with Chat Completions. Reef converts the call when ``api`` is ``anthropic`` or
  ``responses`` (`the conversions <http-api-inference.rst#call-a-named-model>`__).
- The process that serves inference reads ``api-key-env`` when it starts: ``reef serve``, or the inference service when
  it runs on its own. It does not start when the variable has no value.
- These calls have connections of their own. ``inference.connection-limit`` does not limit them, and they take no
  connection of the served model.
- A deployment with ``reef.routing-manifest`` checks the entries but serves none of them: a call returns 404.
- The setting is separate from ``harness.models``. The ``harness`` section starts the training of a harness, and only
  its methods call its models. ``inference.models`` starts no training.

.. warning::

   The rounds of every scenario can call each of these models, and the provider bills the key of the entry. Reef does
   not limit the number of calls.

   All scenarios share the provider's account of an entry. Reef refuses a reference to a stored conversation, but not
   the ID of a file or a container. Use a key of an account that holds only what each scenario may read.

A script calls ``$REEF_MODELS_URL/judge/v1/chat/completions`` with its round token (`Call a named model
<http-api-inference.rst#call-a-named-model>`__).
