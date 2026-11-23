The harness section
===================

The ``harness`` section of the deployment file (``serve.yaml``) names the harness that every scenario of the deployment
has. With it, the deployment has a harness component. Without it, no recipe of the deployment can change a harness.

A harness changes in one of two ways:

- **By a recipe.** The scripts of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ whose
  ``target`` is ``harness`` edit the harness and choose the version that serves. They call the served model, and the models of
  ``inference.models`` (`Name models outside Reef <configuration-inference.rst#name-models-outside-reef>`__).
- **By a method.** A **method** is a harness training algorithm, such as the built-in ``reefine``. A training names it
  in its ``objective``: a person's `training request <http-api-training.rst#set-the-job-parameters>`__, or
  ``reef.train`` in a recipe. Its job runs in the training service, with the models, the coding agent and the sandbox of
  this page.

A minimal example
-----------------

This deployment file (``serve.yaml``) declares a harness on the Pi adapter, in front of a hosted model:

.. code:: yaml

   reef:
     tokens: ["${REEF_TOKEN:?}"]
   inference:
     upstream-url: https://api.openai.com
     upstream-api-key: ${REEF_UPSTREAM_API_KEY:?}
   harness:
     adapter: pi
     state-dir: work/harness

A recipe directory needs ``reef.tokens``, ``reef.recipe-api-url`` and ``reef.recipe-sources``. For a complete
file, see the `deployment file of GEPA's example <../../recipes/gepa/examples/aime/serve.yaml>`__.

The keys
--------

.. list-table::
   :header-rows: 1
   :widths: 27 13 18 42

   * - Key
     - Type
     - Default
     - Meaning
   * - ``harness.adapter``
     - string
     - ``pi``
     - The harness adapter that the trees render for: ``pi``, ``opencode``, ``claude``, ``codex``, ``dsh``, ``hermes``,
       ``native``, ``python``, or an adapter of the ``reef.harness_adapters`` entry point.
   * - ``harness.binary``
     - string
     - Unset
     - The harness binary. Unset installs the adapter's pinned one.
   * - ``harness.state-dir``
     - string
     - ``.reef/harness``
     - The directory of each scenario's history and job records. A relative path starts at the working directory of the
       Reef process.
   * - ``harness.models``
     - object
     - ``{}``
     - The models that a method calls besides the served model (`The models`_).
   * - ``harness.model-metadata``
     - object
     - ``{}``
     - The context window of models, for adapters that need it (`The models`_).
   * - ``harness.agent``
     - object
     - Unset
     - The coding agent of a method (`The coding agent`_).
   * - ``harness.multimodal``
     - object
     - Unset
     - The gateway for images, embeddings, speech and decisions (`The multimodal gateway`_).
   * - ``harness.inference-url``
     - string
     - Unset
     - The URL at which clients reach the inference service. Set it when that service has an address of its own.
   * - ``sandbox.harness-agent``
     - object
     - Unset
     - Where the coding agent runs (`The sandbox of the agent`_).

The models
----------

Each entry of ``harness.models`` has a name of your choice, except ``served``, which is the served model. Reef refuses
any other key than these:

.. list-table::
   :header-rows: 1
   :widths: 20 15 20 45

   * - Key
     - Type
     - Default
     - Meaning
   * - ``url``
     - string
     - Required
     - The provider's base URL, without ``/v1``.
   * - ``model``
     - string
     - Required
     - The model ID at the provider.
   * - ``api``
     - string
     - ``openai``
     - The API of the provider: ``openai``, ``responses`` or ``anthropic``.
   * - ``timeout-s``
     - number
     - ``600``
     - The time limit of a call in seconds.
   * - ``api-key``
     - string
     - Unset
     - The key itself. Reef uses it before ``api-key-env``.
   * - ``api-key-env``
     - string
     - Unset
     - The environment variable that holds the key. Use it to keep the key out of the file.
   * - ``metadata``
     - object
     - Unset
     - The model's ``context-window`` (a positive token count) and ``reasoning`` (a boolean). It needs both.

.. code:: yaml

   harness:
     models:
       reflection:            # a model of the method
         url: https://api.openai.com
         model: gpt-5
         api-key-env: REFLECTION_API_KEY
         metadata:
           context-window: 400000
           reasoning: true
     model-metadata:          # the served model, by its exact name
       Qwen/Qwen3-8B:
         context-window: 40960
         reasoning: true

``harness.model-metadata`` gives the same two values for the served model. It maps an exact model name to them, and does
not apply to the models of ``harness.models``. Only an adapter that writes model metadata, such as ``codex``, uses the
values. Without an entry for the served model, such an adapter reads the provider's ``/models``. Reef does not read
``/models`` for a model of ``harness.models``.

The coding agent
----------------

Set ``harness.agent`` for a method that runs a coding agent. Without it, a job whose method needs an agent fails its
check. Its keys:

.. list-table::
   :header-rows: 1
   :widths: 20 15 20 45

   * - Key
     - Type
     - Default
     - Meaning
   * - ``adapter``
     - string
     - ``pi``
     - An adapter that takes a text prompt.
   * - ``binary``
     - string
     - Unset
     - The agent's binary. Unset runs ``harness.binary`` when the agent and the harness have the same adapter, and
       else the adapter's pinned binary, which Reef installs.
   * - ``timeout-s``
     - number
     - ``1800``
     - The time limit of the agent in seconds.

The multimodal gateway
----------------------

Set ``harness.multimodal`` once for the deployment to let a method's agent try changes that use images, embeddings,
speech or decisions. The ``reefine`` method uses it on requests that its coding agent answers. The agent and its
trials call the gateway through Reef and hold no key. Its keys:

.. list-table::
   :header-rows: 1
   :widths: 20 15 20 45

   * - Key
     - Type
     - Default
     - Meaning
   * - ``preset``
     - string
     - ``openrouter``
     - The kind of gateway: ``openrouter``, or ``openai-compatible`` for OrcaRouter, LiteLLM and others.
       ``openai-compatible`` serves no decisions.
   * - ``url``
     - string
     - The preset's address
     - The gateway's HTTP or HTTPS address, without ``/v1``. ``openai-compatible`` requires it.
   * - ``api-key``
     - string
     - Unset
     - The key itself. Reef uses it before ``api-key-env``. An empty value is no key.
   * - ``api-key-env``
     - string
     - Unset
     - The environment variable that holds the key. Use it to keep the key out of the file.

.. code:: yaml

   harness:
     agent: {}
     multimodal:
       preset: openai-compatible
       url: https://gateway.example.com
       api-key-env: MULTIMODAL_API_KEY

Without a key, Reef uses the key of the served model when that model is at the same address. Without either key, and
without the section, the multimodal routes answer ``501`` to the agent.

``reef serve`` refuses an unknown key, preset or unusable ``url`` before it starts a process. The training service
reads the variable of ``api-key-env`` when it starts, and stops with an error when it needs the variable and the
variable has no value. In a deployment with separate services, only the training service needs the variable.

The sandbox of the agent
------------------------

``sandbox.harness-agent`` names the ``provider`` of the sandbox in which a method's coding agent runs, with the
provider's options beside it:

.. code:: yaml

   sandbox:
     harness-agent:
       provider: host

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - ``provider``
     - Where the agent runs
     - Options
   * - ``none``
     - On the Reef host, without isolation.
     - None
   * - ``host``
     - In the host's sandbox: bubblewrap on Linux, Seatbelt on macOS.
     - None
   * - ``e2b``, ``modal``, ``boxd``, or ``package.module:ClassName``
     - In a cloud sandbox
     - The provider's options

Without ``sandbox.harness-agent``, the coding agent runs in the host's sandbox where the host has one. Where the host
has none, the agent is off: the ``reefine`` method then answers in text, and a job of another method that needs the
agent fails its check.

For sandbox setup, see `Sandboxes <../developer-guide/production-interfaces.rst#sandbox>`__.
