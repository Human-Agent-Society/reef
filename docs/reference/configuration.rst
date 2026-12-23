The deployment file
===================

The deployment file, such as ``serve.yaml``, sets what Reef runs: the server, the serving engines or the provider,
the training backend, the harness, storage and the processes. ``reef serve -c serve.yaml`` reads it once, at startup:
to change it, stop Reef, edit the file and start Reef again.

This page shows a minimal file, lists its sections, and explains how Reef reads its values. The `settings reference
<configuration-settings.rst>`__ lists every key, with its type and default.

A minimal file
--------------

This deployment file (``serve.yaml``) connects a local Reef server to a hosted model, and requires a token on each
request:

.. code:: yaml

   reef:
     tokens: ["${REEF_TOKEN:?}"]
   inference:
     upstream-url: https://api.openai.com
     upstream-api-key: ${REEF_UPSTREAM_API_KEY:?}

Set the token and your provider key, and start Reef:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...
   reef serve -c serve.yaml

``${REEF_TOKEN:?}`` reads the environment variable, and startup fails when it is not set. Without ``reef.tokens`` in the
file, a Reef on ``127.0.0.1`` takes requests without a token, even when ``REEF_TOKEN`` is set.

Two other ways to start:

- **Without a file:** ``reef serve --provider openai`` starts an equivalent server (`Quickstart
  <../getting-started/quickstart.rst>`__). It reads ``REEF_TOKEN`` when that variable is set.
- **With local inference:** remove the upstream keys and set ``inference.backend`` (``sglang`` or ``vllm``). The engine
  starts when the first scenario serves, with that scenario's model, and serves only that model: a scenario of another
  model fails to start. Local inference needs the engine and GPU-enabled PyTorch.

What the file does not hold
---------------------------

**No recipe.** A scenario gets its recipe while Reef runs, in one of two forms:

- A recipe directory, which ``reef recipe run`` starts (`The recipe directory
  <../user-guide/recipes/recipe-directory.rst>`__). The deployment file must set ``reef.tokens``,
  ``reef.recipe-api-url`` and ``reef.recipe-sources``. Without the last, Reef uses
  ``reef.recipe-host.config.sources``, if it is set.
- A recipe file, which ``reef scenario mount`` mounts (`The recipe file <../user-guide/recipes/recipe-file.rst>`__).

Reef refuses a deployment file with a ``recipe``, ``pipeline`` or ``activation`` section. Move these sections to a
recipe file.

**No model.** Each scenario names its model (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__): with
``--model`` of ``reef recipe run`` or ``reef scenario mount``, with ``model`` in its recipe file, or with ``model`` of
``POST /reef/scenarios``. Reef refuses a scenario that names none. A Spindle deployment is the one exception: it trains
the repository of its ``training.options.base``, which is the model of a scenario that names none.

**No removed keys.** A file or a flag that sets one of these keys is refused, with a message that says what
to write instead:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Removed key
     - Write instead
   * - ``reef.token``
     - ``reef.tokens``, a list. If you had both, put the single token first in the list.
   * - ``inference.model-path``, ``inference.upstream-model``, ``inference.remote.model-path``
     - The model of each scenario.

The sections
------------

A deployment file can have these sections:

.. list-table::
   :header-rows: 1

   * - Section
     - What it sets
   * - ``reef``
     - The server: its address, its tokens, the scenario limits, the runs of recipe directories, and `routing
       <configuration-routing.rst>`__.
   * - ``inference``
     - The upstream provider, or the serving engines (`Inference serving <configuration-inference.rst>`__).
   * - ``teacher``
     - The teacher engine of a distillation algorithm, such as ``opd``.
   * - ``training``
     - The training backend and its native options (`Slime training options <configuration-training.rst>`__).
   * - ``storage``
     - The artifact store, the record store and the data store.
   * - ``data``
     - The size limit of a task archive upload, and the address of a separate data service.
   * - ``evaluation``
     - The evaluation service.
   * - ``task-import``
     - The Harbor tasks that Reef imports.
   * - ``generator``
     - The generator process, which writes, checks and runs Harbor tasks (`The generator section`_).
   * - ``execution`` and ``executors``
     - Where each kind of worker runs, and named executor profiles.
   * - ``sandbox``
     - Where tasks and agents run: the Harbor tasks of evaluations and the generator, the runs of a harness recipe,
       and a harness method's coding agent.
   * - ``observability``
     - Experiment tracking and record tracing (`Observability settings <configuration-observability.rst>`__).
   * - ``harness``
     - The harness that recipes evolve (`The harness section <configuration-harness.rst>`__).

What the deployment declares
----------------------------

The sections decide which components a recipe can train, and how the deployment serves:

- The deployment trains weights only when it sets ``training.backend``. There is no default backend.
- The deployment has a harness component only when it has a ``harness`` section.
- A deployment without ``training.backend`` serves through the first of these that it sets:

  #. ``inference.runtime`` (``type: inference_proxy``, ``tinker`` or another registered type);
  #. ``inference.backend``, one local engine;
  #. ``inference.upstream-url``, a proxy to the provider.

- A deployment with ``training.backend`` selects its serving with ``inference.serving``.

A scenario without a recipe keeps its records, and Reef starts no training for it on its own, whatever the deployment
declares.

The ``generator`` section
-------------------------

The ``generator`` section configures the generator process of `generated tasks
<../user-guide/recipes/generated-tasks.rst>`__. Reef starts the generator before the HTTP server. Select its executor
with ``execution.generator``.

``sandbox.tasks.provider`` selects where the generator runs its tasks. The generator host needs that provider. With
Tinker, the training host needs it too.

.. list-table::
   :header-rows: 1

   * - ``sandbox.tasks.provider``
     - Needs
   * - ``docker`` (default)
     - A running Docker daemon
   * - ``e2b``
     - ``reef-infra[e2b]`` and ``E2B_API_KEY``
   * - ``modal``
     - ``reef-infra[modal]``, ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``

The `settings reference <configuration-settings.rst#generator>`__ lists the keys of the section.

How Reef reads values
---------------------

Reef takes each value from the first source that sets it:

#. a command-line flag (the last repeated flag wins);
#. the deployment file;
#. an environment fallback;
#. the default.

Environment fallbacks
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Variable
     - Key
     - Read
   * - ``REEF_UPSTREAM_URL``
     - ``inference.upstream-url``
     - Only without a file
   * - ``REEF_UPSTREAM_API_KEY``
     - ``inference.upstream-api-key``
     - Only without a file. ``--provider openai`` reads it also with a file.
   * - ``REEF_TOKEN``
     - ``reef.tokens``
     - Only without a file
   * - ``REEF_TRACING_AUTHORIZATION``
     - ``observability.tracing.authorization``
     - With and without a file

- With a file, name each other variable in the file with ``${VAR}``.
- ``--provider openai`` fails when ``REEF_UPSTREAM_API_KEY`` is empty, unless ``--inference.upstream-api-key`` gives the
  key.
- Without a file, Reef keeps ``REEF_TOKEN`` first and adds the values of ``--reef.tokens`` in order. It ignores empty
  and duplicate tokens. Even ``--reef.tokens '[]'`` keeps the environment token. Unset ``REEF_TOKEN`` to stop accepting
  it.

Value syntax
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You write
     - Reef reads
   * - ``${VAR}`` in the file
     - The environment variable, or an empty string when it is not set.
   * - ``${VAR:?}`` in the file
     - The environment variable. Startup fails when it is not set.
   * - ``${dotted.path}`` in the file
     - The value that the file or a flag sets for that key. A reference to a default stays as you wrote it.
   * - ``--<section>.<key> VALUE``
     - One deployment key, such as ``--inference.backend``. Recipe keys go in the recipe.
   * - ``--<section>.<key> '["a", "b"]'``
     - A list or an object, as quoted JSON or YAML.
   * - ``--no-<section>.<key>``
     - ``false`` for a boolean key.

Use the spelling in the settings reference. Some nested sections require underscores.

Check a file before you start
-----------------------------

``reef serve -c serve.yaml --print-config`` prints each resolved value and its source, and exits without starting
processes. Output (shortened):

.. code:: text

   config: /home/me/serve.yaml
   resolved settings:
     reef.host = 127.0.0.1  (default)
     reef.port = 8900  (default)
     reef.tokens = ["****"]  (file)
     ...
     training.backend = null  (default)
     ...
     inference.upstream-url = https://api.openai.com  (file)
     inference.upstream-api-key = ****  (file)
     ...

Reef masks secret fields in ``--print-config``. Credentials embedded in ordinary URLs can still appear.

An invalid configuration exits with status 2, and a failed startup with status 1 (`Exit status of reef serve
<cli.rst#reef-serve>`__).
