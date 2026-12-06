The deployment file
===================

The deployment file sets the parts of Reef that do not change while it runs: the server, the model, the training
backend, the harness, storage and the processes. ``reef serve -c serve.yaml`` reads it once, at startup. To change
it, stop Reef, edit the file and start Reef again. See the `settings reference <configuration-settings.rst>`__ for
all keys, types and defaults.

The deployment file holds no recipe. Each scenario mounts its recipe from a separate recipe file, while Reef runs
(`The recipe file <configuration-recipe.rst>`__).

A typical file
--------------

Save this deployment file as ``serve.yaml`` to connect a local Reef server to a hosted model.

.. code:: yaml

   inference:
     upstream-url: https://api.openai.com
     upstream-api-key: ${REEF_UPSTREAM_API_KEY:?}
     upstream-model: gpt-4o

Set your provider key and run ``reef serve -c serve.yaml``. Use ``--print-config`` to inspect settings before startup.
For local inference, use ``inference.model-path`` with the engine and GPU-enabled PyTorch installed. Remove upstream URL and model settings.

The sections
------------

A deployment file can have these sections:

.. list-table::
   :header-rows: 1

   * - Section
     - What it sets
   * - ``reef``
     - The server: its address, its tokens and the scenario limits.
   * - ``inference``
     - The model, the serving engine or the upstream provider, and the serving runtime.
   * - ``teacher``
     - The teacher engine of a distillation recipe.
   * - ``training``
     - The training backend and its native options.
   * - ``storage``
     - The artifact store, the record store and the data store.
   * - ``data``
     - The size limit of a task archive upload.
   * - ``evaluation``
     - The evaluation service.
   * - ``task-import``
     - The Harbor tasks that Reef imports.
   * - ``generator``
     - The generator process, which writes, checks and runs Harbor tasks.
   * - ``execution`` and ``executors``
     - Where each kind of worker runs, and named executor profiles.
   * - ``observability``
     - Experiment tracking and record tracing.
   * - ``harness``
     - The harness that recipes evolve (`The harness section <configuration-harness.rst>`__).

Reef refuses a deployment file with a ``recipe``, ``pipeline`` or ``activation`` section. Move these sections to a
recipe file, and mount it on a scenario (`Mount a recipe on a scenario
<configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__).

What the deployment declares
----------------------------

The sections decide the components that a recipe can train, and how the deployment serves:

- The deployment trains weights only when it sets ``training.backend``. There is no default backend.
- The deployment has a harness component only when it has a ``harness`` section.
- A deployment without ``training.backend`` serves through ``inference.runtime`` when it sets one (``type:
  inference_proxy``, ``tinker`` or another registered type). Otherwise it serves through the proxy to
  ``inference.upstream-url``. A deployment with ``training.backend`` selects its serving with ``inference.serving``.

A scenario that mounts no recipe keeps its records and trains nothing, whatever the deployment declares.

How Reef reads values
---------------------

Command-line flags override file values, then environment fallbacks, then defaults. The last repeated flag wins.
Without a file, Reef reads ``REEF_UPSTREAM_URL``, ``REEF_UPSTREAM_MODEL``, ``REEF_UPSTREAM_API_KEY`` and ``REEF_TOKEN``.

- A flag uses the path of a deployment key, such as ``--inference.model-path``. Flags take deployment keys only: set
  recipe keys in the recipe file.
- In YAML, ``${VAR}`` expands to an environment variable or an empty string. Use ``${VAR:?}`` to require a value.
- Use ``${dotted.path}`` for an explicit file or flag value. References to defaults remain literal.
- Pass lists and objects as quoted JSON or YAML on the command line. Use ``--no-<path>`` to disable a boolean option.
- Use the spelling in the settings reference. Some nested sections require underscores.

Reef masks secret fields in ``--print-config``. Credentials embedded in ordinary URLs can still appear.
An invalid configuration exits with status 2. A failed startup exits with status 1 and identifies the process and the log directory.
