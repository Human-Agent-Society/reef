The deployment file
===================

The deployment file, such as ``serve.yaml``, sets what Reef runs: the server, the serving engines or the provider,
the training backend, the harness, storage and the processes. This page shows a minimal file, lists its sections,
and explains how Reef reads its values. The `settings reference <configuration-settings.rst>`__ lists every key, with its type and default.

A minimal file
--------------

This deployment file (``serve.yaml``) connects a local Reef server to a hosted model, and requires a token on each
request:

.. code:: yaml

   reef:
     token: ${REEF_TOKEN:?}
   inference:
     upstream-url: https://api.openai.com
     upstream-api-key: ${REEF_UPSTREAM_API_KEY:?}

Set the token and your provider key, and start Reef:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...
   reef serve -c serve.yaml

A file reads an environment variable only through ``${VAR}``. So with a file that has no ``reef.token`` or
``reef.tokens``, a Reef on ``127.0.0.1`` takes requests without a token, even when ``REEF_TOKEN`` is set. Without a
file, Reef reads ``REEF_TOKEN`` (`How Reef reads values`_).

Without a file, ``reef serve --provider openai`` starts an equivalent server
(`Quickstart <../getting-started/quickstart.rst>`__). It takes its token from ``REEF_TOKEN`` when that variable is
set.

For local inference, remove the upstream keys and set ``inference.backend`` (``sglang`` or ``vllm``). The engine
starts when the first scenario serves, with that scenario's model, and serves only that model: a scenario of another
model fails to start. Local inference needs the engine and GPU-enabled PyTorch.

Reef reads the file once, at startup. To change it, stop Reef, edit the file and start Reef again.

The deployment file holds no recipe. Each scenario mounts its recipe from a separate recipe file, while Reef runs
(`The recipe file <../user-guide/recipes/recipe-file.rst>`__).

The deployment file names no model. Each scenario names its model: its recipe file's ``model``, ``reef scenario mount
--model``, or the ``model`` of ``POST /reef/scenarios`` (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__). Reef
refuses a scenario that names none. A Spindle deployment is the one exception: it trains the repository of its
``training.options.base``, which is the model of a scenario that names none. ``inference.model-path``,
``inference.upstream-model`` and ``inference.remote.model-path`` were removed, and a file that sets one fails to load
with a message that says where the model goes.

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
     - The serving engine or the upstream provider, and the serving runtime.
   * - ``teacher``
     - The teacher engine of a distillation algorithm, such as ``opd``.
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
     - The generator process, which writes, checks and runs Harbor tasks (`The generator section`_).
   * - ``hinter``
     - Frozen model engines that a recipe's script asks for hints (`The hinter section`_).
   * - ``execution`` and ``executors``
     - Where each kind of worker runs, and named executor profiles.
   * - ``sandbox``
     - Where tasks and agents run: the Harbor tasks of evaluations and the generator, the runs of a harness recipe,
       and a harness method's coding agent.
   * - ``observability``
     - Experiment tracking and record tracing.
   * - ``harness``
     - The harness that recipes evolve (`The harness section <configuration-harness.rst>`__).

Reef refuses a deployment file with a ``recipe``, ``pipeline`` or ``activation`` section. Move these sections to a
recipe file, and mount it on a scenario (`Mount a recipe on a scenario
<../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__).

What the deployment declares
----------------------------

The sections decide which components a recipe can train, and how the deployment serves:

- The deployment trains weights only when it sets ``training.backend``. There is no default backend.
- The deployment has a harness component only when it has a ``harness`` section.
- A deployment without ``training.backend`` serves through ``inference.runtime`` when it sets one (``type:
  inference_proxy``, ``tinker`` or another registered type). Otherwise it serves through the proxy to
  ``inference.upstream-url``.
- A deployment with ``training.backend`` selects its serving with ``inference.serving``.

A scenario that mounts no recipe keeps its records and trains nothing, whatever the deployment declares.

The ``generator`` section
-------------------------

The ``generator`` section configures the generator process of `generated tasks
<../user-guide/recipes/generated-tasks.rst>`__. Reef starts the generator before the HTTP server. Select its executor
with ``execution.generator``.

Install Harbor and the sandbox provider on the generator host. With Tinker, install them on the training host too.

.. list-table::
   :header-rows: 1

   * - Provider
     - Needs
   * - Docker
     - A running daemon
   * - E2B
     - ``reef-infra[e2b]`` and ``E2B_API_KEY``
   * - Modal
     - ``reef-infra[modal]``, ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``

The `settings reference <configuration-settings.rst#generator>`__ lists the keys of the section.

The ``hinter`` section
----------------------

The ``hinter`` section starts frozen SGLang engines of one model beside the Reef server, on Ray, with their own
GPUs. Reef starts one engine for every ``hinter.tensor-parallel-size`` GPUs of ``hinter.num-gpus``. Engine ``N`` is the
process ``hinter-N``. It listens on ``hinter.port + N`` and answers OpenAI chat requests under ``/v1``. The engines
stop with the deployment.

A hinter is not the ``teacher`` section:

.. list-table::
   :header-rows: 1

   * - Section
     - Who calls it
     - What a training job gets
   * - ``teacher``
     - Every distillation job of the deployment, which asks it for the token scores of its samples.
     - The engine's address.
   * - ``hinter``
     - A recipe's own script, which asks it for text such as a hint.
     - Nothing. A hint reaches a job only as the metadata of a sample.

The Reef server does not wait for the engines and records none of their calls. A script that needs them waits for
``/health`` of each one. A deployment with ``inference.backend: none`` can hold the section: the engines serve the
model of the section, not a scenario's.

The `settings reference <configuration-settings.rst#hinter>`__ lists the keys of the section.

How Reef reads values
---------------------

Reef takes each value from the first source that sets it:

#. a command-line flag (the last repeated flag wins);
#. the deployment file;
#. an environment fallback;
#. the default.

The environment fallbacks apply only when Reef starts without a file (no ``-c``). Then Reef reads
``REEF_UPSTREAM_URL``, ``REEF_UPSTREAM_API_KEY`` and ``REEF_TOKEN``. With a file, name each
variable in the file with ``${VAR}``. ``observability.tracing.authorization`` is the exception: it reads
``REEF_TRACING_AUTHORIZATION`` also with a file.

One flag is the exception: ``--provider openai`` always reads ``REEF_UPSTREAM_API_KEY``, also with a file. It
fails when the variable is empty, unless ``--inference.upstream-api-key`` gives the key.

Rules for values:

- A flag uses the path of a deployment key, such as ``--inference.backend``. Flags take deployment keys only: set
  recipe keys in the recipe file.
- In YAML, ``${VAR}`` expands to an environment variable or an empty string. Use ``${VAR:?}`` to require a value.
- Use ``${dotted.path}`` for an explicit file or flag value. References to defaults remain literal.
- Pass lists and objects as quoted JSON or YAML on the command line. Use ``--no-<path>`` to disable a boolean option.
- Use the spelling in the settings reference. Some nested sections require underscores.

Check a file before you start
-----------------------------

``reef serve -c serve.yaml --print-config`` prints each resolved value and its source, and exits without starting
processes. Output (shortened):

.. code:: text

   config: /home/me/serve.yaml
   resolved settings:
     reef.host = 127.0.0.1  (default)
     reef.port = 8900  (default)
     ...
     training.backend = null  (default)
     ...
     inference.upstream-url = https://api.openai.com  (file)
     inference.upstream-api-key = ****  (file)
     ...
     reef.token = ****  (file)
     ...

Reef masks secret fields in ``--print-config``. Credentials embedded in ordinary URLs can still appear.

When Reef cannot start:

- An invalid configuration exits with status 2.
- A failed startup exits with status 1, and names the process and the log directory.
