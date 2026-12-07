Reef CLI
========

The ``reef`` command has two subcommands. This page gives the synopsis, the options and an example of each.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it does
   * - `reef serve <#reef-serve>`__
     - Starts Reef from a deployment file, or from flags alone.
   * - `reef scenario mount <#reef-scenario-mount>`__
     - Mounts a recipe file on a scenario of a running Reef.

``reef --version`` prints the installed version. ``reef --help`` lists the commands.

``reef serve``
--------------

.. code:: text

   reef serve [-c FILE] [--<section>.<key> VALUE ...] [--model [PROVIDER/]MODEL]
              [--service NAME] [--print-config]

``reef serve`` starts Reef and stays in the foreground. It reads the deployment file once, at startup (`The
deployment file <configuration.rst>`__). Press Ctrl-C to stop it.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Option
     - What it does
   * - ``-c FILE``, ``--config FILE``
     - Reads the deployment file ``FILE``. Without it, Reef starts from flags and environment variables only.
   * - ``--<section>.<key> VALUE``
     - Overrides one deployment key, such as ``--inference.model-path`` or ``--reef.port``. Flags take deployment
       keys only (`How Reef reads values <configuration.rst#how-reef-reads-values>`__).
   * - ``--model ollama/MODEL``
     - Uses ``MODEL`` on the local Ollama server.
   * - ``--model openai/MODEL``
     - Uses ``MODEL`` on OpenAI, with the key in ``REEF_UPSTREAM_API_KEY``.
   * - ``--model MODEL``
     - Sets the upstream model only. The upstream URL comes from the file or the environment. Explicit URL and key
       flags take priority over ``--model``.
   * - ``--service NAME``
     - Runs one service in this process: ``control``, ``inference``, ``training``, ``evaluation``, ``data`` or
       ``harness``. Without it, one process runs all of them (`Split the services
       <../user-guide/production.rst#split-the-services>`__).
   * - ``--print-config``
     - Prints each resolved setting and its source, and exits without starting processes. Secret fields show as
       ``****``.
   * - ``--help``
     - Lists every flag. ``reef serve -c FILE --help`` also lists the flags of the file's components.

Logs and PID files go to ``reef.run-dir``. The default is ``.reef/run``.

Example. From a checkout, start Reef in front of a hosted model:

.. code:: bash

   export REEF_TOKEN="$(openssl rand -hex 16)"
   export REEF_UPSTREAM_API_KEY=sk-...
   reef serve -c recipes/basic/external-provider.yaml

Output (shortened):

.. code:: text

   [reef] config: /home/me/reef/recipes/basic/external-provider.yaml
   [reef] resolved settings:
   [reef]   reef.host = 0.0.0.0  (file)
   [reef]   reef.port = 8900  (file)
   [reef]   inference.upstream-url = https://api.openai.com  (file)
   [reef]   inference.upstream-api-key = ****  (file)
   ...
   [reef] reef: ready at http://127.0.0.1:8900
   [reef] stack up. logs: .reef/run/*.log

Exit status:

- 2: the configuration is not valid. Reef prints ``[reef] ERROR:`` and the reason.
- 1: a process failed to start. Reef names the process and the log directory.

``reef scenario mount``
-----------------------

.. code:: text

   reef scenario mount SCENARIO RECIPE_FILE [--model MODEL] [--url URL] [--token TOKEN]

``reef scenario mount`` mounts the recipe file ``RECIPE_FILE`` on the scenario ``SCENARIO`` of a running Reef. It
creates the scenario when it does not exist (`Mount a recipe on a scenario
<configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__).

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Argument or option
     - What it is
     - Default
   * - ``SCENARIO``
     - The scenario's name.
     - Required
   * - ``RECIPE_FILE``
     - A YAML file with a ``recipe`` section and, optionally, ``activation`` and ``pipeline`` sections (`The recipe
       file <configuration-recipe.rst>`__). The command expands its ``${VAR}`` references from the environment.
     - Required
   * - ``--model MODEL``
     - The model that a new scenario serves, such as a provider's model name, in place of the recipe file's
       ``model`` (`The model <configuration-recipe.rst#the-model>`__). An existing scenario must serve it already. A
       deployment that trains weights takes no model.
     - The recipe file's ``model``, else the deployment's
   * - ``--url URL``
     - The Reef server. The command does not read ``REEF_URL``: pass ``--url "$REEF_URL"`` for another server.
     - ``http://127.0.0.1:8900``
   * - ``--token TOKEN``
     - The service token.
     - ``$REEF_TOKEN``

The command sends the recipe to ``POST /reef/scenarios`` (`Create a scenario
<http-api-scenarios.rst#post-reef-scenarios>`__).

Example. Mount a recipe file that trains with SFT:

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

On success, the command prints the scenario and the stored recipe as JSON, and exits with status 0:

.. code:: json

   {
     "scenario": "my-scenario",
     "recipe": {"implementation": "reef.control.recipe:WeightTrainingRecipe", "jobs": {"job-samples": 4}}
   }

On failure, the command prints ``[reef] ERROR:`` with the reason, and exits with status 2:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Cause
     - Example message
   * - The file has a section other than ``recipe``, ``activation`` and ``pipeline``, or has no ``recipe`` section
     - ``recipe file serve.yaml holds inference, reef, storage: a recipe file holds recipe, activation and
       pipeline; the deployment file holds the rest``
   * - Reef refuses the recipe: 400 for a recipe that fails a check
     - ``Reef refused the recipe (400): scenario 'demo' refused the recipe: the recipe does not load:
       reef.model_path is required``
   * - Reef refuses the token: 401 for an unknown token, 403 for a token that is not the service token
     - ``Reef refused the recipe (401): invalid service token``
   * - The command cannot reach Reef at ``--url``
     - ``cannot reach Reef at http://127.0.0.1:8900: [Errno 61] Connection refused``
