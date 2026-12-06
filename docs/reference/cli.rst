Reef CLI
========

The ``reef`` command has two subcommands:

- ``reef serve`` starts Reef from a deployment file.
- ``reef scenario mount`` mounts a recipe file on a scenario of a running Reef.

``reef serve``
--------------

From a checkout, set your provider key in ``REEF_UPSTREAM_API_KEY`` and start Reef:

.. code:: bash

   export REEF_TOKEN="$(openssl rand -hex 16)"
   reef serve -c recipes/basic/external-provider.yaml

Use ``reef serve --help`` to list flags. Press Ctrl-C to stop. Logs and PID files default to ``.reef/run``.

Options:

- ``-c FILE`` reads the deployment file (`The deployment file <configuration.rst>`__). Override a deployment key with
  ``--<section>.<key> VALUE``.
- ``--print-config`` prints resolved settings and their sources. See `credential masking <configuration.rst#how-reef-reads-values>`__.
- ``--service NAME`` runs one service. See `Split services <../user-guide/production.rst#split-the-services>`__ for the names, ports and shared stores.
- ``--model ollama/MODEL`` uses the local Ollama server. ``--model openai/MODEL`` uses OpenAI with ``REEF_UPSTREAM_API_KEY``.
  Other model IDs need an upstream URL. Explicit URL and key flags take priority.

``reef scenario mount``
-----------------------

``reef scenario mount SCENARIO RECIPE_FILE`` mounts the recipe file ``RECIPE_FILE`` on the scenario ``SCENARIO``
of a running Reef, and creates the scenario when it does not exist
(`Mount a recipe on a scenario <configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__).

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

Arguments:

- ``SCENARIO``: the scenario's name.
- ``RECIPE_FILE``: a YAML file with a ``recipe`` section and, optionally, ``activation`` and ``pipeline`` sections
  (`The recipe file <configuration-recipe.rst>`__). The command expands its ``${VAR}`` references from the
  environment.
- ``--url URL``: the Reef server. Default: ``http://127.0.0.1:8900``.
- ``--token TOKEN``: the service token. Default: ``$REEF_TOKEN``.

The command sends the recipe to ``POST /reef/scenarios``
(`Create a scenario <http-api-scenarios.rst#post-reef-scenarios>`__). On success, it prints the scenario and the
stored recipe as JSON:

.. code:: json

   {
     "scenario": "my-scenario",
     "recipe": {"implementation": "reef.recipe.sft:SFTRecipe", "jobs": {"job-samples": 4}}
   }

The command exits with status 2 and prints ``[reef] ERROR:`` with the reason when:

- the file has a section other than ``recipe``, ``activation`` and ``pipeline``, or has no ``recipe`` section;
- Reef refuses the recipe, for example 400 for a recipe that fails a check, or 403 for a token that is not the
  service token;
- the command cannot reach Reef at ``--url``.
