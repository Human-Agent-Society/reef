Reef CLI
========

The ``reef`` command has three subcommands. This page gives the synopsis, the options and an example of each.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it does
   * - `reef serve <#reef-serve>`__
     - Starts Reef from a deployment file, or from flags alone.
   * - `reef scenario mount <#reef-scenario-mount>`__
     - Mounts a recipe file on a scenario of a running Reef.
   * - `reef recipe <#reef-recipe>`__
     - Runs a recipe directory on a scenario of a running Reef, reads its runs, and stops one.

``reef --version`` prints the installed version. ``reef --help`` lists the commands.

``reef serve``
--------------

.. code:: text

   reef serve [-c FILE] [--<section>.<key> VALUE ...] [--provider {ollama,openai}]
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
     - Overrides one deployment key, such as ``--inference.backend`` or ``--reef.port``. Flags take deployment
       keys only (`How Reef reads values <configuration.rst#how-reef-reads-values>`__).
   * - ``--provider ollama``
     - Proxies to the local Ollama server.
   * - ``--provider openai``
     - Proxies to OpenAI, with the key in ``REEF_UPSTREAM_API_KEY`` or ``--inference.upstream-api-key``. Explicit
       URL and key flags take priority over ``--provider``. Each scenario names its model when it is created.
       ``reef serve --model`` was removed and fails with exit status 2.
   * - ``--service NAME``
     - Runs one service in this process: ``control``, ``inference``, ``samples``, ``training``, ``evaluation``,
       ``data`` or ``harness``. Without it, one process runs all of them (`Split the services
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
<../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__).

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
     - A YAML file with a ``recipe`` section and, optionally, ``activation`` and ``pipeline`` sections and a
       ``model`` key (`The recipe file <../user-guide/recipes/recipe-file.rst>`__). The command expands its
       ``${VAR}`` references from the environment.
     - Required
   * - ``--model MODEL``
     - The model that a new scenario serves, such as a provider's model name, in place of the recipe file's
       ``model`` (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__). An existing scenario must serve
       it already (409). A deployment that trains only its own model, such as Spindle, refuses another model.
     - The recipe file's ``model``. Without a model, Reef refuses a new scenario unless the deployment names its
       own model.
   * - ``--url URL``
     - The Reef server. The command does not read ``REEF_URL``: pass ``--url "$REEF_URL"`` for another server.
     - ``http://127.0.0.1:8900``
   * - ``--token TOKEN``
     - The service token.
     - ``$REEF_TOKEN``

The command sends the recipe to ``POST /reef/scenarios`` (`Create a scenario
<http-api-scenarios.rst#post-reef-scenarios>`__).

Example. Mount the recipe file of `SFT <../user-guide/recipes/sft.rst>`__:

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

On success, the command prints the scenario and the stored recipe as JSON, and exits with status 0. Output
(shortened: Reef stores the recipe object as the file gives it):

.. code:: json

   {
     "scenario": "my-scenario",
     "recipe": {
       "implementation": "reef.plugins.samples:WeightTrainingRecipe",
       "report": "reef.plugins.samples:TeacherContextReport",
       "config": {"job-parameter-kinds": ["trajectory"], "job-parameters": {"objective": "sft"}},
       "jobs": {"job-samples": 64},
       "pipeline": {"jobs": {"module": "reef.plugins.samples:SFTJobData"}}
     }
   }

On failure, the command prints ``[reef] ERROR:`` with the reason, and exits with status 2:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Cause
     - Example message
   * - The file has a section other than ``recipe``, ``activation``, ``pipeline`` and ``model``
     - ``recipe file serve.yaml holds inference, reef, storage: a recipe file holds recipe, activation, pipeline
       and model; the deployment file holds the rest``
   * - The file has no ``recipe`` section
     - ``recipe file recipe.yaml needs a recipe section``
   * - Reef refuses the recipe: 400 for a recipe that fails a check
     - ``Reef refused the recipe (400): scenario 'demo' refused the recipe: cannot import recipe reference
       'recipes.missing.recipe:MissingRecipe': No module named 'recipes.missing'``
   * - Reef refuses the token: 401 for an unknown token, 403 for a token that is not the service token
     - ``Reef refused the recipe (401): invalid service token``
   * - The command cannot reach Reef at ``--url``
     - ``cannot reach Reef at http://127.0.0.1:8900: [Errno 61] Connection refused``

``reef recipe``
---------------

.. code:: text

   reef recipe run SCENARIO DIRECTORY [--model MODEL] [--config JSON | --config @PATH] [--url URL] [--token TOKEN]
   reef recipe status SCENARIO [RUN_ID] [--url URL] [--token TOKEN]
   reef recipe stop SCENARIO RUN_ID [--url URL] [--token TOKEN]

``reef recipe run`` starts a run of the recipe directory ``DIRECTORY``, which holds ``recipe.yml``, on the scenario
``SCENARIO`` of a running Reef (`HTTP API: recipe runs <http-api-recipe-runs.rst>`__). It does three steps:

#. It reads ``recipe.yml`` and stops at a key or value that Reef refuses.
#. It packs the directory as a ``tar.gz``, without caches such as ``__pycache__`` and ``.git``, and uploads it to
   ``PUT /reef/recipe-sources/{sha256}``. The same files give the same digest.
#. It sends ``POST /reef/scenarios`` with ``recipe_run``. Reef checks the run, creates the scenario when it does not
   exist, with ``--model`` as its model, and starts the run, with ``--config`` merged into the ``config`` of
   ``recipe.yml``. A run that Reef refuses creates no scenario.

``reef recipe status`` prints the runs of the scenario, or the run ``RUN_ID`` with its newest rounds and the training
that each waited for (`Read a recipe run <http-api-recipe-runs.rst#read-a-recipe-run>`__). ``reef recipe stop`` stops the run
``RUN_ID``. Each command takes the service token. The Reef server must keep recipe sources (``reef.recipe-sources``)
and run rounds (``reef.recipe-api-url``, and the evaluation service with Harbor).

.. list-table::
   :header-rows: 1
   :widths: 25 50 25

   * - Argument or option
     - What it is
     - Default
   * - ``SCENARIO``
     - The scenario's name.
     - Required
   * - ``DIRECTORY``
     - The recipe directory: ``recipe.yml``, ``environment/Dockerfile``, ``src/`` and, optionally, ``tests/``.
     - Required (``run``)
   * - ``--model MODEL``
     - The model that a new scenario serves. An existing scenario must serve it already (409).
     - None: the deployment's own model, if it names one
   * - ``--config``
     - A JSON object, or ``@PATH`` of a JSON file that holds one, merged into the ``config`` of ``recipe.yml``.
     - None
   * - ``--url URL``
     - The Reef server.
     - ``http://127.0.0.1:8900``
   * - ``--token TOKEN``
     - The service token.
     - ``$REEF_TOKEN``

Example. Run the `minimal recipe <../../recipes/minimal/README.md>`__ on Tinker:

.. code:: bash

   reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B

On success, each command prints Reef's answer as JSON, such as the run with its ``run_id`` and the state
``running``, and exits with status 0. On a refusal, or when Reef is not reached, it prints ``[reef] ERROR:`` with
Reef's message, and exits with status 2.
