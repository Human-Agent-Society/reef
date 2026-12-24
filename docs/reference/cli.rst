Reef CLI
========

The ``reef`` command starts a Reef server, mounts a recipe on a scenario, runs recipe directories, and makes client
tokens. This page gives the usage, the arguments, the output and the errors of each command.

.. code:: text

   reef [--help] [--version] COMMAND ...

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it does
   * - `reef serve <#reef-serve>`__
     - Starts Reef from a deployment file, or from flags alone.
   * - `reef recipe run <#reef-recipe-run>`__
     - Starts a run of a recipe directory on a scenario of a running Reef.
   * - `reef recipe status <#reef-recipe-status>`__
     - Prints the recipe runs of a scenario, or one run.
   * - `reef recipe stop <#reef-recipe-stop>`__
     - Stops a recipe run.
   * - `reef scenario mount <#reef-scenario-mount>`__
     - Mounts a recipe file on a scenario of a running Reef.
   * - `reef token create <#reef-token-create>`__
     - Makes a token for a client of one scenario.

``reef --version`` (``-V``) prints the installed version, and ``reef --help`` (``-h``) lists the commands. Both exit with
status 0. ``reef`` without a command, or with an unknown one, prints the help and exits with status 2. Each command
takes ``--help``.

Common options
--------------

``reef recipe`` and ``reef scenario mount`` call a running Reef over HTTP. They take these options:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Option
     - Default
     - Meaning
   * - ``--url URL``
     - ``$REEF_URL``, else ``http://127.0.0.1:8900``
     - The Reef server, an ``http`` or ``https`` URL.
   * - ``--token TOKEN``
     - ``$REEF_TOKEN``
     - The service token. Reef refuses any other token.

Each HTTP request has 120 seconds. On success, a command prints Reef's answer as JSON and exits with status 0. On
failure, it prints ``[reef] ERROR:`` with the reason to standard error and exits with status 2. These errors can come
from each of the commands:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Message
     - What to do
   * - ``cannot reach Reef at http://127.0.0.1:8900: [Errno 61] Connection refused``
     - Start Reef, or give its address with ``--url``.
   * - ``the address of Reef is '': ...``
     - Set ``REEF_URL`` or ``--url``. An unset variable in ``--url "$REEF_URL"`` gives an empty address.
   * - ``Reef at http://127.0.0.1:8900 did not answer POST ... in 120 seconds. ...``
     - Reef may still do what the command asked, so read the scenario first. After ``reef recipe run``, list the runs
       with ``reef recipe status``. Run the command again only when the new run is not listed. A run that already ended
       is listed too, and the command would start a second one.
   * - ``Reef refused ... (401): unauthenticated: invalid service token``
     - Set ``REEF_TOKEN`` or ``--token`` to a token of ``reef.tokens``.
   * - ``Reef refused ... (403): forbidden: ...``
     - Use the service token. The token that you gave has fewer rights.

``reef serve``
--------------

Starts Reef and stays in the foreground until you press Ctrl-C. It reads the deployment file once, at startup (`The
deployment file <configuration.rst>`__).

.. code:: text

   reef serve [-c FILE] [--<section>.<key> VALUE ...] [--provider {ollama,openai}]
              [--service NAME] [--print-config]

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Meaning
   * - ``-c FILE``, ``--config FILE``
     - None
     - The deployment file. Without it, Reef starts from flags and environment variables only.
   * - ``--<section>.<key> VALUE``
     - The file's value
     - Sets one deployment key, such as ``--inference.backend`` or ``--reef.port``. ``--no-<section>.<key>`` sets a
       boolean key to false. Recipe keys are refused (`How Reef reads values
       <configuration.rst#how-reef-reads-values>`__).
   * - ``--provider {ollama,openai}``
     - None
     - Proxies to a known provider: ``ollama`` is ``http://127.0.0.1:11434``, and ``openai`` is
       ``https://api.openai.com``. ``openai`` needs a key in ``REEF_UPSTREAM_API_KEY`` or
       ``--inference.upstream-api-key``. Explicit URL and key flags take priority.
   * - ``--service NAME``
     - All services
     - Runs one service in this process: ``control``, ``inference``, ``samples``, ``training``, ``evaluation``,
       ``data`` or ``harness`` (`Split the services <../user-guide/production.rst#split-the-services>`__).
   * - ``--print-config``
     - Off
     - Prints each resolved setting and its source, and exits without starting processes. Secret fields show as
       ``****``.
   * - ``-h``, ``--help``
     - Off
     - Lists every flag. ``reef serve -c FILE --help`` also lists the flags of the file's components.

``reef serve`` reads these environment variables:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Variable
     - Read
     - Meaning
   * - ``REEF_TOKEN``
     - Without a file
     - A service token.
   * - ``REEF_UPSTREAM_URL``
     - Without a file
     - The provider's base URL, without ``/v1``.
   * - ``REEF_UPSTREAM_API_KEY``
     - Without a file, and with ``--provider openai``
     - The provider's key.
   * - ``REEF_TRACING_AUTHORIZATION``
     - Always
     - The ``Authorization`` header of `record tracing <configuration-observability.rst#record-tracing>`__.
   * - Each ``${VAR}`` of the file
     - With a file
     - The value that the file names.

**Result.** Reef prints the resolved settings and then the line ``reef: ready at`` with its address. Logs and PID
files go to ``reef.run-dir`` (default ``.reef/run``).

**Example.** From a checkout, start Reef in front of a hosted model:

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
   [reef]   reef.tokens = ["****"]  (file)
   ...
   [reef]   inference.upstream-url = https://api.openai.com  (file)
   [reef]   inference.upstream-api-key = ****  (file)
   ...
   [reef] reef: ready at http://127.0.0.1:8900
   [reef] stack up. logs: .reef/run/*.log

**Exit status:**

.. list-table::
   :header-rows: 1
   :widths: 10 45 45

   * - Status
     - Cause
     - What to do
   * - 0
     - You stopped Reef, or used ``--print-config`` or ``--help``.
     - Nothing.
   * - 1
     - A process failed to start, or stopped later. The message names the process and the log directory.
     - Read the log of that process.
   * - 2
     - The configuration is not valid: an unknown flag or key, a missing variable, or a refused value. Reef prints
       ``[reef] ERROR:`` and the reason.
     - Correct the file or the flag, and check it with ``--print-config``.

``reef serve`` has no ``--model``: each scenario names its model when it is created (`The model
<../user-guide/recipes/recipe-file.rst#the-model>`__).

``reef recipe``
---------------

These commands start, read and stop the runs of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__.
The deployment must set ``reef.tokens``, ``reef.recipe-sources`` and ``reef.recipe-api-url``, and its evaluation service
needs Harbor.

``reef recipe run``
~~~~~~~~~~~~~~~~~~~

Starts a run of a recipe directory on a scenario, and creates the scenario when it does not exist.

.. code:: text

   reef recipe run SCENARIO DIRECTORY [--model MODEL] [--config JSON | --config @PATH] [--url URL] [--token TOKEN]

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument or option
     - Default
     - Meaning
   * - ``SCENARIO``
     - Required
     - The scenario's name.
   * - ``DIRECTORY``
     - Required
     - The recipe directory: ``recipe.yml``, ``environment/Dockerfile``, ``src/`` and, optionally, ``tests/``. It must
       hold no symbolic link, at most 5 MiB compressed, and at most 64 MiB of files.
   * - ``--model MODEL``
     - The deployment's own model, if it names one
     - The model that a new scenario serves. A new scenario needs it when the deployment names no model: a provider
       deployment refuses a scenario without one. An existing scenario must serve the model already.
   * - ``--config JSON``, ``--config @PATH``
     - None
     - A JSON object, or ``@`` and the path of a JSON file that holds one, such as ``@config.json``. It merges into the
       ``config`` of ``recipe.yml`` key by key, in nested objects too. Other values replace. Reef refuses a top-level
       key that the ``config`` of ``recipe.yml`` does not have.
   * - ``--url URL``, ``--token TOKEN``
     - `Common options`_
     - The Reef server and the service token.

The command does three steps:

#. It checks ``recipe.yml``.
#. It packs the directory without caches such as ``__pycache__`` and ``.git``, and uploads it to
   ``PUT /reef/recipe-sources/{sha256}``. The same files give the same digest.
#. It sends ``POST /reef/scenarios`` with ``recipe_run``. Reef checks the run, creates the scenario when it does not
   exist, and starts the run. A run that Reef refuses creates no scenario.

**Result.** The run:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Meaning
   * - ``run_id``
     - The ID that ``reef recipe status`` and ``reef recipe stop`` take.
   * - ``source``
     - The SHA-256 digest of the uploaded directory.
   * - ``target``
     - What the recipe changes: ``weights`` or ``harness``.
   * - ``config``
     - The ``config`` of ``recipe.yml`` with the keys of ``--config``.
   * - ``state``
     - ``running``, ``finished`` (a script finished the run), ``stopped`` (a person stopped it) or ``failed``.
   * - ``reason``
     - Why the run ended, or null.
   * - ``actions``, ``objectives``
     - The ``permissions`` of ``recipe.yml``: the actions that the scripts may take, and the objectives that they may
       train.

**Example.** Start a recipe whose ``config`` has the key ``min_score``, on a new scenario:

.. code:: bash

   reef recipe run demo my-recipe --model Qwen/Qwen2.5-1.5B-Instruct --config '{"min_score": 0.5}'

Output:

.. code:: json

   {
     "run_id": "0b1028caa3914e1d9e1a2a41c23f5e39",
     "source": "cd7fe426ac543e75bb6d721aa292f9013062e14ceef16cd9f49b181608f0ee02",
     "target": "weights",
     "config": {
       "min_score": 0.5
     },
     "state": "running",
     "reason": null,
     "actions": [
       "train"
     ],
     "objectives": [
       "sft"
     ]
   }

For a recipe that you can run as it is, see the `minimal recipe <../../recipes/minimal/README.md>`__.

**Errors** (exit status 2), beside those of `Common options`_:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Message
     - What to do
   * - ``my-recipe holds no recipe.yml: it is no recipe directory``
     - Give the directory that holds ``recipe.yml``.
   * - ``... To mount a recipe file, run: reef scenario mount SCENARIO recipe.yaml``
     - Run that command: ``recipe.yaml`` is a recipe file, the other form of a recipe.
   * - ``my-recipe/recipe.yml: ...``
     - Correct the key or value that the message names.
   * - ``--config is a JSON object or @PATH of a JSON file: ...``
     - Correct the JSON or the path.
   * - ``(409): run_conflict: the scenario runs recipe run <run_id>: stop it first``
     - Stop that run with ``reef recipe stop``. A scenario runs one recipe at a time.
   * - ``(400): invalid_request: ... the recipe takes no config key 'min-score'; it takes min_score``
     - Correct the key in ``--config``. In a recipe of your own, add the key to ``config`` of ``recipe.yml``.
   * - ``(409): conflict: scenario 'demo' serves the model ...; a scenario's model is set when it is created: ...``
     - Leave out ``--model``, or use another scenario.
   * - ``(501): not_implemented: ... set reef.recipe-sources``, or ``... set reef.recipe-api-url``
     - Set the named setting in the deployment file, and restart Reef.

``reef recipe status``
~~~~~~~~~~~~~~~~~~~~~~

Prints the runs of a scenario, or one run with its newest 20 rounds. Use it to see what a recipe decided and why a run
ended.

.. code:: text

   reef recipe status SCENARIO [RUN_ID] [--url URL] [--token TOKEN]

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument or option
     - Default
     - Meaning
   * - ``SCENARIO``
     - Required
     - The scenario's name.
   * - ``RUN_ID``
     - All runs
     - The run to print, with its rounds.
   * - ``--url URL``, ``--token TOKEN``
     - `Common options`_
     - The Reef server and the service token.

**Result.** Without ``RUN_ID``, an object with ``runs``, a list of runs with the fields of `reef recipe run
<#reef-recipe-run>`__. With ``RUN_ID``, that run and ``rounds``. `Read a recipe run
<http-api-recipe-runs.rst#read-a-recipe-run>`__ defines the fields of a round.

**Example.** Print one run, before its first round:

.. code:: bash

   reef recipe status demo 0b1028caa3914e1d9e1a2a41c23f5e39

Output (shortened):

.. code:: text

   {
     "run_id": "0b1028caa3914e1d9e1a2a41c23f5e39",
     ...
     "state": "running",
     "reason": null,
     ...
     "rounds": []
   }

**Errors** (exit status 2), beside those of `Common options`_:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Message
     - What to do
   * - ``(404): scenario_not_found: unknown scenario 'demo'``
     - Check the scenario's name.
   * - ``(404): not_found: scenario 'demo' has no recipe run '...'``
     - List the runs with ``reef recipe status demo``.

``reef recipe stop``
~~~~~~~~~~~~~~~~~~~~

Stops a recipe run. Use it before you start another recipe on the same scenario. Control cancels the current round. A
training or an evaluation that the run started goes on.

.. code:: text

   reef recipe stop SCENARIO RUN_ID [--url URL] [--token TOKEN]

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument or option
     - Default
     - Meaning
   * - ``SCENARIO``
     - Required
     - The scenario's name.
   * - ``RUN_ID``
     - Required
     - The run to stop.
   * - ``--url URL``, ``--token TOKEN``
     - `Common options`_
     - The Reef server and the service token.

**Result.** The run, with the fields of `reef recipe run <#reef-recipe-run>`__.

**Example:**

.. code:: bash

   reef recipe stop demo 0b1028caa3914e1d9e1a2a41c23f5e39

Output (shortened):

.. code:: text

   {
     "run_id": "0b1028caa3914e1d9e1a2a41c23f5e39",
     ...
     "state": "stopped",
     "reason": "a person stopped the run",
     ...
   }

**Errors** (exit status 2), beside those of `Common options`_:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Message
     - What to do
   * - ``(404): ...``
     - Check the scenario and the run with ``reef recipe status``.
   * - ``(409): run_conflict: recipe run <run_id> does not run``
     - Nothing: the run ended already.

``reef scenario mount``
-----------------------

Mounts a recipe file on a scenario, and creates the scenario when it does not exist. Use it for a recipe that names
Python classes (`Mount a recipe on a scenario
<../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__). For a recipe directory, use `reef recipe run
<#reef-recipe-run>`__.

.. code:: text

   reef scenario mount SCENARIO RECIPE_FILE [--model MODEL] [--url URL] [--token TOKEN]

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Argument or option
     - Default
     - Meaning
   * - ``SCENARIO``
     - Required
     - The scenario's name.
   * - ``RECIPE_FILE``
     - Required
     - A YAML file with a ``recipe`` section and, optionally, ``activation`` and ``pipeline`` sections and a
       ``model`` key (`The recipe file <../user-guide/recipes/recipe-file.rst>`__). The command expands its
       ``${VAR}`` references from the environment.
   * - ``--model MODEL``
     - The file's ``model``
     - The model that a new scenario serves, such as a provider's model name (`The model
       <../user-guide/recipes/recipe-file.rst#the-model>`__). Without a model, Reef refuses a new scenario unless the
       deployment names its own model. An existing scenario must serve the model already. A deployment that trains
       only its own model, such as Spindle, refuses another model.
   * - ``--url URL``, ``--token TOKEN``
     - `Common options`_
     - The Reef server and the service token.

The command sends the recipe to ``POST /reef/scenarios`` (`Create a scenario
<http-api-scenarios.rst#post-reef-scenarios>`__).

**Result.** The scenario, and ``recipe``, the recipe object as Reef stores it.

**Example.** Mount the recipe file of `SFT <../user-guide/recipes/sft.rst>`__:

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

Output (shortened):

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

**Errors** (exit status 2), beside those of `Common options`_:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Message
     - What to do
   * - ``recipe file serve.yaml holds inference, reef, storage: a recipe file holds recipe, activation, pipeline
       and model``
     - Give the recipe file, not the deployment file.
   * - ``recipe file recipe.yaml needs a recipe section``
     - Add the ``recipe`` section.
   * - ``... To run a recipe directory, run: reef recipe run SCENARIO my-recipe``
     - Run that command: the path is a recipe directory or its ``recipe.yml``, the other form of a recipe.
   * - ``Reef refused ... (400): ...: scenario 'demo' refused the recipe: cannot import recipe reference
       'recipes.missing.recipe:MissingRecipe': No module named 'recipes.missing'``
     - Correct what the message names. Reef checked the recipe and mounted nothing.
   * - ``Reef refused ... (409): conflict: scenario 'demo' serves the model ...; a scenario's model is set when it is
       created: ...``
     - Leave out ``--model``, or use another scenario.

``reef token create``
---------------------

Makes a client token, which opens the client routes of one scenario until it expires (`Client tokens
<http-api.rst#client-tokens>`__). Give it to an agent or an application in place of the service token.

.. code:: text

   reef token create SCENARIO --expires-in DURATION [--token TOKEN]

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Argument or option
     - Default
     - Meaning
   * - ``SCENARIO``
     - Required
     - The scenario's name. The command does not check that the scenario exists.
   * - ``--expires-in DURATION``
     - Required
     - How long the token is valid: a whole number from 1 to 999999 and ``m``, ``h`` or ``d``, such as ``30d``.
   * - ``--token TOKEN``
     - ``$REEF_TOKEN``
     - The service token that signs the client token. The command cannot check that Reef accepts it.

The command calls no Reef server, and Reef does not store the token. The token ends when it expires, or when you remove
the service token that signed it (`Give a client a token <../user-guide/production.rst#give-a-client-a-token>`__).

**Result.** The token on standard output, and its scenario and expiry on standard error.

**Example.** Make a token for the scenario ``demo``:

.. code:: bash

   reef token create demo --expires-in 30d

Output (shortened):

.. code:: text

   reef-client.WyJkZW1v...Q.8f400f7b...7a3e
   [reef] The token opens the client routes of 'demo' until 2027-01-23 01:13 UTC.

**Errors** (exit status 2):

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Message
     - What to do
   * - ``reef token create needs the service token: set REEF_TOKEN or --token``
     - Set ``REEF_TOKEN`` to a token of ``reef.tokens``.
   * - ``REEF_TOKEN or --token holds a client or round token; a service token must sign``
     - Use a token of ``reef.tokens``.
   * - ``argument --expires-in: '30' is no duration: ...``
     - Add the unit, such as ``30d``.
