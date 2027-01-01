recipe.yml
==========

The manifest of a recipe. It names the scripts and their time limits, holds the config that the scripts read, and lists
what the scripts may do. `The recipe format <recipe-directory.rst>`__ shows the other files of the directory.

Examples
--------

The smallest manifest names the script and its time limit:

.. code:: yaml

   schema: reef.recipe/1
   name: my-recipe
   version: "1"
   src:
     entry: src/run.py
     timeout_sec: 600

This one uses every group of keys that Reef applies:

.. code:: yaml

   schema: reef.recipe/1
   name: my-team/my-recipe
   version: "2"
   target: weights
   environment:
     cpus: 2
     memory_mb: 4096
     storage_mb: 10240
   src:
     entry: src/run.py
     timeout_sec: 3600
     egress: [api.openai.com]
     secrets: [OPENAI_API_KEY]
   tests:
     entry: tests/run.py
     timeout_sec: 7200
   carry: [/work/notes]
   config:
     min_score: 1.0
     job_samples: 16
   permissions:
     actions: [register_set, train, evaluate]
     objectives: [sft]
   budget:
     deadline: 2027-01-31T00:00:00Z
   report: report.schema.json

Keys
----

Reef refuses a key that this page does not list, and a file that the manifest names and the directory does not hold.

.. list-table::
   :header-rows: 1
   :widths: 24 10 14 52

   * - Key
     - Type
     - Default
     - Value
   * - ``schema``
     - String
     - Required
     - ``reef.recipe/1``
   * - ``name``
     - String
     - Required
     - A lower case name, or ``owner/name``. Digits, ``.``, ``_`` and ``-`` can follow the first character
   * - ``version``
     - String
     - Required
     - A text. Quote a number: ``"1"``
   * - ``target``
     - String
     - ``weights``
     - The component that the recipe trains: ``weights``, ``harness``, or another one of the deployment. ``none`` for a
       recipe that only reads, such as `basic <../../../recipes/basic/README.md>`__: it runs on every deployment, and its
       ``permissions`` name no action and no objective
   * - ``environment.cpus``, ``environment.memory_mb``, ``environment.storage_mb``
     - Numbers
     - The sandbox provider's
     - The resources of the container
   * - ``src.entry``
     - String
     - ``src/run.sh``
     - The script of each round, a file below ``src/``
   * - ``src.timeout_sec``
     - Number
     - Required
     - Harbor stops the script after this many seconds
   * - ``src.egress``
     - List
     - ``[]``
     - More hosts that ``src`` may reach: host names, IP addresses or CIDR ranges (`Network and secrets <recipe-scripts.rst#network-and-secrets>`__)
   * - ``src.secrets``
     - List
     - ``[]``
     - Variables of the evaluation service's environment that ``src`` gets (`Network and secrets <recipe-scripts.rst#network-and-secrets>`__).
       A deployment with ``sandbox.recipe-rounds`` refuses a recipe that names one
   * - ``tests``
     - Object
     - No tests
     - ``tests.entry``, a file below ``tests/`` (default ``tests/test.sh``), and ``tests.timeout_sec``, required.
       The directory has ``tests/`` only with this key
   * - ``carry``
     - List
     - ``[]``
     - Absolute container paths that ``src`` of the next round finds again (`Keep data between rounds <recipe-scripts.rst#keep-data-between-rounds>`__)
   * - ``config``
     - Object
     - ``{}``
     - A JSON object that both scripts read. ``reef recipe run --config`` merges into it for one run,
       key by key, in nested objects too. Declare each key that a script reads: Reef refuses a run with another
       top-level key
   * - ``permissions.actions``
     - List
     - ``[]``
     - What the scripts may do (`Permissions`_)
   * - ``permissions.objectives``
     - List
     - ``[]``
     - The built-in `algorithms <../recipes.rst#algorithms>`__ that ``src`` may train, such as ``sft``
   * - ``budget.deadline``
     - String
     - No deadline
     - An ISO 8601 time with a time zone. The run ends then. ``reef recipe run --deadline`` sets an earlier one for
       one run
   * - ``report``
     - String
     - Every report passes
     - The path of a JSON Schema file for client reports (`The reports that a recipe takes`_)

.. note::

   Reef checks these keys but does not apply them yet: ``budget.gpu_hours``, ``budget.credits`` and
   ``permissions.models``. Do not rely on them as a limit.

The reports that a recipe takes
-------------------------------

A recipe that cannot train on a report without a score says so in the file that ``report`` names:

.. code:: json

   {"type": "object", "required": ["score"], "properties": {"score": {"type": "number"}}}

While the run runs, ``POST /reef/report`` checks each report against this schema, and answers 400 with the field that is
wrong, such as ``score is required``. So a client learns at once that its report cannot train. `GET .../contract
<../../reference/http-api-scenarios.rst#get-reef-scenarios-scenario-contract>`__ shows the schema.

- The schema describes the body as the client sends it, without ``agent_record_id``. Reef stores only ``score``,
  ``feedback``, ``references`` and ``metadata``, so require no other key. ``"additionalProperties": false`` refuses a
  misspelled key.
- Reef takes these keywords: ``type``, ``properties``, ``required``, ``additionalProperties``, ``items`` and ``anyOf``.
  ``title``, ``description``, ``default``, ``examples``, ``$schema`` and ``$comment`` explain and check nothing. The
  start of a run refuses any other keyword, such as ``$ref`` or ``minimum``.
- The file holds at most 64 KiB, 32 levels of schemas, and 16 options in its ``anyOf`` lists together.
- The schema applies from the start of the run to its end. Reef does not check stored reports again, nor reports that
  a client imports with ``POST /reef/records``. So the script still skips a report that it cannot use.

Permissions
-----------

An action that ``permissions.actions`` does not list answers 403. Reading records, tasks and artifacts, proposing a
candidate and keeping state need no permission.

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Action
     - Script
     - What it allows
   * - ``register_set``
     - ``src``
     - Make a trajectory set from the scenario's records
   * - ``register_tasks``
     - ``src``
     - Add Harbor tasks to the scenario as a benchmark
   * - ``train``
     - ``src``
     - Start a training job with one of ``permissions.objectives``
   * - ``import_artifact``
     - ``src``
     - Make a harness artifact from edited files. ``target`` must be ``harness``
   * - ``evaluate``
     - ``src``, ``tests``
     - Run an artifact on tasks

The format reserves more names, which no route uses yet: ``make_samples``, ``generate_tasks``, ``process``, ``agent``,
``call_model`` and ``sandbox``. To call the served model, ``src`` needs no permission.
