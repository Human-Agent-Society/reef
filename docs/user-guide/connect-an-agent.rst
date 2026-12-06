Connect an agent
================

To connect an agent, you put Reef between the agent and its model. Three words are used on this page:

- **Receipt**: Reef stores each model call as a record, and returns the record's ID. That ID is the receipt.
- **Report**: your feedback on one run. It names the run by a receipt.
- **Harness**: for a coding agent, the files that the agent loads: rules, skills, commands and extensions. A harness
  recipe changes them from your reports.

.. list-table::
   :header-rows: 1

   * - Your agent
     - Section
     - What it needs
   * - A program or a framework that calls the OpenAI or the Anthropic API
     - `Any OpenAI-compatible client`_
     - The address of Reef, a token and one header. Any recipe
   * - A Python program
     - `reef-client (Python)`_
     - ``pip install reef-client``. Any recipe
   * - Claude Code, Codex, OpenCode or pi
     - `A coding agent`_
     - A deployment with a ``harness`` section, and a scenario that mounts a harness recipe
   * - Another coding agent
     - `Write an adapter`_
     - An ``adapter.yaml`` in a Python package

Before you start
----------------

You need a Reef that runs, its address and a token. The examples use these variables and the scenario ``demo``:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   export REEF_TOKEN=reef-local

Any deployment works, such as the one of `Use Reef <use-reef.rst>`__. Without a deployment, put Reef in front of a
hosted model. This needs a `Reef checkout <../getting-started/installation.rst>`__, no GPU and no recipe:

.. code:: bash

   export REEF_UPSTREAM_API_KEY=sk-...
   reef serve --inference.upstream-url https://api.openai.com --inference.upstream-model gpt-4o

Then make the scenario. A **scenario** holds one workload: its records, its samples and its versions.

.. code:: bash

   curl -fsS "$REEF_URL/reef/scenarios" \
     -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' -d '{"name": "demo"}'
   curl -fsS "$REEF_URL/reef/scenarios/demo/inference/status" -H "Authorization: Bearer $REEF_TOKEN"

Repeat the second request until ``state`` is ``ready``. When ``state`` is ``failed``, ``error`` says why.

**Notes**

- Each setting is a flag and a variable: ``inference.upstream-url`` (``REEF_UPSTREAM_URL``, the base URL without
  ``/v1``), ``inference.upstream-model`` (``REEF_UPSTREAM_MODEL``), ``inference.upstream-api-key``
  (``REEF_UPSTREAM_API_KEY``) and ``reef.token`` (``REEF_TOKEN``).
- ``inference.upstream-api`` is ``openai`` (default), ``responses`` or ``anthropic``: the API that Reef speaks when it
  calls the model itself, as in the runs of a harness recipe.
- A deployment file holds the same settings
  (`recipes/basic/external-provider.yaml <../../recipes/basic/external-provider.yaml>`__).
- A scenario that mounts no recipe stores its calls and reports, and trains nothing.

Any OpenAI-compatible client
----------------------------

Your agent does two things: it sends each model call to Reef, and it sends one report for each run.

The model call
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Setting of the client
     - Value
   * - Base URL
     - ``$REEF_URL/v1``. A client that adds ``/v1`` itself, such as an Anthropic client, takes ``$REEF_URL``
   * - API key
     - The Reef token. Reef reads ``Authorization: Bearer <token>``, else ``x-api-key``
   * - Header ``x-reef-scenario``
     - The name of an existing scenario
   * - ``model`` of each request
     - ``active``: the version that the scenario serves now. The ID of a served version selects that version

The body of each request is the body of the provider's API:

.. list-table::
   :header-rows: 1

   * - Route
     - API
   * - ``POST /v1/chat/completions``
     - OpenAI Chat Completions
   * - ``POST /v1/responses``
     - OpenAI Responses
   * - ``POST /v1/messages``, ``POST /v1/messages/count_tokens``
     - Anthropic Messages

**Data.** The response is the provider's response, with two more headers:

.. list-table::
   :header-rows: 1

   * - Header
     - Meaning
   * - ``x-reef-agent-record-id``
     - The receipt. A stream has no such header: its receipt is ``reef.agent_record_id`` of an event at the end of
       the stream
   * - ``x-reef-artifact-id``
     - The version that answered

**Example**

.. code:: bash

   curl -sS -i "$REEF_URL/v1/chat/completions" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"model": "active", "messages": [{"role": "user", "content": "What is 2 + 2?"}]}'

**Notes**

- Reef sends the body to the same route of the model behind it. A hosted provider answers the routes of its own API.
  SGLang and vLLM answer ``/v1/chat/completions`` and the two ``/v1/messages`` routes. Tinker answers
  ``/v1/chat/completions`` only.
- A client that cannot send a header puts the scenario in the path: the base URL
  ``$REEF_URL/reef/scenarios/<scenario>/v1``.
- Errors: 400 for a missing ``x-reef-scenario`` or a body that the model does not take, 401 for a wrong token, 404 for
  a scenario that does not exist, and 503 while the model starts.

The report
~~~~~~~~~~

``POST /reef/report``, with the header ``x-reef-scenario``. The report has no path form.

**Data**

.. list-table::
   :header-rows: 1

   * - Body key
     - Meaning
   * - ``references``
     - The receipts that the report is about. For a run, the receipt of its last call
   * - ``score``
     - A finite number, when the recipe reads one
   * - Other keys
     - What the recipe's report class declares, under ``metadata``
       (`Write a recipe <../developer-guide/write-a-recipe.rst>`__)

Reef answers with the ID of the stored report, and with 400 and the name of the field for a report that the recipe
does not take.

**Example**

.. code:: bash

   curl -sS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"references": ["<receipt>"], "score": 1.0}'
   # {"agent_record_id": "83dda9e2...", "scenario": "demo", "request_type": "report"}

**Notes**

- A run of several calls gets one report, with the receipt of its last call. Reef finds the earlier calls from the
  last one, because the last request holds the conversation of the run. With ``minimal``, every reply of the run trains
  (`recipes/minimal/examples/agent.py <../../recipes/minimal/examples/agent.py>`__ drafts an answer and checks it).
- `The client contract <../developer-guide/production-interfaces.rst#the-client-contract-http>`__ has every header and
  every field of the two calls.

reef-client (Python)
--------------------

``reef-client`` is a Python package without dependencies. Each method is one of the HTTP calls above, with the token
and the scenario header added.

.. code:: bash

   pip install reef-client

.. list-table::
   :header-rows: 1

   * - Method of ``ReefClient(url, token=..., timeout_s=30.0)``
     - Returns
   * - ``inference_with_record(scenario, path, body)``
     - The response body and the receipt
   * - ``report(scenario, body, references=[...])``
     - Reef's answer. ``references`` goes into the body. A report class instance is also accepted
   * - ``create_scenario(name)``
     - The scenario. It reads an existing scenario
   * - ``post(path, scenario, body)``, ``get(path)``
     - Any other route

**Example** (`recipes/minimal/examples/client.py <../../recipes/minimal/examples/client.py>`__)

.. code:: python

   client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)

.. code:: python

   def ask(question: str) -> tuple[str, str]:
       """One model call through Reef; return the answer and the call's receipt."""
       request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
       body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
       return body["choices"][0]["message"]["content"], receipt


   def report(receipt: str, score: float) -> None:
       """Report on the run that ends with the call ``receipt``: the score of your own check."""
       client.report(SCENARIO, {"score": score}, references=[receipt])

**Notes**

- An answer with status 400 or more raises ``ReefClientError``, with its ``status`` and ``body``.
- ``ReefClient`` reads the whole response. For a stream, use the provider's client.
- `Use Reef <use-reef.rst>`__ runs this client through the whole loop.

A coding agent
--------------

One command connects Claude Code, Codex, OpenCode or pi to a scenario of a harness recipe. The agent then loads the
harness that the scenario serves, and sends its model calls through Reef.

**What it needs**

- A deployment file whose ``harness.adapter`` names the agent (default ``pi``), and a scenario that mounts a harness
  recipe (`Recipes <recipes.rst>`__, `serve.yaml <../../recipes/gepa/examples/aime/serve.yaml>`__).
- A model behind Reef that answers the agent's API (`The adapters`_).
- Linux or macOS, Python 3.10 or later, and ``reef-client``. Node.js when the agent is not installed: ``connect``
  installs it with npm.

**Connect**

.. code:: bash

   pip install reef-client
   reef-client harness connect demo --reef "$REEF_URL"
   # Done. Open a new terminal and run pi.

``connect`` installs the harness in ``~/.local/share/reef-client/harness/<scenario>/`` (or under ``$XDG_DATA_HOME``),
with the token in a file that only you can read. It registers the harness with the agent's own plugin command, so your
own configuration of the agent stays. It puts a command with the agent's name first on ``PATH``.

From then on, start the agent as before. Each session:

#. Syncs: it sends the files that you changed, and installs the harness that the scenario serves now.
#. Sends the model calls to ``$REEF_URL/reef/scenarios/<scenario>/v1/...``, where Reef stores each one.
#. Sends the harness files that the session changed, such as a new skill, when the agent exits.

**Data.** The harness is a tree of files:

.. list-table::
   :header-rows: 1

   * - Kind
     - The agent uses it as
   * - Rules
     - The instructions that it reads at the start of every session
   * - Skills
     - Agent Skills, which it loads when their description fits the task
   * - Commands
     - Prompt templates that a person runs as ``/name``
   * - Extensions
     - Code that it loads in its process

**Commands.** ``SCENARIO`` is optional when one scenario is installed.

.. list-table::
   :header-rows: 1

   * - Command
     - What it does
   * - ``reef-client harness connect [SCENARIO] [--reef URL]``
     - Sets the machine up
   * - ``reef-client harness run [SCENARIO] [-- AGENT ARGS]``
     - One session. The agent's command runs it for you
   * - ``reef-client harness sync [SCENARIO] [--discard]``
     - Sends your changes and installs the served harness. ``--discard`` drops your changes
   * - ``reef-client harness status [SCENARIO]``
     - The installed version, the served version and the changes not sent
   * - ``reef-client harness disconnect [SCENARIO] [--discard]``
     - Removes the install, the plugin and the command. Refuses while changes are not sent, without ``--discard``

**Report on a session.** A coding agent does not show its receipts. Right after the session, while no other client
uses the scenario, reference the last call that the scenario recorded (needs ``jq``):

.. code:: bash

   RECORDS="$REEF_URL/reef/scenarios/demo/records?request_type=inference&limit=100"
   AFTER=0
   while [ "$AFTER" != null ]; do
     PAGE=$(curl -fsS -H "Authorization: Bearer $REEF_TOKEN" "$RECORDS&after_sequence=$AFTER")
     AFTER=$(jq '.next_after_sequence' <<< "$PAGE")
   done
   LAST=$(jq -er '.records[-1].agent_record_id' <<< "$PAGE")
   curl -fsS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d "{\"references\": [\"$LAST\"], \"score\": 0}"

**Notes**

- To change the harness yourself, edit a file of the install and run ``reef-client harness sync``. Reef merges by line
  for rules, skills and commands, and by file for code. Sync refuses a conflict; fix the file, or ``sync --discard``.
  While a training step runs, Reef refuses the files until the next sync.
- On a scenario without a harness recipe, ``connect`` answers that the scenario serves no files. Set the agent's own
  provider settings as for `any OpenAI-compatible client <#the-model-call>`__ instead: Reef records the calls and
  gives no harness.
- ``--harness-url`` (or ``REEF_HARNESS_URL``) points at the harness service of a split deployment.
- `Evolve a harness <evolve-your-harness.rst>`__ trains the harness from these reports.

The adapters
~~~~~~~~~~~~

An **adapter** describes one agent to Reef. ``harness.adapter`` of the deployment file names one.
``GET /reef/harness/adapters`` lists those that a deployment can load.

.. list-table::
   :header-rows: 1

   * - Adapter
     - Agent
     - Provider API
     - ``harness connect``
   * - ``claude``
     - Claude Code
     - ``anthropic``
     - Yes
   * - ``codex``
     - OpenAI Codex CLI
     - ``responses``
     - Yes
   * - ``opencode``
     - OpenCode
     - ``openai``, ``anthropic``
     - Yes
   * - ``pi`` (default)
     - pi
     - ``openai``, ``responses``, ``anthropic``
     - Yes
   * - ``dsh``
     - DeepSeek Harness
     - ``openai``, ``anthropic``
     - No
   * - ``hermes``
     - Hermes Agent
     - ``openai``
     - No
   * - ``native``
     - Reef's own agent loop, ``reef-native``
     - ``openai``
     - No
   * - ``python``
     - A Python program, which ``uv`` runs
     - ``openai``
     - No

- **Provider API** is the API that the agent speaks. With a hosted model, set ``inference.upstream-api`` to it:
  ``anthropic`` for ``claude``, ``responses`` for ``codex``.
- Reef runs every adapter for the evaluations of a harness recipe. It installs the pinned version, unless
  ``harness.binary`` names a binary. ``native`` has no install, so it does not run on Harbor task directories.
- Most adapters take rules, skills, commands and extensions. ``codex`` takes skills and commands only. ``native``
  takes rules, skills and the code of its loop. ``python`` takes the modules of the program.

Write an adapter
----------------

Write an adapter to connect another coding agent. An adapter is one file, ``adapter.yaml``. Reef loads it as an
``AdapterDescriptor`` (`descriptor.py <../../reef/harness/adapters/descriptor.py>`__). The same file serves an
evaluation run in Reef, a Harbor task in its container, and a person's machine.

.. figure:: ../assets/harness-adapter-modes-light.svg
   :alt: One adapter.yaml, three ways an agent runs. Reef renders the harness tree with the adapter. In an evaluation run in Reef, the agent runs one task in a root that holds only the rendered tree. In a Harbor task, Reef installs the agent in the task's container and the task's tests give the score. On a person's machine, the agent's own command installs the tree as a plugin, and changed files go back to the tree.
   :width: 100%

**The file.** The loader refuses a key that it does not know.

.. list-table::
   :header-rows: 1

   * - Key
     - Required
     - What it declares
   * - ``name``, ``binary``
     - Yes
     - The name that a deployment selects, and the program that a run starts
   * - ``evolve``
     - Yes
     - Each kind of file that Reef may change, with the path where the agent reads it
   * - ``sessions``
     - Yes
     - ``path`` and ``format`` of the session log. ``format`` names a built-in reader, or your ``TrajectoryReader``
       as ``package.module:ClassName`` (`trajectory.py <../../reef/harness/runs/trajectory.py>`__)
   * - ``run.task``
     - Yes
     - ``argv`` of one headless run. ``{task}`` is the text of the task, ``{root}`` the directory of the run
   * - ``config``
     - Yes: the target ``primary``
     - The agent's config files. Each target has a ``path``, and optional ``defaults`` and ``checks``
   * - ``model``
     - A run needs it
     - For each provider API, the config that points the agent at the model: ``{base_url}``, ``{api_key}``,
       ``{model}``, and optionally ``{model_metadata}``, ``{context_window}``, ``{max_output_tokens}``
   * - ``install``
     - No
     - The pinned version of the agent
   * - ``run.layer``
     - ``harness connect`` needs it
     - How a person's machine runs the agent: ``args`` and ``env`` of each session, and the agent's commands that
       ``register`` and ``unregister`` the plugin
   * - ``dirs``
     - No
     - The agent's directories that a run moves into its root
   * - ``renderer``
     - No
     - An ``AdapterRenderer`` class, for render steps that the file cannot state

**Data.** ``evolve`` lists kinds of file (`parts.py <../../reef/harness/adapters/parts.py>`__). The kind fixes the
path in the tree and how Reef merges a person's change:

.. list-table::
   :header-rows: 1

   * - Merge
     - Kind, and its path in the tree
   * - By line
     - ``rules`` (``rules.md``), ``skill`` (``skills/{name}/SKILL.md``), ``command`` (``commands/{name}.md``),
       ``memory`` (``memory/{name}.md``)
   * - By file
     - ``extension`` (``extensions/{name}``), ``program`` (``program/{name}.py``), and the five ``native_*`` kinds under
       ``native/``
   * - Not sent back by a client
     - ``config/<target>.json``, which Reef merges into the config file of that target

Reef renders each config file as: the ``defaults``, then the tree's ``config/<target>.json``, then the ``model``
binding. It writes TOML, YAML, ``.env`` lines or JSON, by the suffix of the path.

**Example.** The smallest built-in adapter, ``python``
(`adapter.yaml <../../reef/harness/adapters/python/adapter.yaml>`__):

.. code:: yaml

   name: python
   binary: uv
   # uv from PyPI at the pinned version. Reef uploads the same version into a task's container.
   install:
     kind: uv
     package: uv
     version: "0.13.4"
     binary_path: "venv/bin/uv"
   # What Reef may evolve: the program's modules. A program is code, so a change always waits for a person.
   evolve:
     program: program/{name}.py
   dirs:
     program/sessions: REEF_PROGRAM_SESSION_DIR
   sessions: {format: python-jsonl, path: program/sessions}
   # The served model reaches the program through this file only. base_url ends in /v1, as an OpenAI client takes it.
   model:
     openai:
       - target: model
         data:
           api: openai
           base_url: "{base_url}/v1"
           api_key: "{api_key}"
           model: "{model}"
   run:
     task:
       argv: ["run", "--script", "{root}/program/main.py", "{task}"]
   # The program's own settings (primary), which a tree's config/primary.json sets, and the model binding (model).
   config:
     primary:
       path: "program/config.json"
       defaults: {}
     model:
       path: "program/model.json"
       defaults: {}

**Register.** Ship ``adapter.yaml`` as package data. Register an entry point of the group ``reef.harness_adapters``
that names an ``AdapterDescriptor``, or a function without arguments that returns one
(`reef_terminus <../../recipes/meta_harness/examples/terminal_bench/reef_terminus/__init__.py>`__):

.. code:: toml

   [project.entry-points."reef.harness_adapters"]
   terminus = "reef_terminus:descriptor"

The deployment then selects ``harness.adapter: terminus``. Reef refuses to start with a name that it cannot load.

**Rules**

- Keep the model endpoint and its key out of the tree: ``model`` writes them at render time. Name in ``checks`` each
  config key that selects a model. For example, ``codex`` states ``model_providers`` with
  ``match: Each(Key(Eq("reef")))``.
- Put a rule in the file when a check can state it. Use the ``renderer`` only for the rest, such as the check of
  ``claude`` that a skill's frontmatter sets no model (`render.py <../../reef/harness/adapters/claude/render.py>`__).
  Each step is a static method and raises ``RenderError`` to refuse a tree.
- Pin the version of the agent in ``install``.
- Declare what a Harbor task gives the agent: ``run.task.skills`` and ``run.task.mcp``. Reef refuses a task that needs
  one that the adapter does not declare.
- Put ``{token}`` in ``run.layer.env`` only: other processes can read a command line.

**Notes**

- A built-in adapter is a directory ``reef/harness/adapters/<name>/`` and a name in ``BUILTIN_ADAPTERS``
  (`adapters/__init__.py <../../reef/harness/adapters/__init__.py>`__).
- Test it as the built-in adapters are tested: ``python -m pytest tests/harness -q``.
  `test_harness_adapter_contract.py <../../tests/harness/test_harness_adapter_contract.py>`__ holds the checks that
  every adapter meets, and `test_harness_render.py <../../tests/harness/test_harness_render.py>`__ compares a render
  with the files in ``tests/harness/data/harness_goldens/<adapter>/``. `tests/smoke/ <../../tests/smoke>`__ runs the
  real agent when a variable such as ``REEF_REAL_PI_BINARY`` names it.
- The docstring of `descriptor.py <../../reef/harness/adapters/descriptor.py>`__ describes every key.
  `Harness adapter <../developer-guide/production-interfaces.rst#harness-adapter>`__ says when Reef reads each key.

Limits
------

- Every token opens every route. For per-user permissions, put a gateway in front of Reef.
- Reef serves HTTP. Put a proxy that ends TLS in front of it.
- A stream that fails after its first event gives no receipt, so its run cannot be reported.
- In a split deployment, the model calls go to the inference service and the reports to control
  (`Run Reef in production <production.rst>`__).
- ``reef-client harness`` runs on Linux and macOS, installs agents only with npm, and edits the startup file of zsh,
  bash and fish only. One agent's command runs one scenario: a second ``connect`` replaces the first.
- OpenCode has no command that removes a plugin. After ``disconnect`` its entry stays, and OpenCode skips the path.
- ``harness.adapter`` takes a name, not a class reference: an adapter of your own needs an installed package.
