Connect an agent
================

An agent is a harness and a model. To connect an agent to Reef, its harness sends the model calls and the feedback
to Reef. This page shows the four ways to do that, from the simplest to the most work:

.. list-table::
   :header-rows: 1

   * - Your harness
     - Section
   * - A program or a framework that calls the OpenAI or the Anthropic API
     - `Any OpenAI-compatible client`_
   * - A Python program
     - `reef-client (Python)`_
   * - Claude Code, Codex, OpenCode or pi
     - `A coding agent`_
   * - Another coding agent
     - `Write an adapter`_

Each section says when to use the way, what you send and what you get back, with the code. Do the steps of
`Start Reef and make a scenario`_ first.

How a client talks to Reef
--------------------------

Every way to connect does the same two things. First, the harness sends each model call to Reef instead of to the
provider. Reef forwards the call to the model, stores the call as a record, and returns the answer with the record's
ID. That ID is the **receipt**. Second, when a run ends, the harness sends a **report**: your feedback on the run, such
as a score. The report names the run by a receipt. The scenario's recipe learns from the reports and the calls that
they name.

For a coding agent, Reef can also give the files that the agent loads, such as its rules and skills. A harness recipe
changes those files, and the agent loads the new files at its next session.

Start Reef and make a scenario
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You need a Reef that runs, its address and a token. The examples use these variables and the scenario ``demo``:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   export REEF_TOKEN=reef-local

Any deployment works, with its own token. The one of `Use Reef <use-reef.rst>`__ keeps its token in ``~/.reef-token``.
Without one, put Reef in front of a hosted model, as the `Quickstart <../getting-started/quickstart.rst>`__ does. This
needs `Reef installed <../getting-started/installation.rst#install-reef-on-a-laptop>`__, and no GPU and no recipe. In
its own terminal, with the environment active:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
   reef serve --provider openai

With `Ollama <https://ollama.com>`__, run ``reef serve --provider ollama``; it needs no key. ``reef serve`` stays
in the foreground: run the commands of this page in another terminal, with ``REEF_URL`` and ``REEF_TOKEN`` set.

``--provider openai`` sets ``inference.upstream-url``, and takes the key from ``REEF_UPSTREAM_API_KEY``. A deployment
file sets the same keys (`serve.yaml of the basic recipe <../../recipes/basic/examples/arithmetic/serve.yaml>`__). Each
scenario names its model when it is created, as below.
``inference.upstream-api`` says which API Reef speaks when it calls the model itself: ``openai`` (the default),
``responses`` or ``anthropic``. For a provider that answers several, set the list ``inference.upstream-apis``. The
default is then ``openai`` when the list has it, and else the first entry.

Then make the scenario, with the model that serves it. A scenario holds one workload: its records, its samples and
its versions. The model of a scenario does not change. So skip the first command when your deployment has ``demo``
already, as after `Use Reef <use-reef.rst>`__; for another model, use another name.

.. code:: bash

   curl -fsS "$REEF_URL/reef/scenarios" -H "Authorization: Bearer $REEF_TOKEN" \
     -H 'Content-Type: application/json' -d '{"name": "demo", "model": "gpt-4o-mini"}'
   curl -fsS "$REEF_URL/reef/scenarios/demo/inference/status" -H "Authorization: Bearer $REEF_TOKEN"

The first request prints the new scenario. Repeat the second request until ``state`` is ``ready``. When it is
``failed``, ``error`` says why. A scenario without a recipe stores its calls and reports, and trains nothing.

Any OpenAI-compatible client
----------------------------

Use this way when your agent already calls the OpenAI or the Anthropic API. You change only the client's settings,
not its code.

The model call
~~~~~~~~~~~~~~

Point the client at Reef with four settings:

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
     - Notes
   * - Base URL
     - ``$REEF_URL/v1``
     - A client that adds ``/v1`` itself, such as an Anthropic client, takes ``$REEF_URL``
   * - API key
     - The Reef token
     - Reef reads ``Authorization: Bearer <token>``, else ``x-api-key``
   * - Header ``x-reef-scenario``
     - The scenario, such as ``demo``
     - A client that cannot send a header puts the scenario in the base URL instead:
       ``$REEF_URL/reef/scenarios/<scenario>/v1``, or ``$REEF_URL/reef/scenarios/<scenario>`` when the client adds
       ``/v1`` itself
   * - ``model`` of each request
     - ``active``
     - The version that the scenario serves now. The ID of a served version selects that version

The body of each request is the body of the provider's API. Reef answers these routes:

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

This is one call:

.. code:: bash

   curl -sS -i "$REEF_URL/v1/chat/completions" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"model": "active", "messages": [{"role": "user", "content": "What is 2 + 2?"}]}'

You get back the provider's response, with two more headers: the version that answered, and the receipt. Keep the
receipt for the report:

.. code:: text

   x-reef-artifact-id: artifact:dda988c4d9fe435fb3cb4467c8ae67ee
   x-reef-agent-record-id: b6eaa1721368498aa363f062b38991c2

A stream has no receipt header: its receipt is ``reef.agent_record_id`` of an event at the end of the stream.

.. list-table::
   :header-rows: 1

   * - Status
     - Cause
     - What to do
   * - 400
     - No ``x-reef-scenario``, or a body that the model does not take
     - Read the message, and correct the request
   * - 401
     - A wrong token
     - Send a token of ``reef.tokens``
   * - 404
     - The scenario does not exist
     - Create it first
   * - 503
     - The model starts
     - Poll the inference status until ``state`` is ``ready``

Which APIs a model answers
~~~~~~~~~~~~~~~~~~~~~~~~~~

An engine that Reef runs, and Tinker, answer all three APIs. Reef sends a call that the engine does not take itself as
Chat Completions, and converts the answer back. Reef answers 400, and names the field, for a request that Chat
Completions cannot express: a tool that the provider runs, such as web search, a document block, or
``previous_response_id``. The engine does not enforce the grammar of a custom tool: the model reads it in the tool's
description. A reasoning effort that the deployment does not name, or that the model refuses, gives the default.
``/v1/messages/count_tokens`` is not converted.

Reef sends each call to an external provider unchanged, so the provider must answer the route. To convert the other
calls, list the APIs that the provider answers in ``inference.upstream-apis``, with ``openai`` among them.

The report
~~~~~~~~~~

When a run ends, send one report to ``POST /reef/report``, with the header ``x-reef-scenario``:

.. code:: bash

   curl -sS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"references": ["<receipt>"], "score": 1.0}'

.. list-table::
   :header-rows: 1

   * - Key of the body
     - Meaning
   * - ``references``
     - The run: a list with the receipt of its last call. Reef finds the earlier calls from the last one, because the
       last request holds the whole conversation
   * - The other keys, such as ``score``
     - What the scenario's recipe reads. The page of each `recipe <recipes.rst>`__ names them

You get back the ID of the stored report:

.. code:: json

   {"agent_record_id": "0c1f6f0e7d5b4a2e9a3b8c7d6e5f4a3b", "scenario": "demo", "request_type": "report"}

A recipe can say what a report must hold, in a JSON Schema (`The reports that a recipe takes
<recipes/recipe-manifest.rst#the-reports-that-a-recipe-takes>`__). While the recipe runs, Reef answers 400 for a report
that does not fit, with the name of the field. Without a schema, Reef stores every report, and the recipe's script
reads it.

To separate conversations with identical prompts, give each a distinct ``x-reef-session-key`` and repeat it
on every turn. If you know the parent, also send its receipt in ``x-reef-parent``. Reef prefers that call
when it belongs to the same session and its request is a prefix of the new request (`Headers <../reference/http-api.rst#headers>`__). With ``reef-client``, pass it in ``extra_headers``.

`The client contract <../developer-guide/production-interfaces.rst#the-client-contract-http>`__ lists every header and
field of the two calls.

reef-client (Python)
--------------------

Use this way for a Python program that you write yourself. ``reef-client`` is a Python package without dependencies.
Each method makes one of the HTTP calls above, and adds the token and the scenario header for you.

.. code:: bash

   pip install reef-client

You make one ``ReefClient`` with the address and the token:

.. list-table::
   :header-rows: 1

   * - Method
     - What it does
   * - ``inference_with_record(scenario, path, body)``
     - Sends a model call, and returns the response body and the receipt
   * - ``inference_stream(scenario, path, body)``
     - Sends a model call as a stream, and gives its events, then the whole response and the receipt
   * - ``report(scenario, body, references=[...])``
     - Sends a report
   * - ``post``, ``get``
     - Call any other route

This is the client of ``minimal``'s example
(`client.py <../../recipes/minimal/examples/client.py>`__):

.. code:: python

   def ask(question: str) -> tuple[str, str]:
       """One model call through Reef; return the answer and the call's receipt."""
       request = {
           "model": "active",
           "messages": [{"role": "user", "content": question}],
           "max_tokens": 64,
           "chat_template_kwargs": {"enable_thinking": False},
       }
       body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
       return body["choices"][0]["message"]["content"], receipt


   def report(receipt: str, score: float) -> None:
       """Report on the run that ends with the call ``receipt``: the score of your own check."""
       client.report(SCENARIO, {"score": score}, references=[receipt])

``chat_template_kwargs`` turns off thinking on Qwen3 models served by Reef or Tinker. Remove it for hosted providers
that do not accept it, such as OpenAI.

``ask`` keeps the receipt of each call, and ``report`` sends your check's score for the run that ends with it. An
answer with status 400 or more raises ``ReefClientError``, with its ``status``, its ``code`` or None, and its
``message``. `Use Reef <use-reef.rst>`__ runs this client through the whole loop.

For a stream, use ``inference_stream``, from reef-client 0.20.0, in a ``with`` block. Loop over what it returns for the
events: each is the JSON object that the route sends, as it arrives. After the loop, its ``completion`` is the response
that the same call returns without a stream, and its ``agent_record_id`` is the receipt for the report.

An event that says the stream failed raises ``ReefClientError`` in the loop. The ``with`` block closes the connection,
also when the loop ends early.

A coding agent
--------------

Use this way for Claude Code, Codex, OpenCode or pi, with a scenario that runs a harness recipe. One command
connects the agent. From then on, the agent sends its model calls through Reef and loads the harness that the
scenario serves.

You need three things:

- A deployment with a ``harness`` section, whose ``harness.adapter`` names the agent (the default is ``pi``). The
  ``--provider`` server of `How a client talks to Reef`_ has none, so ``connect`` answers that the scenario serves no
  files.
- A scenario that runs a harness recipe. The model behind Reef must answer the agent's API (`The adapters`_).
- A machine with Linux or macOS, Python 3.10 or later, and Node.js: ``connect`` installs a missing agent with npm.

`ReasoningBank <../../recipes/reasoning_bank/README.md>`__ gives the agent a memory that it builds from its own work,
with no scores from you. It has the deployment file and a recipe directory, whose rounds need Docker on the host of
Reef. The deployment file expects a model server at ``http://127.0.0.1:8000``. ``--provider openai`` puts Reef in
front of OpenAI instead, and ``--model`` names the model. In the first terminal, from the checkout root, with the
environment active:

.. code:: bash

   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token) REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
   reef serve -c recipes/reasoning_bank/examples/serve.yaml --provider openai \
     --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

The two flags are for Linux (`Run the example <../../recipes/minimal/README.md#run-the-example>`__ of ``minimal``
explains them): with Docker Desktop, leave them out. With them, other machines can reach Reef, so the first lines make
a random token, in a file that only you can read.

In a second terminal, from the checkout root, with the environment active, start the recipe on ``demo`` and
connect pi:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900 REEF_TOKEN=$(cat ~/.reef-token)
   reef recipe run demo recipes/reasoning_bank/recipe --model gpt-4o-mini --url "$REEF_URL"
   reef-client harness connect demo --reef "$REEF_URL"
   # Done. Open a new terminal and run pi.

On a machine without Reef, install the client first: ``pip install reef-client``.

``connect`` does three things:

- It installs the harness in ``~/.local/share/reef-client/harness/<scenario>/``, with the token in a file that only
  you can read.
- It registers the harness with the agent's own plugin command, so your own configuration of the agent stays.
- It puts a command with the agent's name first on ``PATH``.

Start the agent as before. Each session goes like this:

#. The session syncs: it sends the harness files that you changed, and installs the harness that the scenario serves
   now.
#. The agent sends its model calls to ``$REEF_URL/reef/scenarios/<scenario>/v1/...``.
#. When the agent exits, the session sends the harness files that it changed, such as a new skill.

The harness is a tree of files of four kinds:

.. list-table::
   :header-rows: 1

   * - Kind
     - What it is
   * - Rules
     - The instructions that the agent reads at the start of every session
   * - Skills
     - Agent Skills, which the agent loads when their description fits the task
   * - Commands
     - Prompt templates that a person runs as ``/name``
   * - Extensions
     - Code that the agent loads in its process

Report on a session
~~~~~~~~~~~~~~~~~~~

A coding agent does not show its receipts. To report on a session, reference the last call that the scenario
recorded, right after the session and while no other client uses the scenario (this needs ``jq``):

.. code:: bash

   RECORDS="$REEF_URL/reef/scenarios/demo/records?request_type=inference&limit=100"
   AFTER=0
   while [ "$AFTER" != null ]; do
     PAGE=$(curl -fsS -H "Authorization: Bearer $REEF_TOKEN" "$RECORDS&after_sequence=$AFTER")
     AFTER=$(jq '.next_after_sequence' <<< "$PAGE")
   done
   # jq -e fails when the scenario recorded no call, and then no report is sent.
   LAST=$(jq -er '.records[-1].agent_record_id' <<< "$PAGE") && curl -fsS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d "{\"references\": [\"$LAST\"], \"score\": 0}"

`Evolve a harness <evolve-your-harness.rst>`__ explains a recipe that improves a harness.

The harness commands
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Command
     - What it does
   * - ``reef-client harness connect [SCENARIO] [--reef URL] [--harness-url URL]``
     - Installs the harness and connects the agent. ``--reef`` defaults to ``$REEF_URL``. In a split deployment,
       ``--harness-url`` points at the harness service. It defaults to ``$REEF_HARNESS_URL``, else to the Reef URL
   * - ``reef-client harness sync [SCENARIO] [--discard]``
     - Sends your changed files, and installs the served version. ``--discard`` drops the changed files
   * - ``reef-client harness status [SCENARIO]``
     - Shows the installed and the served version, and the changes not sent
   * - ``reef-client harness disconnect [SCENARIO] [--discard]``
     - Removes the install, the plugin and the command. ``--discard`` drops the changed files

Each command also takes ``--dir``, the install directory. ``connect`` asks for the scenario when Reef has several. For
the other commands, ``SCENARIO`` is optional when one scenario is installed.

To change the harness yourself, edit a file of the install and run ``sync``. Reef merges rules, skills and commands by
line, and code by file. Sync refuses a conflict: fix the file, or run ``sync --discard``. While a training step runs,
Reef refuses the files until the next sync.

On a scenario without a harness recipe, ``connect`` answers that the scenario serves no files. Set the agent's
provider settings as for `any OpenAI-compatible client <#the-model-call>`__ instead: Reef records the calls and gives
no harness.

The adapters
~~~~~~~~~~~~

An adapter describes one agent to Reef: where the agent reads each file, how to run it, and how to point it at the
model. ``harness.adapter`` of the deployment file names one, and ``GET /reef/harness/adapters`` lists those that a
deployment can load.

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

The provider API is the API that the agent speaks. With a hosted model, set ``inference.upstream-api`` to it, such as
``anthropic`` for ``claude`` and ``responses`` for ``codex``. Reef also runs every adapter for the evaluations of a
harness recipe, with the pinned version of the agent unless ``harness.binary`` names a binary. Most adapters take
rules, skills, commands and extensions. ``codex`` takes skills and commands only, ``native`` takes rules, skills and
the code of its loop, and ``python`` takes the modules of the program.

Write an adapter
----------------

Write an adapter to connect another coding agent. An adapter is one file, ``adapter.yaml``, which Reef loads as an
``AdapterDescriptor`` (`descriptor.py <../../reef/harness/adapters/descriptor.py>`__). The same file serves three
places: an evaluation run in Reef, a Harbor task in its container, and a person's machine.

.. figure:: ../assets/harness-adapter-modes-light.svg
   :alt: One adapter.yaml, three ways an agent runs. Reef renders the harness tree with the adapter. In an evaluation run in Reef, the agent runs one task in a root that holds only the rendered tree. In a Harbor task, Reef installs the agent in the task's container and the task's tests give the score. On a person's machine, the agent's own command installs the tree as a plugin, and changed files go back to the tree.
   :width: 100%

The smallest built-in adapter is ``python`` (`adapter.yaml <../../reef/harness/adapters/python/adapter.yaml>`__):

.. code:: yaml

   name: python
   binary: uv
   # uv from PyPI at the pinned version. Reef uploads the same version into a task's container.
   install:
     kind: uv
     package: uv
     version: "0.13.4"
     binary_path: "venv/bin/uv"
   # What Reef may evolve: the program's modules.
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

These are the main keys. The loader refuses a key that it does not know:

.. list-table::
   :header-rows: 1

   * - Key
     - What it says
   * - ``evolve``
     - Which kinds of file Reef may change, and where the agent reads each one
   * - ``run.task``
     - How to run one task headless. ``{task}`` is the text of the task, and ``{root}`` the directory of the run. The
       optional ``resume_argv`` gives the arguments of a run that continues the agent's last session in the same
       directory. The optional ``container_argv`` and ``container_env`` give the arguments and the added variables of a
       run in a task's container, for an agent whose own sandbox does not work there
   * - ``model``
     - For each provider API, how to point the agent at the model, with ``{base_url}``, ``{api_key}`` and ``{model}``
   * - ``sessions``
     - Where the agent writes its session log, and which reader parses it
   * - ``config``
     - The agent's config files and their defaults. It needs at least the target ``primary``
   * - ``install``, optional
     - The pinned version of the agent, and ``binary_path``, where its binary is below the install prefix
   * - ``dirs``, optional
     - Moves the agent's directories into the run
   * - ``run.layer``, optional
     - What ``harness connect`` needs on a person's machine

In ``python``, Reef may change only the program's modules. The model reaches the program through
``program/model.json``, which Reef writes at each run. Each config file is the ``defaults``, then the tree's
``config/<target>.json``, then the ``model`` binding; Reef writes it as TOML, YAML, ``.env`` or JSON, by the suffix of
the path.

Reef refuses to start with an ``install`` section that does not pin the agent. ``version``, the ``ref`` of a ``git``
install, and the version of each entry of ``packages`` need a digit, so ``latest``, ``main`` and ``HEAD`` are refused.
``binary_path`` must be a relative path without ``..``. The check cannot tell that a name with a digit moves: the owner
of a repository can move a tag, and ``release-1`` can be a branch. For ``ref``, use a release tag that its owner does
not move; Reef clones with ``git clone --branch``, which does not take a commit SHA. For an npm version, write all of
its parts, because npm reads ``1`` as a range.

The kind of file in ``evolve`` fixes its path in the tree and how Reef merges a person's change
(`parts.py <../../reef/harness/adapters/parts.py>`__). ``rules``, ``skill``, ``command`` and ``memory`` merge by line.
``extension``, ``program`` and the ``native_*`` kinds merge by file. Keep the model endpoint and its key out of the
tree, and name in ``config.<target>.checks`` each config key that selects a model, so that a tree cannot point the
agent elsewhere. A rule that the file cannot state goes in a ``renderer`` class
(`claude/render.py <../../reef/harness/adapters/claude/render.py>`__). Put ``{token}`` only in ``run.layer.env``,
because other processes can read a command line.

To use the adapter, ship ``adapter.yaml`` as package data, and register an entry point of the group
``reef.harness_adapters`` that names an ``AdapterDescriptor``, or a function without arguments that returns one
(`reef_terminus <../../recipes/meta_harness/examples/terminus/reef_terminus/__init__.py>`__):

.. code:: toml

   [project.entry-points."reef.harness_adapters"]
   terminus = "reef_terminus:descriptor"

The deployment then selects ``harness.adapter: terminus``, and Reef refuses to start with a name that it cannot load.
Test the adapter as the built-in ones are tested, with ``python -m pytest tests/harness -q``:
`test_harness_adapter_contract.py <../../tests/harness/test_harness_adapter_contract.py>`__ holds the checks that every
adapter meets. The docstring of `descriptor.py <../../reef/harness/adapters/descriptor.py>`__ describes every key, and
`Harness adapter <../developer-guide/production-interfaces.rst#harness-adapter>`__ says when Reef reads each one.

Limits
------

- A service token opens every route except the round routes. Give an agent a client token, which opens one scenario
  (`Give a client a token <production.rst#give-a-client-a-token>`__). ``reef-client harness connect`` still needs the
  service token. For per-user permissions, put a gateway in front of Reef.
- Reef serves HTTP. Put a proxy that ends TLS in front of it.
- A stream that fails after its first event gives no receipt, so its run cannot be reported.
- In a split deployment, the model calls go to the inference service and the reports to control
  (`Run Reef in production <production.rst#route-the-requests>`__).
- ``reef-client harness`` runs on Linux and macOS, installs agents only with npm, and edits the startup file of zsh,
  bash and fish only. One agent's command runs one scenario: a second ``connect`` replaces the first.
- OpenCode has no command that removes a plugin. After ``disconnect`` its entry stays, and OpenCode skips the path.
- ``harness.adapter`` takes a name, not a class reference: an adapter of your own needs an installed package.
