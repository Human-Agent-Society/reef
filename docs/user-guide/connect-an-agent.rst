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

Each section answers the same questions in the same order: when you use it, what you send, what you get back, and the
code.

How a client talks to Reef
--------------------------

Every way to connect does the same two things. First, the harness sends each model call to Reef instead of to the
provider. Reef forwards the call to the model, stores the call as a record, and returns the answer with the record's
ID. That ID is the **receipt**. Second, when a run ends, the harness sends a **report**: your feedback on the run, such
as a score. The report names the run by a receipt. The scenario's recipe learns from the reports and the calls that
they name.

A coding agent adds one more thing: a **harness**, the files that the agent loads, such as its rules and skills. A
harness recipe changes those files from your reports, and the agent loads the new files at its next session.

Before you start, you need a Reef that runs, its address and a token. The examples use these variables and the
scenario ``demo``:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   export REEF_TOKEN=reef-local

Any deployment works, such as the one of `Use Reef <use-reef.rst>`__. Without one, put Reef in front of a hosted
model, as the `Quickstart <../getting-started/quickstart.rst>`__ does. This needs `Reef installed
<../getting-started/installation.rst#install-reef-on-a-laptop>`__, and no GPU and no recipe. In its own terminal, with
the environment active:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
   reef serve --provider openai

With `Ollama <https://ollama.com>`__, run ``reef serve --provider ollama``; it needs no key. ``reef serve`` stays
in the foreground: run the commands of this page in another terminal, with ``REEF_URL`` and ``REEF_TOKEN`` set.

``--provider openai`` sets ``inference.upstream-url``, and takes the key from ``REEF_UPSTREAM_API_KEY``. A deployment
file sets the same keys (`recipes/basic/external-provider.yaml <../../recipes/basic/external-provider.yaml>`__). Each
scenario names its model when it is created (`The model <recipes/recipe-file.rst#the-model>`__).
``inference.upstream-api`` says which API Reef speaks when it calls the model itself: ``openai`` (the default),
``responses`` or ``anthropic``.

Then make the scenario, with the model that serves it. A scenario holds one workload: its records, its samples and
its versions.

.. code:: bash

   curl -fsS "$REEF_URL/reef/scenarios" -H "Authorization: Bearer $REEF_TOKEN" \
     -H 'Content-Type: application/json' -d '{"name": "demo", "model": "gpt-4o-mini"}'
   curl -fsS "$REEF_URL/reef/scenarios/demo/inference/status" -H "Authorization: Bearer $REEF_TOKEN"

Repeat the second request until ``state`` is ``ready``. When it is ``failed``, ``error`` says why. A scenario that
mounts no recipe stores its calls and reports, and trains nothing.

Any OpenAI-compatible client
----------------------------

Use this way when your agent already calls the OpenAI or the Anthropic API. You change only the client's settings,
not its code.

The model call
~~~~~~~~~~~~~~

Point the client at Reef with four settings:

- The base URL is ``$REEF_URL/v1``. A client that adds ``/v1`` itself, such as an Anthropic client, takes
  ``$REEF_URL``.
- The API key is the Reef token. Reef reads ``Authorization: Bearer <token>``, else ``x-api-key``.
- The header ``x-reef-scenario`` names the scenario. A client that cannot send a header puts the scenario in the base
  URL instead: ``$REEF_URL/reef/scenarios/<scenario>/v1``.
- The ``model`` of each request is ``active``: the version that the scenario serves now. The ID of a served version
  selects that version.

The body of each request is the body of the provider's API. Reef answers ``POST /v1/chat/completions`` (OpenAI Chat
Completions), ``POST /v1/responses`` (OpenAI Responses), and ``POST /v1/messages`` and
``POST /v1/messages/count_tokens`` (Anthropic Messages).

An engine that Reef runs, and Tinker, answer all three APIs. Reef sends a call that the engine does not take itself as
Chat Completions, and converts the answer back. Reef answers 400, and names the field, for a request that Chat
Completions cannot express: a tool that the provider runs, such as web search, a document block, or
``previous_response_id``. The engine does not enforce the grammar of a custom tool: the model reads it in the tool's
description. A reasoning effort that the deployment does not name, or that the model refuses, gives the default.
``/v1/messages/count_tokens`` is not converted.

Reef sends each call to an external provider unchanged, so the provider must answer the route. To convert the other
calls, list the APIs that the provider answers in ``inference.upstream-apis``, with ``openai`` among them.

You get back the provider's response, with two more headers. ``x-reef-agent-record-id`` is the receipt, and
``x-reef-artifact-id`` is the version that answered. A stream has no such header: its receipt is
``reef.agent_record_id`` of an event at the end of the stream.

.. code:: bash

   curl -sS -i "$REEF_URL/v1/chat/completions" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"model": "active", "messages": [{"role": "user", "content": "What is 2 + 2?"}]}'

Reef answers 400 for a missing ``x-reef-scenario`` or a body that the model does not take, 401 for a wrong token, 404
for a scenario that does not exist, and 503 while the model starts.

The report
~~~~~~~~~~

When a run ends, send one report to ``POST /reef/report``, with the header ``x-reef-scenario``. The body names the run
in ``references``: the receipt of the run's last call. Reef finds the earlier calls of the run from the last one,
because the last request holds the whole conversation. When your client knows which call a call follows, it can say
so: send the earlier call's receipt in the header ``x-reef-parent`` of the later call. Reef then links the two
exactly, instead of choosing among calls with the same messages (`Headers <../reference/http-api.rst#headers>`__).
With ``reef-client``, pass it in ``extra_headers``. The other keys are what the scenario's recipe reads, such as
``score``. A recipe's report class declares its keys (`Write a recipe
<../developer-guide/write-a-recipe.rst#the-report>`__).

You get back the ID of the stored report. A report that the recipe does not take gets 400, with the name of the field.

.. code:: bash

   curl -sS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"references": ["<receipt>"], "score": 1.0}'
   # {"agent_record_id": "83dda9e2...", "scenario": "demo", "request_type": "report"}

`The client contract <../developer-guide/production-interfaces.rst#the-client-contract-http>`__ lists every header and
field of the two calls.

reef-client (Python)
--------------------

Use this way for a Python program that you write yourself. ``reef-client`` is a Python package without dependencies.
Each method makes one of the HTTP calls above, and adds the token and the scenario header for you.

.. code:: bash

   pip install reef-client

You make one ``ReefClient`` with the address and the token. ``inference_with_record(scenario, path, body)`` sends a
model call and returns the response body and the receipt. ``report(scenario, body, references=[...])`` sends a report.
``post`` and ``get`` call any other route. This is the client of ``minimal``'s example
(`client.py <../../recipes/minimal/examples/client.py>`__):

.. code:: python

   def ask(question: str) -> tuple[str, str]:
       """One model call through Reef; return the answer and the call's receipt."""
       request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
       body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
       return body["choices"][0]["message"]["content"], receipt


   def report(receipt: str, score: float) -> None:
       """Report on the run that ends with the call ``receipt``: the score of your own check."""
       client.report(SCENARIO, {"score": score}, references=[receipt])

``ask`` keeps the receipt of each call, and ``report`` sends your check's score for the run that ends with it. An
answer with status 400 or more raises ``ReefClientError``, with its ``status`` and ``body``. ``ReefClient`` reads the
whole response, so use the provider's client for a stream. `Use Reef <use-reef.rst>`__ runs this client through the
whole loop.

A coding agent
--------------

Use this way for Claude Code, Codex, OpenCode or pi, with a scenario that runs a harness recipe. One command
connects the agent. From then on, the agent sends its model calls through Reef and loads the harness that the
scenario serves.

You need three things:

- A deployment with a ``harness`` section, whose ``harness.adapter`` names the agent (the default is ``pi``). The
  ``--provider`` server of `How a client talks to Reef`_ has none, so ``connect`` answers that the scenario serves no
  files.
- A scenario that runs a harness recipe: it mounts a recipe file, or runs a recipe directory. The model behind Reef must answer the agent's API (`The adapters`_).
- A machine with Linux or macOS, Python 3.10 or later, and Node.js: ``connect`` installs a missing agent with npm.

`ReasoningBank <../../recipes/reasoning_bank/README.md>`__ gives the agent a memory that it builds from its own work, with
no scores from you. It has the deployment file and a recipe directory, whose rounds need Docker on the host of Reef.
The deployment file expects a model server at ``http://127.0.0.1:8000``. ``--provider openai`` puts Reef in front of
OpenAI instead, and ``--model`` names the model. In the first terminal,
from the checkout root, with the environment active:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
   reef serve -c recipes/reasoning_bank/examples/serve.yaml --provider openai

In a second terminal, from the checkout root, with the environment active, start the recipe on ``demo`` and
connect pi:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900 REEF_TOKEN=reef-local
   reef recipe run demo recipes/reasoning_bank/recipe --model gpt-4o-mini --url "$REEF_URL"
   reef-client harness connect demo --reef "$REEF_URL"
   # Done. Open a new terminal and run pi.

On a machine without Reef, install the client first: ``pip install reef-client``.

``connect`` installs the harness in ``~/.local/share/reef-client/harness/<scenario>/``, with the token in a file that
only you can read. It registers the harness with the agent's own plugin command, so your own configuration of the
agent stays. It also puts a command with the agent's name first on ``PATH``. Start the agent as before. Each session
syncs first: it sends the harness files that you changed, and installs the harness that the scenario serves now. Then
the agent sends its model calls to ``$REEF_URL/reef/scenarios/<scenario>/v1/...``. When the agent exits, the session
sends the harness files that it changed, such as a new skill.

The harness is a tree of files of four kinds. Rules are the instructions that the agent reads at the start of every
session. Skills are Agent Skills, which it loads when their description fits the task. Commands are prompt templates
that a person runs as ``/name``. Extensions are code that it loads in its process.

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

To change the harness yourself, edit a file of the install and run ``reef-client harness sync``. Reef merges rules,
skills and commands by line, and code by file. Sync refuses a conflict: fix the file, or run ``sync --discard``. While
a training step runs, Reef refuses the files until the next sync. The other commands are ``harness status`` (the
installed and the served version, and the changes not sent) and ``harness disconnect`` (removes the install, the
plugin and the command). The scenario argument is optional when one scenario is installed.

On a scenario without a harness recipe, ``connect`` answers that the scenario serves no files. Set the agent's
provider settings as for `any OpenAI-compatible client <#the-model-call>`__ instead: Reef records the calls and gives
no harness. In a split deployment, ``--harness-url`` points at the harness service. `Evolve a harness
<evolve-your-harness.rst>`__ trains the harness from these reports.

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

The file answers four questions about the agent. ``evolve`` says which kinds of file Reef may change, and where the
agent reads each one. ``run.task`` says how to run one task headless: ``{task}`` is the text of the task, and
``{root}`` the directory of the run. Its optional ``resume_argv`` gives the arguments of a run that continues the
agent's last session in the same directory. ``model`` says, for each provider API, how to point the agent at the model, with
``{base_url}``, ``{api_key}`` and ``{model}``. ``sessions`` says where the agent writes its session log and which
reader parses it. ``config`` holds the agent's config files and their defaults, and needs at least the target
``primary``. The rest is optional: ``install`` pins the agent's version, ``dirs`` moves the agent's directories into
the run, and ``run.layer`` is what ``harness connect`` needs on a person's machine. The loader refuses a key that it does not know.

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

Reef may change only the program's modules, and each change waits for a person because it is code. The model reaches
the program through ``program/model.json``, which Reef writes at each run. Each config file is the ``defaults``, then
the tree's ``config/<target>.json``, then the ``model`` binding; Reef writes it as TOML, YAML, ``.env`` or JSON, by
the suffix of the path.

The kind of file in ``evolve`` fixes its path in the tree and how Reef merges a person's change
(`parts.py <../../reef/harness/adapters/parts.py>`__). ``rules``, ``skill``, ``command`` and ``memory`` merge by line.
``extension``, ``program`` and the ``native_*`` kinds merge by file. Keep the model endpoint and its key out of the
tree, and name in ``config.<target>.checks`` each config key that selects a model, so that a tree cannot point the
agent elsewhere. A rule that the file cannot state goes in a ``renderer`` class
(`claude/render.py <../../reef/harness/adapters/claude/render.py>`__). Put ``{token}`` only in ``run.layer.env``,
because other processes can read a command line.

To use the adapter, ship ``adapter.yaml`` as package data, and register an entry point of the group
``reef.harness_adapters`` that names an ``AdapterDescriptor``, or a function without arguments that returns one
(`reef_terminus <../../recipes/meta_harness/terminus/reef_terminus/__init__.py>`__):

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

- Every token opens every route. For per-user permissions, put a gateway in front of Reef.
- Reef serves HTTP. Put a proxy that ends TLS in front of it.
- A stream that fails after its first event gives no receipt, so its run cannot be reported.
- In a split deployment, the model calls go to the inference service and the reports to control
  (`Run Reef in production <production.rst>`__).
- ``reef-client harness`` runs on Linux and macOS, installs agents only with npm, and edits the startup file of zsh,
  bash and fish only. One agent's command runs one scenario: a second ``connect`` replaces the first.
- OpenCode has no command that removes a plugin. After ``disconnect`` its entry stays, and OpenCode skips the path.
- ``harness.adapter`` takes a name, not a class reference: an adapter of your own needs an installed package.
