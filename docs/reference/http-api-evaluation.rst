HTTP API: evaluation
====================

An evaluation runs Harbor tasks and scores the results. A **rollout** is one run of one task in a sandbox. What the
scenario serves does not change while an evaluation runs. When it ends, the `activation rule
<http-api-scenarios.rst#activation-rules>`__ of the scenario can activate the evaluated artifact.

The headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__. Reads send ``Cache-Control:
no-store``.

What an evaluation runs
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 36 42

   * - You evaluate
     - Send
     - It needs
   * - A model artifact
     - ``artifact_id`` and ``harness``
     - A runtime with ``serves_any_artifact``, such as Tinker, and a scenario without a harness.
   * - A harness artifact
     - ``artifact_id`` and ``"model": "active"``
     - Any runtime that serves the scenario. The adapter installs with npm, uv or git and speaks the runtime's dialect.
   * - The served model
     - ``harness`` and ``"model": "active"``
     - Any runtime that serves the scenario. It never activates an artifact.
   * - The tasks themselves
     - ``harness`` ``{"name": "oracle"}`` or ``{"name": "nop"}``
     - Nothing: it works on every scenario.

``oracle`` runs the solution of each task, and ``nop`` does nothing. A sound task scores 1 with ``oracle`` and 0 with
``nop``.

The model calls of an evaluation are record items of the owner. They never train and outlive record retention.

Before you evaluate the served model or the tasks, upgrade every evaluation worker: an older worker refuses the
rollouts.

**The served model must be loaded.** An evaluation with ``"model": "active"`` runs on the version that is active, or not
at all:

- After an activation or a change of the serving config, inference can take some time to load the model. Until then,
  Reef refuses the evaluation with 409 ``model_not_ready``. Send the same request again later.
- When the start of the version failed, the message has the ``error`` of the startup status. Reef starts it again by
  itself, or a person activates another version.
- An artifact that loads beside the active one in a traffic split refuses nothing. Neither does another harness on the
  same model.
- An automatic evaluation waits by itself. When control stops during that wait, the evaluation does not start, and
  control logs the artifact. Start its evaluation by hand.

**The model must stay served.** The evaluation keeps the route of the model that it started with. When the scenario no
longer serves that model, or serves it at another route, each rollout that starts from then on fails. A rollout that
runs goes on for as long as the model answers.

Start an evaluation
-------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations``

   **Served by:** `control <services.rst#control>`__

Starts an evaluation and returns at once. `Read an evaluation`_ gives its state and scores.

**Request:** JSON body. The table above says which of the first four fields you send:

.. container:: config

   ``artifact_id`` : string
       An artifact of the scenario.

   ``component`` : string
       The component of the artifact. Required when more than one component has an artifact kind.

   ``harness`` : object
       The agent (`Harnesses`_). Required, except for a harness artifact.

   ``model`` : string
       ``active``: the model that the scenario serves now. The stored request holds the name of that model.

   ``benchmark`` : string
       Run the tasks of this benchmark of the scenario's owner, in place of the eval tasks: also tasks that the scenario
       trains on or does not use. Such an evaluation never activates the artifact, and it always pins the task files
       that it accepted. Not with ``collection``, and not in the scenario's ``artifact_evaluation`` setting.

   ``collection`` : string
       Run the eval tasks of a `collection <http-api-data-items.rst#collections>`__ of the owner. A task in two of its
       benchmarks runs once. Not with ``task_names``.

   ``expected_collection_revision`` : string
       Pass the ``collection_revision`` from ``GET /reef/namespaces/{owner}/collections/{name}?revision=true``
       with ``collection``. At admission, Reef checks the complete expansion from the same snapshot it uses
       for selection. The eval split must contain every member before sampling. Empty benchmarks count toward
       the revision and have no score. Without this field, Reef can evaluate a held subset.

       A matching ``start_id`` replay returns the accepted sample and groups even if the collection has since
       changed. To bind file contents as well as membership, also supply ``expected_inputs_digest``.

   ``task_names`` : list : all
       Distinct eval tasks, or with ``benchmark``, tasks of that benchmark.

   ``num_samples`` : integer or null : all
       Run at most this many of the tasks, ranked by the SHA-256 of ``<name>`` or ``<sample_seed>:<name>``. With
       ``benchmark`` averaging, the sample first covers every benchmark. The stored ``task_names`` keep the selection.

   ``sample_seed`` : integer or null : none
       Changes the rank of the tasks.

   ``rollouts_per_task`` : integer : 1
       The rollouts of each task.

   ``max_concurrent_rollouts`` : integer or null : no limit
       The most rollouts at once. ``evaluation.max-sandboxes`` also limits each process.

   ``max_failed_fraction`` : number or null : no limit
       Above 0 and below 1. The evaluation stops when a larger share of its rollouts fails. Reef checks it once 10
       rollouts ended, or all of a smaller evaluation.

   ``stop_when_decided`` : boolean : false
       With the ``evaluated`` activation rule: stop as soon as the rollouts that are left cannot reach
       ``min_scored_share``, or cannot give a mean score because every rollout of one benchmark of a collection with
       ``average`` ``benchmark`` ended with no score. A resume turns this off for the evaluation.

   ``log_probs`` : boolean : false
       Ask every agent call for token IDs and log probabilities: ``logprobs`` and ``return_token_ids``, also
       ``return_prompt_token_ids`` on Chat Completions, and ``message.output_text.logprobs`` on Responses. The stored
       calls and the ATIF metrics keep them. The provider must support them; Anthropic refuses these fields. SGLang's
       own OpenAI server refuses to stream token IDs, so Reef asks it for whole answers and makes the agent's streams
       from them.

   ``sandbox`` : string or null : ``sandbox.tasks.provider``
       The sandbox provider of the tasks, a Harbor environment such as ``e2b``. The old name ``environment`` gets 400.

   ``serving_config`` : object : the saved settings
       Serving fields of the loaded component for this evaluation. A field replaces the saved one of the same name. The
       runtime checks the values before any work starts. Each rollout and retry uses the settings that control accepted,
       also when the scenario stops serving or its settings change. The saved settings and the live routes stay.

   ``expected_inputs_digest`` : string
       Require the eligible task files and collection to match this lowercase SHA-256 hex digest before sampling.
       A match pins the files through execution, retries and resumes, even with ``evaluation.pin_task_files`` off.
       An identical keyed replay returns the original evaluation without checking today's files.

       Hash the ASCII bytes of compact JSON ``[tasks, group]``. Each task is ``[name, digest]`` from the eval split
       or named benchmark. Include each eligible name once, sorted by name. For a collection, ``group`` is
       ``[name, average, benchmarks]``. Preserve the expanded benchmark order, with each benchmark represented
       by ``[name, sorted_task_names]``. Omit empty benchmarks. Otherwise use ``null`` for ``group``. For example,
       in Python, with a dictionary of task names to file digests and no collection:

       .. code:: python

          import hashlib
          import json

          manifest = json.dumps([sorted(tasks.items()), None], ensure_ascii=True, separators=(",", ":"))
          expected_inputs_digest = hashlib.sha256(manifest.encode()).hexdigest()

   ``start_id`` : string
       An idempotency key of at most 256 characters. The same body returns the same evaluation, also after a restart.
       IDs that start with ``recipe:`` are reserved for recipes. The ``labels`` are part of the body. After a lost
       response, `Find an evaluation by its start ID`_ gives the evaluation without starting one.

   ``labels`` : object : {}
       Your own names and values, such as ``{"title": "Nightly math", "team": "evals"}``. At most 16. A name has 1 to 64
       lowercase letters, digits, ``_``, ``.`` or ``-``, with a letter or a digit first. A value is one line of 1 to 256
       characters, not all spaces and without a control character such as a tab. Reef returns the labels and does not
       read them. It does not check that they are true, so do not use a label to decide who may do something. They
       cannot change after the start.

``supersede_older`` is a field of automatic evaluations only (``artifact_evaluation`` of `POST .../update
<http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__). Here, Reef refuses it with 400.

An evaluation without an artifact takes no ``component``, ``serving_config`` or ``stop_when_decided``. With ``oracle``
or ``nop``, it takes no ``log_probs`` either.

**Response:** 202 with the evaluation:

.. container:: config

   ``evaluation_id`` : string
       Its ID, 32 hex digits.

   ``state`` : string
       ``queued``, ``running``, ``finished`` or ``failed``. A repeated ``start_id`` gives the current state.

   ``request`` : object
       The request with its defaults and its selected tasks. Without an artifact, ``artifact_id`` and ``component`` are
       null. ``benchmark`` and ``stop_when_decided`` are present only when the request set them.

   ``created_at``, ``finished_at`` : number or null
       Unix seconds.

   ``policy_evaluation`` : object or null
       ``{harness, model, scores}`` once it finished. ``model`` is null for ``oracle`` and ``nop``.

   ``mean_score`` : number or null
       The mean of the scored rollouts. A missing score does not count as 0. With ``benchmark`` averaging, the mean of
       the benchmark means, null until every benchmark has a score.

   ``benchmark_scores`` : list
       With a collection, each ``{benchmark, task_count, mean_score}``.

   ``error`` : string or null
       Why it failed. The text is for people and can change.

   ``stop_reason`` : string or null
       Why Reef stopped it: ``cancelled``, ``failure_stop`` (too many failed rollouts, or a ``stop_run``
       `failure cause <#failure-causes>`__), ``decided_stop`` (``stop_when_decided``), ``service_stopped`` or
       ``rollouts_lost``. Null for any other failure, and for an evaluation that did not fail.

   ``recipe_call`` : object or null
       ``{trainer, call_id}`` when a script of a recipe round started it; null for a client and for an automatic
       evaluation. ``trainer`` is ``round/<component>``, and ``call_id`` the ID of the call. A client cannot set it.

   ``labels`` : object
       The labels of the request, or of the ``artifact_evaluation`` settings that started an automatic evaluation.
       ``{}`` without any.

**Errors:**

.. container:: errors

   400
       An unknown key or an invalid value. An unknown or empty selection of tasks, benchmark or collection. A harness
       that does not fit, a runtime that cannot serve the artifact, a model artifact in a scenario with a harness, or
       ``model`` in a scenario that serves no model.
   404
       An unknown scenario or artifact.
   409
       ``model_not_ready``: the active version has not loaded yet. Send the request again later. Or a known ``start_id``
       with another body: use a new ID. ``evaluation_inputs_changed`` means that the eligible inputs differ from
       ``expected_inputs_digest``. This includes a task that left the eval split and an empty or missing
       collection or benchmark. Review the change before making a new request.
       ``evaluation_collection_changed`` means the named collection disappeared or its revision changed.
       Prepare the collection again. For ``evaluation_collection_not_held``, add the missing tasks to the eval
       split and wait for synchronization.
   501
       ``start_id`` on a store without keyed starts (`Read evaluation capabilities`_), or
       ``not_implemented`` on a store without collection snapshots.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"artifact_id": "artifact-2", "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}'

   .. code:: json

      {"evaluation_id": "9f86d081884c4d659a2feaa0c55ad015", "state": "running",
       "request": {"artifact_id": "artifact-2", "component": "weights", "harness": {"name": "terminus-2"}, "model": null,
                   "task_names": ["sum-391"], "rollouts_per_task": 2, "sandbox": "docker", "max_concurrent_rollouts": null,
                   "max_failed_fraction": null, "collection": null, "log_probs": false},
       "created_at": 1767000000.0, "finished_at": null, "policy_evaluation": null, "mean_score": null,
       "benchmark_scores": [], "error": null, "stop_reason": null, "recipe_call": null, "labels": {}}

Harnesses
~~~~~~~~~

``harness`` takes one of these forms:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Form
     - What runs
   * - ``{"name": "terminus-2", "kwargs": {}}``
     - Harbor's terminal agent. ``kwargs`` is optional (`Options of terminus-2`_).
   * - ``{"name": "oracle"}``, ``{"name": "nop"}``
     - The check of the tasks, without a model.
   * - A Harbor agent configuration
     - An agent with a ``name`` or an ``import_path``. It can hold the placeholders ``{model}``, ``{base_url}`` and
       ``{api_key}``, and its variables in ``env``.
   * - ``{"item": "<id>"}``
     - A ``harness`` artifact item of the owner, with a source and an adapter (`Harness items`_).

An item harness cannot run in an automatic evaluation or activate an artifact.

Options of terminus-2
~~~~~~~~~~~~~~~~~~~~~

The ``kwargs`` of ``{"name": "terminus-2"}``, of an ``agent.json`` profile and of the ``evaluate`` action of a recipe
round take these keys and no others:

.. container:: config

   ``max_turns`` : integer
       The most turns of the agent, 1 to 1000.

   ``temperature`` : number
       The sampling temperature, 0 to 2. The runtime's own without it.

   ``max_reply_tokens`` : integer
       The most tokens of the reply to one model call, 1 to 131072: ``max_tokens`` of the call. The runtime's limit
       without it.

   ``enable_thinking`` : boolean
       Whether the model thinks before it replies. Each call then has ``chat_template_kwargs`` with
       ``enable_thinking``, also when the deployment sets another value. It works on Tinker, SGLang and vLLM for a model
       whose chat template has this switch. Another provider can refuse or ignore the field. Without this key, the
       deployment and the model decide.

   ``enable_summarize`` : boolean : true
       Whether the agent writes a summary of its history when its context is full, and goes on.

   ``score_full_context`` : boolean : false
       What happens when the context is full and ``enable_summarize`` is false. By default the run fails, and the
       rollout has no score. With true, the run ends, and the verifier scores what the agent left. It needs
       ``enable_summarize`` false (else 400).

An evaluation measures the policy of a training job only with the agent of the job. A Slime task job without an agent of
its own runs ``{"enable_summarize": false, "score_full_context": true}``. When the job also sets the thinking or the
length of a reply, set ``enable_thinking`` and ``max_reply_tokens`` to the same values.

Harness items
~~~~~~~~~~~~~

``{"item": "<id>"}`` runs a harness that the owner uploaded (`Upload records and artifacts
<http-api-data-upload.rst#upload-records-and-artifacts>`__). There are three kinds:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Kind
     - Metadata
     - Source
   * - Tree
     - ``adapter``: a harness adapter, such as ``pi``
     - The files of the harness tree
   * - Profile
     - ``adapter``: ``harbor``
     - ``agent.json`` (at most 16 KiB), and optionally ``reef-deps.json``
   * - Package
     - ``harbor_package``: an object
     - An application, as a directory or a ZIP (`Harbor packages`_)

**A tree** runs in the container of each task. Its adapter installs with npm, uv or git and fits the dialect of the
runtime. It must support the skills of the task and each MCP transport that the task uses. The harness object also
takes:

.. container:: config

   ``env`` : object : {}
       Shell variables of the agent, without ``${``. Three of them set limits:

       - ``REEF_CONTEXT_WINDOW`` and ``REEF_MAX_OUTPUT_TOKENS``: tokens;
       - ``REEF_AGENT_TIMEOUT_SECONDS``: the longest time of the agent, a positive number of seconds.

       ``REEF_AGENT_TIMEOUT_MULTIPLIER``, a positive number, scales the agent time of each task
       (``[agent].timeout_sec``). The longest time then applies to the result.

   ``config`` : object : {}
       A config target to an object that merges into ``config/<target>.json``, except for the keys that bind the model.

For example, pi supports task skills and MCP tools over stdio, SSE and Streamable HTTP. It names a tool
``mcp__<server>__<tool>``:

- Characters outside ``A-Z``, ``a-z``, ``0-9``, ``_`` and ``-`` become underscores.
- When it replaces a character, the separator is ambiguous or the name has more than 64 characters, the prefix is
  ``mcp_h__``. The name then keeps at most 51 characters, and gets an underscore and a 12-digit hexadecimal hash of the
  name pair.

Reef refuses a task whose MCP server needs custom HTTP headers.

**A profile** configures a Harbor agent. ``agent.json`` holds a Harbor trial agent configuration, such as
``{"name": "terminus-2", "kwargs": {"max_turns": 8}}``. The only supported agent is ``terminus-2`` with the OpenAI API;
its ``kwargs`` are the `Options of terminus-2`_. Leave out ``env`` and ``config``. Reef supplies the model and the
endpoint, and stores the resolved agent in each rollout.

Command-line tools of a harness
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A harness item can ask for command-line tools with a ``reef-deps.json`` at the root of its source; in an archived
package, inside the ZIP:

.. code:: json

   {"deps": ["rg", "python3"]}

.. container:: config

   ``deps`` : list : required
       Distinct command names, for Linux x64 and arm64. A name is 1 to 64 characters of ``a-z``, ``0-9``, ``.``,
       ``-`` and ``_``, and starts with a letter or a digit.

       - ``rg``: ripgrep from ``@vscode/ripgrep`` 1.18.0.
       - ``python3``: the standalone CPython 3.12 of ``python-build-standalone``. The agent gets it only when the image
         has no ``python3`` of version 3.7 or later, so an image keeps its own Python and packages.
       - Any other name is an operator dependency. Reef first checks that the command in the image answers
         ``--version``. Otherwise the worker needs a trusted Linux glibc archive for that CPU.

For an operator dependency, the operator keeps a read-only archive directory in ``REEF_DEP_ARCHIVES`` (default
``/opt/reef/archives``) with one ``index.json``:

.. code:: json

   {"nuclei": {"x64": "<sha256>", "arm64": "<sha256>"}}

The value is the lowercase SHA-256 digest of the archive of that command for that CPU, and the archive is
``<command>-<cpu>-<digest>.tar.gz`` in the same directory, where ``<cpu>`` is ``x64`` or ``arm64``. Each archive
contains ``runtime/bin/<command>`` and its libraries. The command must work through a symlink and answer
``--version`` with exit code 0. Only install archives from a trusted operator. Reef unpacks them as root in the
sandbox. A missing index entry, a missing or damaged archive, or a command that does not start fails setup before
the agent runs.

- The file has at most 4 KiB and no other key.
- The command is on the ``PATH`` of the agent. Services and verifiers keep their own ``PATH``.
- For rg and python3 the worker downloads the pinned build from ``registry.npmjs.org`` or ``github.com`` when its cache does not have it,
  checks the SHA-256, and uploads it through Harbor. The sandbox needs no network access for this step.
- A stdio MCP server of a task whose command is ``python3`` needs no entry here. When the image has no such Python, Reef
  starts the server with the standalone one, which stays off the ``PATH`` of the agent.
- An adapter can set ``deps: [rg]`` in ``adapter.yaml``. An artifact can add tools, but cannot remove those of the
  adapter. OpenCode includes ``rg`` by default.
- For an artifact with tools of its own, ``policy_evaluation.harness.plugin`` includes ``reef-deps.json``. The adapter
  never gets that file. A package also records the digest in ``release.json``.

For a package, also set ``metadata.harbor_package.deps_manifest`` to ``true`` at upload. Without it, the package can use
a file with that name as data. The worker checks the file against the pinned release at every attempt. A worker from
before this support refuses such an item, so upgrade the workers first.

Harbor packages
~~~~~~~~~~~~~~~

A package is an application that talks the Agent Client Protocol (ACP). Mark its item with ``metadata.harbor_package``
and send ``{"harness": {"item": "<id>"}}``. The source is a directory or one standard ZIP, which can have one enclosing
folder:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - What
     - Limit
   * - The ZIP
     - 64 MiB
   * - Its entries, with directories
     - 2000
   * - Its files
     - 1000
   * - The data of its files
     - 100 MiB

The source holds a Harbor v1 ``harbor-agent.json`` with a python-uv project, Python 3.12, ``pyproject.toml`` and
``uv.lock``. The application gets ``OPENAI_MODEL``, ``OPENAI_BASE_URL`` and a placeholder ``OPENAI_API_KEY``. It must
call the model with Chat Completions through this endpoint, so that Reef knows the calls of the candidate. Harbor runs
the ACP session and records its trajectory. A package cannot initialize runtimes.

**Services.** A package can have a ``compose.yaml`` at its root. A profile can then take the place of the ACP project.
The file declares only ``services``, 1 to 8 of them. Each service has:

- an image pinned by digest;
- optionally, a command as an array of literal strings;
- optionally, literal environment strings.

The name ``main`` is reserved for Harbor. Services run read-only as UID 65534 on the internal Docker network of the
trial. The agent waits for its services to become ready. The task must meet these rules:

- It has no Compose file of its own, unless the deployment allows task services (`Allow Harbor packages`_).
- It sets ``[verifier].environment_mode = "separate"``.
- Its image has Python 3.12 for ACP, or tmux and asciinema for Terminus.
- Its artifacts and the collection hooks of its verifier do not refer to the services of the application.

Allow Harbor packages
~~~~~~~~~~~~~~~~~~~~~

A deployment refuses packages in a sandbox provider that ``REEF_HARBOR_PACKAGE_SOURCES`` does not name. Set this
variable on control and on every worker. It is a JSON object from the provider to ``catalog`` or ``workspace``; the
default is ``{"docker":"catalog"}``. A value replaces the whole default. For example,
``{"docker":"catalog","e2b":"workspace","modal":"catalog"}`` allows three providers. Allow a provider only after you
tested its isolation, image access and network controls.

**Catalog: a person approves each release.** Mount a read-only ``REEF_HARBOR_RELEASES`` directory on control and on the
workers:

- Each approved release is a reviewed directory at ``<mount>/<sha256(owner)>/<directory_checksum without sha256:>``. Use
  the UTF-8 owner, and ``reef.artifact.files.directory_checksum`` of the package root.
- Never approve uploads automatically. Control and the workers both check the approval and the contents.
- Remove a release to refuse new attempts.
- Trees and profiles need no catalog.

**Workspace: every upload of the owner runs.** The configured source reader must implement
``open_harbor_package(uri, owner)``. It checks the workspace, the storage prefix and the size limits before it reads a
byte, and returns a bounded source or refuses the request. The built-in readers refuse it. Each worker needs the same
reader, and no copy of each upload.

**Both sources** need ``<mount>/runner/`` on the workers: Linux wheels for ``agent-client-protocol==0.12.1`` and its
dependencies, for the architecture of the tasks. The frozen sync of the project runs offline, so include the
dependencies in the package. Reef supplies its checked uv archive.

**What each attempt checks.** Control pins the digest of the release when it accepts the evaluation. Each attempt reads
the item in the workspace of the scenario's owner and checks the bytes against that digest. A deleted item, changed
bytes or a removed approval stop new attempts. An attempt pinned to one source cannot switch to another. Only the item
ID, the workspace and the digest are in the agent settings. The worker checks the approval before it opens the endpoint
of the candidate, and removes its private copy after the trial. A dedicated evaluation can reserve model capacity before
its rollouts start: a removed approval blocks the trial and its model calls, but not this earlier reservation.

**Task services.** A sandbox provider can allow a task with services beside a package with services, with a class method
``supports_harbor_task_services()`` that returns ``True``:

- It runs the checked overlay as the entire project of the agent, with the task image as ``main``. It never merges the
  raw file of the task a second time.
- The ``environment/docker-compose.yaml`` of the task meets the same rules as the services of a package. The names are
  distinct across both, with at most eight services in all.
- The separate verifier gets no services of the application.
- Leave this off until all workers support the combined project. A provider that supports Compose does not get it by
  itself.

**Rules of a provider.** Harbor loads the same environment class for the package checks and for the trials:

- An optional class method ``validate_harbor_package(*, compose: bool)`` can refuse a configuration with ``ValueError``.
- Reef passes the checked service file through Harbor's ``extra_docker_compose``, for the agent only. Harbor checks that
  the environment supports Compose, and clears this list for a separate verifier.
- An ACP application without services gets no network from its installation on. Docker keeps its internal network
  overlay also for such an agent. Another environment must run offline through Harbor's network policy.
- Reef's prepared E2B class takes only ACP applications without services. A deployment can supply a subclass that
  supports Compose.
- Modal uses dynamic network policies for an application without services. A Modal project with services needs a VM with
  an isolated network, and cannot ask for GPUs.
- Keep application services and host secrets out of grading.

Upgrade a deployment with packages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deploy the workers before you allow new packages. Before each upgrade or rollback:

#. Pause new evaluations, retries and resumes of packages, of both sources. Let start requests that run settle.
#. Let each affected evaluation finish on the current version, or cancel the whole evaluation. Control can queue waiting
   rollouts as running ones end.
#. Confirm that it ended, with no waiting, queued, running or retrying rollout.
#. Change control and the workers. Keep the pause until all of them run the target version.

**Upgrade.** New workers refuse duplicate keys in the Compose file of a package, and a task that collects from
application services, also with task services off. Look for both first. A retry or a resume keeps the original digest,
so leave such an evaluation stopped: correct the task or the package, upload or approve the new release, and start a new
evaluation. The completed scores stay in the original one.

**Rollback.** Older workers refuse a trial that combines task services with a package. After these evaluations end, turn
task services off before you replace a worker. Keep their starts, retries and resumes paused until the deployment
supports task services again.

**A workspace deployment.** First change its environment class to take Harbor's overlay files in place of the earlier
application keyword. Set the source map on every process. Then roll out the workers before you allow new packages.

Read evaluation capabilities
----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluation-capabilities``

   **Served by:** `control <services.rst#control>`__

Says what the deployment supports: ``start_id``, and on request the Harbor packages of its default sandbox provider.

**Request:** no body. Query parameter:

.. container:: config

   ``harbor_packages`` : 0 or 1 : 0
       1 adds ``harbor_packages`` to the response.

**Response:** 200:

.. container:: config

   ``automatic_inputs_digest`` : boolean
       Whether a scenario's ``artifact_evaluation`` accepts the same ``expected_inputs_digest`` as a direct start.

   ``expected_inputs_digest`` : boolean
       Whether `Start an evaluation`_ can require the caller's input digest.

   ``evaluation_start_id`` : boolean
       Whether `Start an evaluation`_ takes a ``start_id``.

   ``evaluation_start_lookup`` : boolean
       Whether `Find an evaluation by its start ID`_ works. An older service leaves it out, and answers that route
       with 404 for every ID.

   ``harbor_packages`` : object
       ``source`` is ``disabled``, ``catalog`` or ``workspace``. The booleans ``standalone``, ``services`` and
       ``task_services`` say whether the deployment takes an agent alone, application services, and a task with
       services. When the object is missing, the support is unknown.

**Errors:**

.. container:: errors

   400
       Another ``harbor_packages``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/evaluation-capabilities?harbor_packages=1" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"evaluation_start_id": true, "evaluation_start_lookup": true, "expected_inputs_digest": true,
       "automatic_inputs_digest": true,
       "harbor_packages": {"source": "catalog", "standalone": true, "services": true, "task_services": false}}

This read creates no sandbox, and cannot check the version or the capacity of a worker. Each attempt checks its
approval, files and verifier again.

Find an evaluation by its start ID
----------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluation-starts/{start_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Finds the evaluation that a ``start_id`` started, also when newer evaluations have pushed it out of the list. Use it
when the response of `Start an evaluation`_ was lost. It starts, queues and repairs nothing.

**Request:** no body. Percent-encode the ``start_id`` in the path. Many HTTP clients remove a path segment that is only
``.`` or ``..``, so do not use these two as IDs.

**Response:** 200:

.. container:: config

   ``start_id`` : string
       The ID of the request.

   ``evaluation_id`` : string
       The evaluation that it started.

   ``pending`` : boolean
       True while Reef has not yet settled the delivery of the start to its queue, for example after control stopped
       during the start. It does not say whether the evaluation runs: a pending one can run already, and one that is
       not pending can have failed before any work. `Read an evaluation`_ gives the state.

**Errors:**

.. container:: errors

   400
       A ``start_id`` that `Start an evaluation`_ refuses, such as one of more than 256 characters.
   404
       An unknown scenario, or a ``start_id`` that started nothing so far. This does not prove that a delayed request
       will never arrive. To be sure of one evaluation, send the start again with the same ``start_id`` and body.
   501
       A store without keyed starts (`Read evaluation capabilities`_).

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluation-starts/nightly%2F2026-01-05 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"start_id": "nightly/2026-01-05", "evaluation_id": "9f86d081884c4d659a2feaa0c55ad015", "pending": false}

Reef keeps a start ID as long as its scenario. The lookup does not compare the request, so it does not say whether your
body matches. Sending the start again does: another body gives 409.

List evaluations
----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the evaluations of a scenario, newest first, in pages.

**Request:** no body. Query parameters:

.. container:: config

   ``state`` : string
       Only the evaluations in this state: ``queued``, ``running``, ``finished`` or ``failed``.

   ``limit`` : integer : 50
       The most evaluations of a page, from 1.

   ``before`` : string
       The ``next`` of the previous page.

   ``summary`` : boolean : false
       ``true`` gives short rows.

**Response:** 200 with ``{"scenario": string, "evaluations": list, "next": string or null}``. ``next`` is the
``before`` of the next page, or null after the last evaluation. Each entry has the fields of `Read an evaluation`_,
without ``task_digests``. With ``summary=true``, an entry has these differences:

.. container:: config

   ``request`` : object
       Without ``task_names``, and its ``collection`` without ``benchmarks``.

   ``policy_evaluation`` : object or null
       Only ``harness``.

   ``start_id`` : string or null
       The ``start_id`` of the request.

   ``tasks_digest`` : string
       The SHA-256 of the sorted-key compact JSON of ``[task_names, collection name, collection benchmarks, collection
       average]``. Two evaluations with the same digest have the same tasks and averaging.

**Errors:**

.. container:: errors

   400
       A ``limit`` that is no positive integer, an unknown ``state``, or a ``before`` that no page returned.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations?summary=true&limit=10" \
        -H "Authorization: Bearer $REEF_TOKEN"

List the evaluations of an owner
--------------------------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/evaluations``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the evaluations of every scenario of the owner, newest first, in pages. The evaluations of a deleted scenario are
not listed.

**Request:** no body. Query parameters:

.. container:: config

   ``state`` : string
       Only the evaluations in this state, as in `List evaluations`_.

   ``limit`` : integer : 50
       The most evaluations of a page, from 1 to 200.

   ``before`` : string
       The ``next`` of the previous page.

**Response:** 200 with ``{"owner": string, "evaluations": list, "next": string or null}``. Each entry is the short row of
`List evaluations`_ with ``summary=true``, and has ``scenario``. ``next`` is the ``before`` of the next page, or null
after the last evaluation. A page can have fewer entries than ``limit`` before the last one, when an evaluation leaves
``state`` or its scenario is deleted during the read, so go on until ``next`` is null. To see the evaluations that
started since your first page, read that page again.

**Errors:**

.. container:: errors

   400
       A ``limit`` outside 1 to 200, an unknown ``state``, or a ``before`` that no page returned.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/acme/evaluations?state=running&limit=20" \
        -H "Authorization: Bearer $REEF_TOKEN"

Read an evaluation
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the state, the scores and the progress of one evaluation.

**Request:** no body. Query parameter:

.. container:: config

   ``score_levels`` : boolean : false
       ``true`` adds ``score_levels`` to ``progress``.

**Response:** 200 with the fields of `Start an evaluation`_ and ``progress`` (the table below). When the evaluation
pinned its task files, ``request.task_digests`` lists the file digest of each task, in the order of
``request.task_names``.

With ``evaluation.require-pinned-inputs``, a new evaluation always saves these versions. Older evaluations without
them stay readable and cancellable. A retry or resume gets 409. Workers refuse template and trial work with no
saved version. Start a new evaluation to run the current inputs. Before enabling this setting, finish or cancel
unversioned work and save policies with verified digests. Upgrade every reader of stored policies before writing
the new field. Use the same setting on control and all evaluation workers.

``progress`` is null when Reef keeps no rollouts of the evaluation. It stays after the queue deletes the rollouts:

.. container:: config

   ``total`` : integer
       All rollouts of the evaluation.

   ``ended`` : integer
       The rollouts that ended, without the cancelled ones.

   ``scored``, ``failed`` : integer
       The ended rollouts with and without a score.

   ``failed_by_cause`` : object or null
       The failed rollouts by `failure cause <#failure-causes>`__. The counts add up to ``failed``.

   ``scored_share`` : number or null
       ``scored`` divided by ``total``: the part of the evaluation that ``mean_score`` covers. Null when ``total`` is 0.

   ``ended_scored_share`` : number or null
       ``scored`` divided by ``ended``: the health of the work so far. Null when ``ended`` is 0.

   ``cancelled``, ``running`` : integer
       The cancelled rollouts, and those that a worker runs.

   ``trial_end_known`` : integer
       The scored rollouts whose result records how the trial ended.

   ``timed_out`` : integer
       Of these, the rollouts whose agent ran out of the time of the task.

   ``truncated`` : integer
       Of these, the rollouts with ``truncated_calls`` above 0.

   ``mean_score`` : number or null
       The mean score so far.

   ``eta_seconds`` : number or null
       How long the rest takes at the recent rate.

   ``benchmarks`` : list
       With a collection, each ``benchmark`` with the same counts.

   ``score_levels`` : object
       With ``score_levels=true``: the counts ``full`` (at least 1), ``part``, ``zero`` (at most 0), ``failed`` and
       ``pending``.

In progress that an older Reef kept, ``failed_by_cause`` is null, and ``trial_end_known``, ``timed_out`` and
``truncated`` are 0.

**Errors:**

.. container:: errors

   400
       Another ``score_levels``.
   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"evaluation_id": "9f86d081884c4d659a2feaa0c55ad015", "state": "running",
       "request": {"artifact_id": "artifact-2", "component": "weights", "harness": {"name": "terminus-2"}, "model": null,
                   "task_names": ["sum-391"], "rollouts_per_task": 2, "sandbox": "docker", "max_concurrent_rollouts": null,
                   "max_failed_fraction": null, "collection": null, "log_probs": false},
       "created_at": 1767000000.0, "finished_at": null, "policy_evaluation": null, "mean_score": null,
       "benchmark_scores": [], "error": null, "stop_reason": null, "recipe_call": null, "labels": {},
       "progress": {"total": 2, "ended": 1, "scored": 1, "failed": 0, "failed_by_cause": {}, "scored_share": 0.5,
                    "ended_scored_share": 1.0, "cancelled": 0, "running": 1, "trial_end_known": 1, "timed_out": 0,
                    "truncated": 0, "mean_score": 1.0,
                    "eta_seconds": 340.0, "benchmarks": []}}

List rollouts
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the rollouts of an evaluation by task and repeat.

**Request:** no body. Query parameters. All but ``calls`` need ``limit``:

.. container:: config

   ``calls`` : boolean : true
       ``false`` leaves out the call totals, which makes the read faster.

   ``limit`` : integer : all rollouts
       1 to 500: read one page.

   ``offset`` : integer : 0
       The first rollout of the page.

   ``state`` : string : all
       ``all``, ``running`` or ``failed``.

   ``benchmark`` : string
       Only the tasks of this benchmark of the collection.

   ``sort`` : string : task
       ``task``, or ``score`` for the lowest mean of a task first.

**Response:** 200:

.. container:: config

   ``scenario``, ``evaluation_id`` : string
       What the path names.

   ``rollouts`` : list
       The rollouts (the table below).

   ``total``, ``offset`` : integer
       With ``limit``: all matching rollouts, and the first of the page.

   ``task_means`` : object
       On a page with a filter or sorted by score: the mean score of each task, by ``task_index``.

Each rollout has:

.. container:: config

   ``task``, ``task_index``, ``repeat`` : string, integer
       The task, its position, and the number of the rollout, both from 0.

   ``state`` : string
       ``waiting``, ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``. ``waiting`` rollouts wait for
       their turn, a retry or sandbox capacity.

   ``attempt_count``, ``stopped_attempt_count``, ``deferred_attempt_count`` : integer
       Its attempts, those that a stop ended, and those that found no sandbox capacity.

   ``attempts`` : list
       One entry per attempt from ``1`` to ``attempt_count`` (empty before the rollout starts or after the queue no
       longer holds it). Each entry has ``attempt``, ``outcome`` (``running``, ``finished``, ``failed``, ``deferred``,
       ``handed_back``, ``stopped``, ``lease_expired``, ``cancelled`` or ``unknown`` for an unrecorded attempt from an
       older Reef), ``error``, ``cause``, ``score``, ``trial_exception``, ``started_at`` and ``ended_at``. Unless
       ``calls=false``, each entry also includes ``calls`` and ``verifier_calls`` for that attempt.

   ``started_at``, ``attempt_started_at``, ``ended_at`` : number or null
       Unix seconds. ``started_at`` is when the first non-given-back attempt started (null while only deferred or
       stopped attempts have run); ``attempt_started_at`` is when attempt ``attempt_count`` was taken.

   ``score`` : number, string or null
       Null until it ends; ``"failed"`` when the scoring failed.

   ``outcome`` : string or null
       How it ended: ``scored``, also with a score of 0, ``unscored`` when its work failed, or ``cancelled`` when a
       cancel or a stop of the evaluation ended it. Null until it ends, for a rollout that waits to run again, and when
       the queue no longer holds the rollout.

   ``rewards`` : object or null
       The rewards that the verifier wrote.

   ``error`` : string or null
       Why it failed.

   ``cause`` : string or null
       The `failure cause <#failure-causes>`__ of a rollout that ended without a score. Null also for a rollout that a
       cancel or a failure stop ended.

   ``trial_exception`` : string or null
       The class of the error that ended the trial, such as ``AgentTimeoutError``.

   ``truncated_calls`` : integer or null
       The agent replies of the scoring attempt that a token limit cut short (`Truncated calls`_). Null without a
       result, and for an older one.

   ``calls``, ``verifier_calls`` : object or null
       The agent calls and the verifier calls of all attempts.

   ``latest_calls`` : object or null
       The agent calls of the attempt ``attempt_count``. Null until that attempt has a call, and when the queue no
       longer holds the rollout.

Each total of calls is ``{count, failed, prompt_tokens, completion_tokens}``, or null when Reef kept no such call.

**Errors:**

.. container:: errors

   400
       A query value out of the table.
   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/rollouts \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent", "evaluation_id": "9f86d081884c4d659a2feaa0c55ad015",
       "rollouts": [
         {"task": "sum-391", "task_index": 0, "repeat": 0, "state": "finished", "attempt_count": 1,
          "stopped_attempt_count": 0, "deferred_attempt_count": 0,
          "attempts": [{"attempt": 1, "outcome": "finished", "error": null, "cause": null, "score": 1.0,
                        "trial_exception": null, "started_at": 1767000010.0, "ended_at": 1767000350.0,
                        "calls": {"count": 14, "failed": 0, "prompt_tokens": 81240, "completion_tokens": 5312},
                        "verifier_calls": null}],
          "started_at": 1767000010.0, "attempt_started_at": 1767000010.0, "ended_at": 1767000350.0,
          "score": 1.0, "outcome": "scored", "rewards": {"reward": 1.0}, "error": null, "cause": null,
          "trial_exception": null, "truncated_calls": 0,
          "latest_calls": {"count": 14, "failed": 0, "prompt_tokens": 81240, "completion_tokens": 5312},
          "calls": {"count": 14, "failed": 0, "prompt_tokens": 81240, "completion_tokens": 5312},
          "verifier_calls": null}]}

Truncated calls
~~~~~~~~~~~~~~~

``truncated_calls`` counts the replies whose finish reason shows a token limit:

- ``length`` on Chat Completions. This can also be a stop at the context window, which the reply does not tell apart; it
  counts.
- ``max_output_tokens`` on Responses. A call that would pass the context window gets an error, not a reply, so it does
  not count.
- ``max_tokens`` or ``model_context_window_exceeded`` on Messages.

It counts only the attempt that gave the result. After a retry, ``calls.count`` can include truncated calls of an
earlier attempt.

Waits and failed calls
~~~~~~~~~~~~~~~~~~~~~~

**No sandbox capacity.** The rollout waits 30 seconds, then twice as long each time, up to 10 minutes. This uses no
attempt. It shows as ``waiting`` and takes no place of ``max_concurrent_rollouts``, so another ready rollout runs
meanwhile. The process that met the refusal runs fewer rollouts at once until the provider accepts more. A cancel ends
the waiting rollout as cancelled.

**A refused call runs again:**

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - The answer
     - Tries
   * - 429
     - 5 in all, after ``Retry-After``, within 60 seconds and the inference timeout
   * - 502, 503, 504, or an answer cut before its first byte
     - 4 in all

**A call fails** when its last answer is a 5xx, or a 200 without a complete answer. A complete answer reaches its
terminal event. This event sets the ``finish_reason`` of a chat completion, the ``stop_reason`` of a message, or the
``completed`` or ``incomplete`` status of a response. A buffered 200 answer with its terminal field is complete. These
answers are not:

- a stream that a closed connection ends before its terminal event;
- a stream that sends an error event, before or after its terminal event;
- an engine abort (``finish_reason`` ``abort``), or a chat choice whose ``finish_reason`` is ``error``.

**An attempt is invalid** when its last call failed, or when failed calls took 5% of the time between the first and the
last call.

**A refusal that reaches the agent** can fail the rollout with a null score:

- A payment or access refusal fails it, also when a later call succeeds. The endpoint answers a 401 with the code
  ``access_denied``, and also a 403 that names no spending cap and no flagged input. A 403 for a spending cap is a
  payment refusal.
- A rate-limit refusal fails it only when no later call of the same kind succeeds. When the agent declares tools, only
  calls with tools count. A refused last call without tools also fails a trial that ended with an error.
- An OpenRouter 403 for flagged input fails only the attempt.

Failure causes
~~~~~~~~~~~~~~

A rollout that ended with no score has one cause from a closed list. A client can group and count by it, and does
not need to read ``error``. The cause also decides whether the failed attempt runs again:

- ``retry``: the failure is not the candidate's. The rollout runs again while it has attempts left (the setting
  ``storage.work-max-attempts``, 3 by default). The first retry waits 30 seconds, and
  each later one twice as long, up to 10 minutes. It goes behind the rollouts that wait already. After
  ``worker_lost``, the rollout keeps its place and does not wait. Evaluations share the rollout slots: a free slot goes
  to the evaluation with the fewest running rollouts.
- ``count``: another attempt would fail the same way. The rollout ends with no score.
- ``stop_run``: the deployment's provider refused it, so each rollout would meet the same refusal. The rollout ends
  with no score, and does not run again. The evaluation stops: it fails with an ``error`` that names the cause, and its
  remaining rollouts do not run. Fix the account or the key, retry the evaluation, and then resume it.

.. list-table::
   :header-rows: 1
   :widths: 24 12 64

   * - Cause
     - Action
     - The rollout has no score because
   * - ``provider_credit``
     - stop_run
     - the provider refused a call for payment.
   * - ``provider_access``
     - stop_run
     - the provider refused a call for access, such as a revoked key.
   * - ``provider_throttled``
     - count
     - a rate-limit refusal reached the agent.
   * - ``provider_unavailable``
     - retry
     - the inference service failed the last call, or failed calls took 5% of the time of the calls.
   * - ``sandbox_start_failed``
     - retry
     - the sandbox service refused the sandbox request, or the sandbox did not start. An invalid sandbox request
       (``SandboxRequestError``) fails immediately without automatic retry; inspect the rollout state to see
       whether Reef will retry.
   * - ``verifier_failed``
     - count
     - the verifier ran out of time, wrote no reward, or wrote a reward that is not a finite number. Such a
       rollout never scores 0.
   * - ``worker_lost``
     - retry
     - the lease of its last attempt expired: the evaluation worker stopped or lost contact.
   * - ``harness_error``
     - retry
     - of any other failure. A rollout that an older Reef ended also has this cause.

The list also holds ``invalid_answer`` (count), ``sandbox_capacity``, ``sandbox_lost`` and ``storage_unavailable``
(retry). Reef does not assign them yet; such a failure reads as ``harness_error``. A rollout that waits for sandbox
capacity has not failed and has no cause.

List a rollout's calls
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the model calls of a rollout without their bodies, by attempt and by the time they ended. An agent call appears
when it ends, a verifier call after its attempt.

**Request:** no body. Query parameters:

.. container:: config

   ``caller`` : string : agent
       ``agent`` or ``verifier`` (`Calls that a verifier writes`_).

   ``conversations`` : boolean : false
       Whether each call has its ``conversation``.

**Response:** 200 with ``scenario``, ``evaluation_id``, ``task_index``, ``repeat`` and ``calls``. A call has:

.. container:: config

   ``caller`` : string
       ``agent`` or ``verifier``.

   ``label`` : string or null
       The name that a verifier gave its call.

   ``attempt`` : integer
       The attempt, from 1.

   ``index`` : integer
       Its position among the calls of its caller in the attempt, from 0.

   ``path`` : string
       The path of the model API.

   ``status`` : integer
       The HTTP status.

   ``started_at`` : number
       Unix seconds.

   ``duration_s`` : number
       How long it took.

   ``prompt_tokens``, ``completion_tokens`` : integer or null
       The token counts of the provider. On Messages, the prompt includes cache tokens.

   ``finish_reason`` : string or null
       That of the provider; on Responses, ``incomplete_details.reason`` or ``status``.

   ``tool_calls`` : integer or null
       The tool calls of the reply.

   ``conversation`` : integer or null
       The number of its conversation in the attempt, from 0, as in `Build a rollout's trajectories`_. Null for a call
       that failed or that a retry replaced. Only with ``conversations=true``. The number of a call can change while
       the rollout runs.

**Errors:**

.. container:: errors

   400
       Another ``caller`` or ``conversations``, or a path number that is not an integer.
   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/rollouts/0/0/calls \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent", "evaluation_id": "9f86d081884c4d659a2feaa0c55ad015", "task_index": 0, "repeat": 0,
       "calls": [
         {"caller": "agent", "label": null, "attempt": 1, "index": 0, "path": "/v1/chat/completions", "status": 200,
          "started_at": 1767000012.0, "duration_s": 3.2, "prompt_tokens": 1840, "completion_tokens": 212,
          "finish_reason": "tool_calls", "tool_calls": 1}]}

Read a call
-----------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one call with its request and its response.

**Request:** no body. The path has the ``attempt`` and the ``index`` of `List a rollout's calls`_. Query parameter:

.. container:: config

   ``caller`` : string : agent
       ``agent`` or ``verifier``.

**Response:** 200 with the fields of `List a rollout's calls`_ and:

.. container:: config

   ``request`` : object or null
       The JSON body that the agent sent. Null when it was no JSON or Reef did not keep it.

   ``response`` : object or null
       The JSON body of the answer, also of an error. Null in the same cases.

**Errors:**

.. container:: errors

   400
       Another ``caller``, or a path number that is not an integer.
   404
       An unknown call, or a deployment without a data store.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/rollouts/0/0/calls/1/0 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"caller": "agent", "label": null, "attempt": 1, "index": 0, "path": "/v1/chat/completions", "status": 200,
       "started_at": 1767000012.0, "duration_s": 3.2, "prompt_tokens": 1840, "completion_tokens": 212,
       "finish_reason": "stop", "tool_calls": 0,
       "request": {"model": "active", "messages": [{"role": "user", "content": "Run the tests."}]},
       "response": {"choices": [{"message": {"role": "assistant", "content": "I run them now."},
                                 "finish_reason": "stop"}]}}

Calls that a verifier writes
----------------------------

The verifier of a task can ask a model of its own, such as a judge. Reef does not see these calls. To show them with the
rollout, the verifier writes them to ``/logs/verifier/judge/``. Both files are optional:

- ``calls.jsonl`` holds one JSON object on each line, in the order in which the calls ended.
- ``trajectory*.json`` holds one ATIF document in each file, such as the trajectory of a judge that is an agent.

Reef reads the files after each attempt, also when the verifier failed. They are for people to read and never change
the score. Reef does not find the files of a task with ``[[steps]]``: Harbor moves them to a directory of each step.

A line of ``calls.jsonl`` has these keys. Reef ignores other keys:

.. container:: config

   ``request`` : object : required
       The JSON body that the verifier sent.

   ``response`` : object or null : null
       The JSON body that it got, also of an error. For an answer that is no JSON object, write ``{"raw": "<text>"}``.

   ``started_at`` : number : required
       When the call started, in Unix seconds.

   ``duration_s`` : number : required
       How long it took, in seconds from 0.

   ``status`` : integer : 200
       The HTTP status of the answer, from 100.

   ``path`` : string : /v1/chat/completions
       The path of the model API. It says how Reef reads the reply and the token counts.

   ``label`` : string or null : null
       A name for the reader, of 1 to 200 characters, such as ``judge:quality``.

.. container:: example

   .. code:: json

      {"request": {"model": "judge", "messages": [{"role": "user", "content": "Grade the answer from 1 to 5."}]},
       "response": {"choices": [{"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]},
       "started_at": 1767000120.5, "duration_s": 1.4, "status": 200, "label": "judge:quality"}

Write each object on one line. Escape every character that is not ASCII, as ``json.dumps`` of Python does by default.
Reef also ends a line at some other characters, such as U+2028. It cannot keep a call with a lone surrogate, such as
``"\ud83d"``.

Reef reads at most 32 MiB of these files for each attempt, ``calls.jsonl`` first and then the trajectory files by name.
It keeps at most 2000 calls. It skips these, and logs their number:

- a line that is no such call, and each call after the first 2000;
- a file that is larger than what is left of the 32 MiB, as a whole;
- a trajectory file that is no ATIF document;
- a symbolic link.

Build a rollout's trajectories
------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Builds the ATIF trajectories of a rollout from its calls with status 200. A call continues a conversation when its
messages start with all messages of an earlier call. A retry that replaced a call drops the replaced one.

**Request:** no body. Query parameters:

.. container:: config

   ``caller`` : string : agent
       ``agent`` or ``verifier``.

   ``attempt``, ``conversation`` : integer
       Build only this conversation of this attempt. Give both or neither. `List a rollout's calls`_ with
       ``conversations=true`` gives the numbers. Use them for a rollout with many calls: the whole answer grows with
       its calls.

**Response:** 200 with ``scenario``, ``evaluation_id``, ``task_index``, ``repeat`` and ``trajectories``, by attempt and
conversation. The list is empty when the queue no longer holds the rollout, or when the attempt has no such
conversation. With ``caller=verifier``, the trajectory files that the verifier of an attempt wrote come before its
calls; a read of one conversation leaves these files out. Each trajectory has these fields in ``extra.reef``:

.. container:: config

   ``records`` : list
       One entry for each call: ``agent_record_id``, ``created_at``, ``artifact_id`` (null) and ``payload``. The payload
       is without the conversation, the tools and the response, which the steps hold. When the calls have different
       tools, the first entry and each entry whose tools differ from those of the entry before it also have
       ``tool_definitions``, an empty list for a call without tools. Else ``agent.tool_definitions`` are the tools of
       every call. The last agent step of each reply names its entry in ``extra.reef.agent_record_id``.

   ``reward`` : number or null
       The score, on each scored conversation of the last attempt. With several conversations, the call with which a
       harness titles its session gets none.

   ``evaluation`` : object
       Where the trajectory comes from (the table below).

``evaluation`` has:

.. container:: config

   ``evaluation_id``, ``task``, ``task_index``, ``repeat``, ``attempt``, ``caller`` : string, integer
       The rollout, its attempt and the caller.

   ``conversation`` : integer
       The number of the conversation in the attempt.

   ``file`` : string
       In place of ``conversation``: the trajectory file that the verifier wrote.

   ``scored`` : boolean
       True exactly when the trajectory has a numeric reward, also 0. False for a failed score and for a verifier.

   ``extra_instructions`` : list
       On an agent trajectory of the last attempt, when the rollout added text after the instruction of the task: these
       texts, in the order in which the agent got them. A task adds the text of its ``extra_instructions.md``.

**Errors:**

.. container:: errors

   400
       Another ``caller``, a path number that is not an integer, or an ``attempt`` below 1, a ``conversation`` below 0
       or one of them without the other.
   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/rollouts/0/0/trajectories \
        -H "Authorization: Bearer $REEF_TOKEN"

Stream an evaluation's trajectories
-----------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Streams the agent trajectories of a whole evaluation, by task and repeat. Upload the file as `trajectory items
<http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__ to train on it.

**Request:** no body. Query parameter:

.. container:: config

   ``attempts`` : string : the last attempt
       ``all`` gives every attempt of each rollout.

**Response:** 200 with ``application/x-ndjson``: one ATIF trajectory on each line, as `Build a rollout's trajectories`_
gives it. Rollouts that the queue no longer holds are left out.

**Errors:**

.. container:: errors

   400
       Another ``attempts``.
   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/trajectories \
        -H "Authorization: Bearer $REEF_TOKEN" -o trajectories.jsonl

Cancel an evaluation
--------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Cancels an evaluation. Its unfinished rollouts and their sandboxes stop with ``cancelled by request``. An ended
evaluation stays as it is.

**Request:** no body.

**Response:** 200 with the fields of `Start an evaluation`_.

**Errors:**

.. container:: errors

   404
       An unknown evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/cancel \
        -H "Authorization: Bearer $REEF_TOKEN"

Retry failed rollouts
---------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry``

   **Served by:** `control <services.rst#control>`__

Runs the rollouts that failed without a score again. Earlier calls and attempt counts stay. When the evaluation ends,
the activation rule of the scenario applies.

A retry uses the pinned task files when the evaluation recorded their digest. Otherwise it uses the current
task by name. If the deployment manages retention and archived the task on this scenario's ``eval`` split, the
retry can read the version at archival. That version can differ from the first attempt's files. The task stays
out of new evaluations and training.

**Request:** JSON body, which you can leave out:

.. container:: config

   ``max_concurrent_rollouts`` : integer or null : the limit stays
       The new limit of rollouts at once. Null removes it.

   ``timed_out`` : boolean : false
       ``true`` also runs the rollouts again that scored after their agent ran out of time (``AgentTimeoutError``). The
       new attempt replaces the score.

   ``expected_attempts`` : object or null : all failed rollouts
       Maps each rollout ID (``evaluation_rollout:<evaluation_id>:<task_index:05d>:<repeat:05d>``) to its expected
       nonnegative integer ``attempt_count``. Only matching failed rollouts run again. A count below the stored count,
       or equal to the count of an attempt that has not ended, replays without changing that rollout.

   ``operation_id`` : string
       An optional ID for one retry or resume of this evaluation. Use a nonblank string of at most 256 characters.
       Repeat the same operation, ID and options after a lost reply. Control returns the evaluation's current state,
       even if the new attempt already failed or the evaluation was cancelled. A different operation or options
       with that ID return 409. To select newly failed attempts, use a fresh ID.

Control records the selected attempts and concurrency limit before changing the evaluation. After a restart it
finishes any pending retry or resume before settling the evaluation. While the operation is pending, control
defers any activation based on the previous scores. A later cancellation supersedes an unfinished operation.
Control logs the number and age of pending operations on startup. Recovery requires the original queue
rows. If retention removed one, check the recovery error, cancel the pending operation and start a new evaluation.

**Response:** 202 with the fields of `Start an evaluation`_. A replay returns the current state.

**Errors:**

.. container:: errors

   400
       Another key or value, or an invalid ``expected_attempts`` selection.
   404
       An unknown evaluation.
   409
       ``evaluation_state_conflict``: another operation is pending, the operation ID conflicts,
       no matching rollout can run again, or the whole-evaluation retention check
       rejected an ended evaluation whose rollouts expired. That check runs before ``expected_attempts`` validation.
       It rejects a ``finished`` evaluation missing any rollout, or an ended evaluation with no kept items or a gap
       in the retained rollout or template layout. Start a new evaluation. ``retry_selection_conflict``: the
       whole-evaluation check passed, but retention removed a rollout in ``expected_attempts`` (count 1 or more)
       while a later rollout of the same run remains. Read the rollouts again and make a new selection, or start a
       new evaluation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/retry \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"max_concurrent_rollouts": 4, "timed_out": true}'

After ``max_failed_fraction`` or a ``stop_run`` cause stopped an evaluation, retry it and then resume it. A resume alone
keeps the failed rollouts as they are.

Resume an evaluation
--------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume``

   **Served by:** `control <services.rst#control>`__

Runs the rollouts that a cancel or an early stop ended, and those that never started. Work that a restart lost counts as
failed: use `Retry failed rollouts`_ for it.

**Request:** JSON body, which you can leave out:

.. container:: config

   ``max_concurrent_rollouts`` : integer or null : the limit stays
       The new limit of rollouts at once. Null removes it.

   ``operation_id`` : string
       As in `Retry failed rollouts`_. The ID is shared across retries and resumes of this evaluation.

**Response:** 202 with the fields of `Start an evaluation`_. A replay returns the current state.

**Errors:**

.. container:: errors

   400
       Another key or value, such as ``timed_out``.
   404
       An unknown evaluation.
   409
       Another operation is pending, the operation ID conflicts, no such rollout exists, or the rollouts expired.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations/9f86d081884c4d659a2feaa0c55ad015/resume \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"max_concurrent_rollouts": null}'
