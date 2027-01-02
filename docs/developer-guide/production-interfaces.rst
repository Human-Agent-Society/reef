Production interfaces
=====================

Use this reference to connect a model server, training backend, sandbox or store to Reef.
For setup instructions, see `Run Reef in production <../user-guide/production.rst>`__.

To define which examples train or how to score a version, `write a recipe <write-a-recipe.rst>`__ instead.

The deployment file, ``serve.yaml`` (`The deployment file <../reference/configuration.rst>`__), holds the setting
of each plug point except the activation rule. That one is a setting of each scenario.

.. figure:: ../assets/production-interfaces-light.svg
   :alt: The plug points of a Reef deployment around its six services. On the left, any client calls inference with POST /v1/chat/completions and control with POST /reef/report: the client contract. A coding agent connects to the harness service with reef-client harness connect. On the right, a setting of the deployment file selects each plug point, except activation, which is a setting of each scenario. Inference calls the serving runtime: inference.serving, RuntimeFactory. Control calls the activation rule: activation, with the built-in rules always, never and evaluated. Training calls the training backend: training.backend, TrainingDeployment. Evaluation and training run tasks in a sandbox: sandbox, RemoteExecutor. The harness service gives the tree of the harness adapter: harness.adapter, AdapterDescriptor. Below, every service reads and writes the stores: storage.artifact-backend, ArtifactBackend; storage.segment-backend, SegmentStore; storage.task-file-backend, TaskFileStore.

.. list-table::
   :header-rows: 1

   * - Interface
     - Service that calls it
     - Setting that selects it, in the deployment file unless marked
     - Built in
     - Base class to write your own
   * - `The client contract <#the-client-contract-http>`__
     - inference and control answer the client
     - The client's base URL and token from ``reef.tokens``
     - Any OpenAI, Responses or Anthropic client; ``reef-client``
     - None: two HTTP calls
   * - `Serving runtime <#serving-runtime>`__
     - inference
     - ``inference.backend``, ``inference.serving``, ``inference.remote``, ``inference.upstream-url``
     - SGLang, vLLM, the training backend's own serving, an upstream provider
     - ``RuntimeFactory``
   * - `Training backend <#training-backend>`__
     - training
     - ``training.backend``
     - ``slime``, ``tinker``, ``spindle_full``
     - ``TrainingDeployment``
   * - `Activation rule <#activation-rule>`__
     - control
     - ``activation``, a setting of the scenario
     - ``always``, ``never``, ``evaluated``
     - None: a scenario takes a built-in rule only
   * - `Sandbox <#sandbox>`__
     - evaluation, training
     - ``sandbox``
     - Docker, E2B, Modal; the host, bubblewrap, Seatbelt
     - ``RemoteExecutor``
   * - `Harness adapter <#harness-adapter>`__
     - training, evaluation, harness
     - ``harness.adapter``
     - ``claude``, ``codex``, ``dsh``, ``hermes``, ``native``, ``opencode``, ``pi``, ``python``
     - An ``adapter.yaml``, loaded as an ``AdapterDescriptor``
   * - `Storage <#storage>`__
     - Every service
     - ``storage``
     - SQLite, PostgreSQL, a Git LFS repository, local directories
     - ``ArtifactBackend``, ``SegmentStore``, ``TaskFileStore``

Each section below has the same five parts, in this order. The activation rule has no example of a class, because a
scenario takes a built-in rule only.

- **What it does:** its job, and which service calls it when.
- **Base class:** the class to extend, its members, and the types of their arguments and results. The table *Errors*
  says what to raise, and what Reef then does.
- **Setting:** the key that selects it, its file, and the built-in options.
- **Minimal example:** the smallest class of your own, and the setting that names it.
- **Guarantees and limits:** what Reef checks and tests, and what it does not do.

Import from the module of a plugin kind
---------------------------------------

Each kind of plugin has one module, ``reef.plugins.<kind>``, which lists its base classes, their values, their
errors and its built-ins (`plugin catalog <../reference/plugins.rst>`__). Import from there, and the values of an
algorithm from ``reef.protocol``. For example, ``reef.plugins.inference_runtime`` has
``InferenceRuntime`` and ``RuntimeFactory``, ``reef.plugins.data_store`` has ``DataStore`` and
``TaskFileStore``, and ``reef.protocol.samples`` has ``TaskFiles``.

Each section below links the file that defines a class, so you can read its docstrings. Do not import from that
file when a kind lists the name: Reef can move or rename the module.

``HarnessAlgorithm`` and ``HarnessJob`` are in no kind yet. Import them from
``reef.train.harness_backend.contract``, and expect that module to change.

``Executor`` (``reef.execution.executor.base``) and ``ArtifactWeights`` (``reef.core.weight_layout``) are internal to
Reef, although a setting can name a class of your own. Reef can change them in any release.

Name a class in a setting
-------------------------

A setting that takes a class of your own takes one of these forms:

- A built-in name, such as ``training.backend: tinker``.
- A reference ``package.module:ClassName``. The module must import in every Reef process: install its package, or
  put its directory on ``PYTHONPATH``. Name a class of Reef through the module of its kind, such as
  ``reef.plugins.data_store:LocalTaskFileStore``, and not through the module that defines it. Reef can move the class to
  another module, and the path of its kind stays.
- A mapping with ``module``, the reference, and ``config``. Reef gives ``config`` to the class method
  ``from_config``. The ``storage`` settings take this form.
- The name of an installed entry point, for the two settings that have an entry point group:
  ``training.backend`` (``reef.training_backends``) and the harness adapter (``reef.harness_adapters``).

Reef imports the class when it starts, and checks that it inherits the base class. These faults stop ``reef serve``
with a message that names the setting:

- a reference that does not import;
- an abstract class;
- a class of another kind.

Reef builds the class with its class method ``from_config``. The arguments depend on the base class. Reef passes those
after ``*`` by name:

.. list-table::
   :header-rows: 1

   * - Signature
     - Base classes
     - What Reef passes
   * - ``from_config(config)``
     - ``ActivationRule``, ``ArtifactSourceReader``, ``HarnessAlgorithm``, ``RecipeSources``, ``ScenarioAdmission``,
       ``TaskTemplateBuilder``, ``TrialObserver``
     - ``config``, the mapping of the setting. The inherited method takes no config: override it for a class with
       settings, except in ``RecipeSources``, where it is abstract.
   * - ``from_config(config, *, context)``
     - ``ArtifactBackend``
     - Also ``context``, with ``work_dir`` and ``cache_dir``
   * - ``from_config(config, *, directory)``
     - ``SegmentStore``, ``TaskFileStore``
     - Also ``directory``, a local directory for the files or for a cache
   * - ``from_config(section, environ)``
     - ``RemoteExecutor``
     - ``section``, the options beside ``provider``, and ``environ``
   * - ``from_config(upstream_url, *, model_path, timeout_s, **config)``
     - ``InferenceHandler``
     - ``upstream_url``, the address of the engine; ``model_path``; ``timeout_s``, the limit of one request; and the
       options of ``inference.handler-config``

``RuntimeFactory`` and ``TrainingDeployment`` have no ``from_config``. Reef makes them without arguments. The factory
gets its config when Reef calls it (`Serving runtime <#serving-runtime>`__), and the deployment class reads the settings
(`Training backend <#training-backend>`__).

The column "Tested by" of each built-in table says what the tests of this repository run:

- *Fake*: a stand-in takes the place of the external service or of the GPU.
- *Real*: the test calls the real program or service, and a workflow of the repository runs it.
- *Real, opt-in*: the test calls the real service only when a person sets a variable or runs a command. No workflow
  runs it.

The client contract (HTTP)
--------------------------

**What it does.** Two HTTP calls make any agent or application a client of Reef: a model call, and a report on the
run that the call belongs to.

The inference service answers each model call, stores it as a record, and returns the record's ID: the receipt.
Control answers each report. While a recipe runs, control checks the report against the recipe's `report schema
<../user-guide/recipes/recipe-manifest.rst#the-reports-that-a-recipe-takes>`__, when it has one. In a
`split deployment <../user-guide/production.rst#split-the-services>`__ the two services have their own addresses.

**Base class.** None: a client needs no Reef package. These two calls are the whole contract. The
`HTTP API <../reference/http-api.rst>`__ has every route.

Both calls take these request headers:

.. list-table::
   :header-rows: 1

   * - Header
     - Required
     - Meaning
   * - ``Authorization: Bearer <token>``
     - When the deployment sets a token
     - One entry of ``reef.tokens``. ``x-api-key`` holds it for a client that sends no
       ``Authorization`` header.
   * - ``x-reef-scenario``
     - Yes
     - The scenario. A client that cannot send headers makes the model call at
       ``POST /reef/scenarios/{scenario}/v1/chat/completions``.

**The model call:** ``POST /v1/chat/completions`` with the request body of the provider's API. ``/v1/responses`` takes
the body of the Responses API, and ``/v1/messages`` and ``/v1/messages/count_tokens`` the body of the Anthropic API.
`The model call <../user-guide/connect-an-agent.rst#the-model-call>`__ says which model answers which route.

.. list-table::
   :header-rows: 1

   * - Field
     - Where
     - Required
     - Meaning
   * - ``model``
     - Request body
     - As the provider's API requires
     - The ID of a served version selects that version. Any other value selects the active version.
   * - ``x-reef-session-key``
     - Request header
     - No
     - Keeps a conversation in one bucket of a traffic split. Changed weights can give the bucket another version
   * - ``x-reef-tag-<name>``
     - Request header
     - No
     - A tag that Reef stores in the record
   * - ``x-reef-agent-record-id``
     - Response header
     - Reef sends it
     - The receipt: the ID of the stored call. A stream has it as ``reef.agent_record_id`` in an event at
       its end.
   * - ``x-reef-artifact-id``
     - Response header
     - Reef sends it
     - The version that answered

**The report:** ``POST /reef/report`` with a JSON object. It scores one or more runs, so that they can train.

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Required
     - Meaning
   * - ``references``
     - List of strings
     - Yes, for a run to train
     - The receipt of the last model call of each run that the report scores
   * - ``score``
     - Number
     - When the recipe's report schema requires it
     - A finite number
   * - ``metadata``
     - Object
     - When the recipe's report schema requires it
     - The other fields of the report
   * - ``agent_record_id``
     - String
     - No
     - An ID of the report that the client chooses. Reef stores the same report with the same ID once.

Reef answers 200 with ``{agent_record_id, scenario, request_type}``.

**Errors** of the two calls:

.. list-table::
   :header-rows: 1

   * - Status
     - Cause
     - What the client does
   * - 400
     - ``x-reef-scenario`` is missing, the model does not take the body, or Reef refuses a field of the report, which the
       message names
     - Correct the request
   * - 401
     - The token is wrong
     - Send a token of ``reef.tokens``
   * - 404
     - The scenario does not exist
     - Create it (below)
   * - 503
     - No engine serves the version: it starts, or its startup failed
     - Send the call again later. When it stays 503, read ``GET /reef/scenarios/{scenario}/inference/status``.

**Setting.** The client sets its base URL to Reef's address, and its API key to a token of the deployment. The
deployment file, ``serve.yaml``, sets the address and the tokens
(`serve.yaml <../../recipes/basic/examples/arithmetic/serve.yaml>`__):

.. code:: yaml

   reef:
     host: 0.0.0.0
     port: 8900
     # Use tokens: [...] to accept several credentials during rotation.
     tokens: ["${REEF_TOKEN}"]

.. list-table::
   :header-rows: 1

   * - Built-in client
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - Any OpenAI Chat Completions, OpenAI Responses or Anthropic Messages client
     - The client's host
     - None
     - The token of the deployment, as the client's API key
     - The client sends the scenario in a header, or uses the path form. It reads one response header.
     - Fake: `tests/api/inference/ <../../tests/api/inference>`__ calls the routes over HTTP, with a stand-in
       for the engine
   * - ``reef-client`` (Python)
     - The client's host
     - ``pip install reef-client``; it has no dependency
     - The token, as ``ReefClient(url, token=...)``
     - Reef itself requires version 0.19 or later
     - Fake: `test_reef_client.py <../../tests/reef_client/test_reef_client.py>`__ calls a stand-in HTTP server
   * - ``reef-client harness connect``
     - A person's machine, with Claude Code, Codex, OpenCode or pi
     - ``pip install reef-client``
     - ``REEF_URL``, ``REEF_TOKEN``
     - A scenario that serves a harness, and the four adapters that declare ``run.layer``
     - Real: `tests/smoke/ <../../tests/smoke>`__ runs each real agent against a stand-in model, in the workflow
       ``harness-smoke``

**Minimal example.** The scenario must exist before the first model call: ``POST /reef/scenarios`` with
``{"name": "demo", "model": "<the provider's model>"}`` creates it. One run, from the call to the report:

.. code:: bash

   curl -sS -i "$REEF_URL/v1/chat/completions" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"model": "active", "messages": [{"role": "user", "content": "What is 2 + 2?"}]}'
   # The response has the headers x-reef-agent-record-id: <receipt> and x-reef-artifact-id: <version>.

   curl -sS "$REEF_URL/reef/report" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: demo" -H 'Content-Type: application/json' \
     -d '{"references": ["<receipt>"], "score": 1.0}'

``reef-client`` adds no protocol. ``ReefClient.inference_with_record`` sends the headers and returns the body with
the receipt, and ``ReefClient.report`` sends the report with its ``references``
(`Use Reef <../user-guide/use-reef.rst>`__). ``reef-client harness connect`` installs the harness that a scenario
serves, and routes the harness's model calls through this contract
(`Update a coding agent's rules <../user-guide/evolve-your-harness.rst>`__).

**Guarantees and limits.**

- A service token opens every route, except the round routes, which take a round token. A client token opens the client
  routes of one scenario (`Client tokens <../reference/http-api.rst#client-tokens>`__). For permissions of one user, put
  a gateway in front of Reef.
- Reef has no TLS setting: it serves HTTP. Put a proxy that ends TLS in front of it.
- A stream that fails after its first event gives no receipt, so its run cannot be reported.

Serving runtime
---------------

**What it does.** It answers model calls with the weights of one version, and loads a new version when control
activates it. Each Reef process builds the runtime at startup, and only the inference service opens it. One inference
process, the engine owner, calls ``activate_checkpoint`` before traffic goes to a version. Every inference process
answers requests through the runtime's handler.

**Base class.** ``RuntimeFactory`` (`reef/inference/registry.py <../../reef/inference/registry.py>`__). Its call
builds an ``InferenceRuntime`` (`reef/inference/contracts.py <../../reef/inference/contracts.py>`__), the contract
of the serving itself.

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - Called when
     - Returns
   * - ``RuntimeFactory.__call__(config, model_path, environ)``
     - Yes
     - A Reef process starts. ``config`` holds ``inference.serving-config`` and ``artifact_format``, the format
       of the weights that the training backend saves.
     - An ``InferenceRuntime``
   * - ``RuntimeFactory.config_type()``
     - No
     - Reef parses ``inference.serving-config``
     - The dataclass of the settings, or ``None`` to get the mapping as it is
   * - ``InferenceRuntime.inference_handler``
     - Yes
     - An inference process answers a request
     - The ``InferenceHandler`` that sends the request to the engine
   * - ``InferenceRuntime.activate_checkpoint(artifact, *, scenario=None)``
     - Yes
     - Before traffic goes to a version: at a commit that activates it, at an activation, and at a start. The
       versions that the scenario serves beside it start first. Only for a scenario without a route, a runtime with
       more than one of ``serving_slots`` can get both at once.
     - The runtime load ID that serves the version. A raise reports a failed activation. Leave every version that
       serves beside this one as it is, also one that was active until now.
   * - ``InferenceRuntime.served_artifact(artifact_id, scenario)``
     - Yes
     - The inference service publishes the route of a version
     - ``ServedArtifact(artifact_id, url, model_name)``, or ``None`` when the runtime does not serve the
       weights of this version now
   * - ``InferenceRuntime.endpoint_model_name(scenario, model=None)``
     - For versions without weights, such as a harness tree
     - The inference service routes a version that has no weight component. ``model`` is the model that the
       scenario names, or ``None`` for the runtime's configured model.
     - The model name at ``base_url``. The default, ``None``, refuses such versions.
   * - ``serving_config(override)``, ``apply_serving_config(scenario, override)``
     - No
     - A scenario sets its own serving fields: control checks them, and the inference service applies them before
       each activation
     - The fields that a scenario may set, with their values. The default has the handler's fields only, and
       applies no engine field.
   * - ``ArtifactServingConfigurer.apply_artifact_serving_config(scenario, artifact, override)``
     - When a valid value depends on the version
     - In place of ``apply_serving_config`` for a version with weights: after ``set_scenario_model``, and before
       the start of any version beside it and the activation
     - Nothing. ``artifact`` is the version that serves next. Check the fields against it, and leave the engine
       that serves now as it is until the activation. When only the fields changed, ``artifact`` serves already,
       so apply them now. The runtime class names this base class beside ``InferenceRuntime``.
   * - ``serving_slots``
     - No
     - The inference service starts its serving worker
     - How many serving works run at once. The default is 1; with more, the runtime locks what they share.
   * - ``serves_any_artifact``, ``served_weight_kind``, ``per_scenario_adapters`` and the other capability
       properties
     - No
     - Reef plans what the runtime serves, before it activates a version
     - What the runtime can serve. The defaults describe a runtime that serves the full weights of one model to one
       scenario. The docstring of ``InferenceRuntime`` lists each capability.
   * - ``client_apis``
     - No
     - Reef asks which model APIs it can accept
     - The APIs that a client can call: ``openai``, ``responses``, ``anthropic``. When the handler lists ``openai`` in
       its ``native_apis``, Reef converts the calls of the other APIs.
   * - ``retire_when_idle(url)``
     - No
     - The last route to an endpoint was withdrawn
     - Return true to release it after the last tracked call closes or at the stop deadline, whichever comes first.
       The deadline applies even if calls remain registered. The default waits for the deadline.
       Before enabling early release, upgrade every evaluation worker, deploy handlers with
       ``tracks_requests = True`` on every replica and let all calls and entire rollouts started by older versions finish.
       A rollout between calls can still issue another untracked request.
       To roll back, disable early release first and drain queued stops before restoring older versions.
   * - ``open``, ``adopt``, ``handler_for``, ``stop_serving``, ``release_unreferenced_artifacts``, ``shutdown``
     - No
     - The engine owner starts, takes over after a restart, releases what no route uses, and stops
     - See the docstring of each in ``contracts.py``

The arguments and results:

.. list-table::
   :header-rows: 1

   * - Name
     - Type
     - Meaning
   * - ``config``
     - ``Mapping[str, Any]``, or the dataclass of ``config_type()``
     - The settings of the runtime
   * - ``model_path``
     - ``str``
     - The model of the deployment
   * - ``environ``
     - ``Mapping[str, str]``
     - The environment variables of the process
   * - ``artifact``
     - ``Artifact``
     - The published version
   * - ``scenario``
     - ``str``, or ``None`` in ``activate_checkpoint``
     - The scenario of the version. ``activate_checkpoint`` gets it only when the runtime sets
       ``binds_per_scenario``.
   * - ``artifact_id``
     - ``str``
     - The ID of the version
   * - ``override``
     - ``Mapping[str, JsonValue]``
     - The scenario's own values, by field name
   * - Runtime load ID
     - ``str``
     - Your name for one load of weights. A runtime that loads weights makes a new one for each load.
   * - ``ServedArtifact``
     - Dataclass
     - ``artifact_id``; ``url``, an HTTP(S) base URL without credentials or query; ``model_name``, the name under which
       the engine at ``url`` answers

The handler has one abstract method, ``async inference(artifact, path, payload) -> dict[str, Any]``. ``path`` is the
route, such as ``/v1/chat/completions``. ``payload`` is the request body, and the result is the body of the answer.

**Errors:**

.. list-table::
   :header-rows: 1

   * - Raised by
     - Error
     - What Reef does
   * - ``RuntimeFactory.__call__``
     - ``TypeError`` from Reef, for a result that is no ``InferenceRuntime``
     - The process does not start
   * - ``activate_checkpoint``
     - Any error
     - The activation failed. Reef does not expect that the version before is still loaded.
   * - ``served_artifact``
     - The result ``None`` after an activation
     - The startup of the version fails
   * - ``serving_config``
     - ``ValueError`` for a field that the runtime does not have, or a value that the field does not take
     - Reef refuses the setting of the scenario
   * - ``apply_artifact_serving_config``
     - ``ValueError`` for a value that the version does not take
     - The startup of the version fails before anything that a route names changes. The earlier routes stay.
   * - ``inference``
     - ``UpstreamStatusError(message, status=...)``
     - The client gets that HTTP status

**Calls to a provider or a gateway.** A runtime of your own can return an ``HttpInferenceHandler``
(`reef/inference/http.py <../../reef/inference/http.py>`__) from ``inference_handler``. It sends each call to one
base URL. These arguments of its constructor control each call:

.. list-table::
   :header-rows: 1

   * - Argument
     - Default
     - What it does
   * - ``timeout_s``
     - 300 seconds
     - Limits the whole call, from the connection to the last byte of the answer
   * - ``connect_timeout_s``
     - ``None``: no limit of its own
     - Limits one attempt to open a connection, with TLS. A host with several addresses can get several attempts. The
       DNS lookup and the wait for a free connection of the pool do not count. After a timeout, the client gets a 504.
   * - ``stream_idle_timeout_s``
     - ``None``: no limit of its own
     - Limits the silence of an open stream. It counts after the response headers only, and never for a call without
       a stream: such a call is silent until the generation ends. Some providers send the headers before the first
       token, so set a limit above the longest wait for that token. After a timeout, the stream of the client ends with
       a connection error. When Reef converts the call to the dialect of the client, the stream ends with an error
       event of that dialect instead, and without its terminal event. A converted call that is silent before its
       first event gets a 504, and a call of an evaluation that is silent before its first bytes fails before its
       stream starts.
   * - ``allow_redirects``
     - ``True``
     - ``False`` refuses a redirect with a 502. No other address then gets the request and its headers.
   * - ``call_policy``
     - ``None``: each call starts at once
     - Decides when a call starts: an ``UpstreamCallPolicy``

``UpstreamCallPolicy.admit(artifact, path)`` returns an async context manager for one call. Reef enters it before the
call. Reef leaves it when the call ends: after the JSON answer, at the close of the stream, or after a failure. The exit
gets the error that ended the call, or none. This policy limits the calls that run at once
(`call_policy_plugin.py <../../tests/support/call_policy_plugin.py>`__):

.. code:: python

   class CallLimit(UpstreamCallPolicy):
       """Run at most ``limit`` calls at once, and refuse any other call with a 429.

       ``limit`` is an integer of 0 or more; 0 refuses every call. ``active`` is the number of calls in their scope,
       from 0 to ``limit``.
       """

       def __init__(self, limit: int) -> None:
           if limit < 0:
               raise ValueError("limit must be 0 or more")
           self.limit = limit
           self.active = 0
           # One handler can serve several event loops, in more than one thread.
           self.lock = threading.Lock()

       @asynccontextmanager
       async def admit(self, artifact: InferenceArtifact | None, path: str) -> AsyncIterator[None]:
           with self.lock:
               if self.active >= self.limit:
                   raise UpstreamStatusError(
                       f"the limit of {self.limit} concurrent calls is reached",
                       status=429,
                       retry_after_seconds=1.0,
                       limit=UpstreamLimit.RATE,
                   )
               self.active += 1
           try:
               yield
           finally:
               with self.lock:
                   self.active -= 1

- An error that the entry raises refuses the call, and Reef sends nothing. The client of this policy gets the 429 with
  ``Retry-After``. An evaluation waits and sends the call again, and fails it after a few refusals.
- An entry can also wait. Give the wait a limit, because ``timeout_s`` does not count it.
- Do not share an ``asyncio`` lock or semaphore among the calls: one handler can serve several event loops.
- Each process that builds your runtime has its own policy. With two inference replicas, this policy lets ``limit``
  calls run at once in each of them.

The ``request_headers`` argument takes an ``UpstreamRequestHeaders``. Reef asks it for the headers of each call, after
the policy admits the call. So ``headers(artifact, path)`` can return a fresh credential, and read
``REQUEST_SESSION_KEY`` or a context variable that your ``RequestAuthorizer`` set in ``authorize``. It must not block:
refresh the credential outside it.

**Setting.** The ``inference`` section of the deployment file, ``serve.yaml``, selects the runtime
(`serve-sglang.yaml <../../recipes/basic/examples/arithmetic/serve-sglang.yaml>`__):

.. code:: yaml

   inference:
     backend: sglang
     tensor-parallel-size: 1

.. list-table::
   :header-rows: 1

   * - Setting
     - Values
     - Default
   * - ``inference.serving``
     - ``engines``, ``trainer``, ``none``, or the reference of a ``RuntimeFactory``
     - ``engines`` when an engine setting is set, else the default of the training backend
   * - ``inference.backend``
     - ``sglang``, ``vllm``, ``none``
     - ``sglang``
   * - ``inference.remote``
     - ``components``, each with its ``url``, and the names of two token variables: the engines run on other
       hosts
     - Unset: the engines run on this host
   * - ``inference.upstream-url``, ``inference.upstream-api``, ``inference.upstream-api-key``
     - An HTTP provider, for a deployment that trains no weights. ``upstream-api`` is ``openai``, ``responses`` or
       ``anthropic``.
     - Unset
   * - ``inference.upstream-apis``
     - A list of the APIs that the provider answers. With ``openai`` in the list, Reef converts the calls of the other
       APIs to it. Without ``upstream-api``, Reef itself calls the provider in ``openai`` when the list has it, and else
       in the first entry.
     - Empty: each call goes to the provider unchanged
   * - ``inference.models``
     - Models outside Reef by name, for the ``src`` scripts of recipe rounds. Reef adds the key
     - Empty
   * - ``inference.serving-config``
     - The settings of a ``RuntimeFactory`` of your own
     - Empty

.. list-table::
   :header-rows: 1

   * - Built-in runtime
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - SGLang: ``inference.backend: sglang``
     - The GPUs of this host
     - ``reef-infra[sglang]``, and SGLang from the
       `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__
     - None
     - Serves full weights and PEFT adapters
     - Fake: `tests/inference/engines/sglang/ <../../tests/inference/engines/sglang>`__ runs CPU stand-ins for the engines.
       Real, opt-in: ``python -m tests.smoke.native_inference`` on a GPU host.
   * - vLLM: ``inference.backend: vllm``
     - The GPUs of this host
     - ``reef-infra[vllm]``, and vLLM in the GPU environment
     - None
     - Serves full weights only. One engine in each group: its GPU count equals its tensor parallel size.
     - Fake: `tests/inference/engines/vllm/ <../../tests/inference/engines/vllm>`__ answers vLLM's HTTP routes with a stand-in.
       Real, opt-in: ``python -m tests.smoke.native_inference`` on a GPU host.
   * - Remote GPU hosts: ``inference.remote.components``
     - A host that runs ``python -m reef.inference.remote``, with SGLang or vLLM
     - On that host: Reef and the engine
     - ``REEF_REMOTE_CONTROL_TOKEN``, ``REEF_REMOTE_INFERENCE_TOKEN``, with two different values
     - Full-weight versions serve in engine groups on any component with room; adapters on the first component
     - Fake: `test_remote_inference.py <../../tests/inference/test_remote_inference.py>`__ runs the component
       over HTTP, with stand-ins for the engines
   * - The training backend's own serving: ``inference.serving: trainer``
     - Tinker's sampler, or the Spindle service
     - ``reef-infra[tinker]``
     - ``TINKER_API_KEY``
     - Tinker's sampler: text messages only, no tools, and ``n`` is 1. It refuses other fields (400). A stream
       starts only after the whole reply exists.
     - Fake: `test_tinker_backend.py <../../tests/tinker_backend/test_tinker_backend.py>`__ replaces the Tinker
       SDK
   * - An upstream provider: ``inference.upstream-url``
     - An HTTP provider with the OpenAI, Responses or Anthropic API
     - None
     - ``inference.upstream-api-key``
     - Serves no trained weights: a deployment that trains weights refuses the upstream settings
     - Fake: `test_http.py <../../tests/inference/test_http.py>`__ answers as the provider
   * - Nothing serves: ``inference.backend: none``
     - No engine
     - None
     - None
     - Every model call is refused. The deployment trains on uploaded or imported data.
     - `test_null_inference.py <../../tests/inference/test_null_inference.py>`__ needs no external service

**Minimal example.** The test double of the repository
(`training_deployment.py <../../tests/support/training_deployment.py>`__):

.. code:: python

   class LocalServingFactory(RuntimeFactory):
       """Build the deployment's own serving runtime (``inference.serving: trainer``)."""

       kind = "tests.support.training_deployment:LocalServingFactory"

       def __call__(self, config, model_path, environ):
           return StubInferenceRuntime(model_path=model_path)

The deployment file names the factory by its reference
(`weights.yaml <../../tests/contributing/data/production_interfaces/weights.yaml>`__):

.. code:: yaml

   inference:
     # The serving runtime: a RuntimeFactory class. The factory gets serving-config as its config.
     serving: tests.support.training_deployment:LocalServingFactory
     serving-config:
       replicas: 2

**Guarantees and limits.**

- Reef has no serving runtime for Modal, and none for another hosted GPU service. A deployment serves on its own GPU
  hosts, on Tinker's sampler, on Spindle, or on an upstream provider.
- Reef's engines serve versions on ``sglang`` and ``vllm`` only: a deployment that serves with ``engines`` refuses
  another ``inference.backend``. Another engine needs a ``RuntimeFactory``.
- No test of CI loads weights into a real engine. The checks with real engines are opt-in.
- Serving the adapters of Tinker on SGLang (``training.backend: tinker`` with ``inference.backend: sglang``) is
  tested with a stand-in engine only.

Training backend
----------------

**What it does.** It runs each training job on a framework or a hosted service, and saves the checkpoints that
become versions.

- ``reef serve`` calls the deployment class once, before it starts a process.
- The training service builds the training component. For each job it calls ``check_job``, then ``submit``, and
  then ``status`` until the job ends.
- The other services read only the backend's facts.

**Base class.** A backend is three classes: the deployment class that ``training.backend`` names
(`reef/train/deployment.py <../../reef/train/deployment.py>`__), a factory, and the training component that the
factory builds (`reef/train/component.py <../../reef/train/component.py>`__).
``InProcessTrainingDeployment`` writes ``prepare`` and ``component_config`` for a backend that runs in the Reef
process: the subclass names only its factory.

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - Called when
     - Returns
   * - ``TrainingDeployment.prepare(config, settings)``
     - Yes
     - ``reef serve`` reads the deployment file, before it starts a process
     - The processes that the Reef server depends on; an empty tuple for a backend that runs in the Reef process
   * - ``TrainingDeployment.component_config(settings)``
     - Yes
     - A Reef process builds the component or reads its facts
     - The config of the component. Its ``type`` is the reference of the factory. It names no algorithm:
       each job's ``objective`` parameter names the algorithm that trains it.
   * - ``trains_scenario_models``, ``configured_model(settings)``
     - One of the two
     - ``reef serve`` reads the deployment file
     - Whether the backend trains the model that each scenario names; else the one model that its training options
       name, such as Spindle's ``base``. ``reef serve`` refuses a backend that does neither.
   * - ``default_serving``, ``trainer_serving_config(settings)``, ``engine_weights(settings)``
     - No
     - Reef selects the serving of a deployment that names none
     - ``engines`` or ``trainer``; the config of the backend's own serving runtime; how engines get weights
   * - ``requires_local_model``, ``supports_teacher_engine``, ``http_environment(settings)``
     - No
     - ``reef serve`` reads the deployment file and starts the Reef server
     - Whether the host needs the model on disk (default ``True``); whether the backend runs the ``teacher``
       engine (default ``False``); the variables of the Reef server process (default none)
   * - ``TrainingComponentFactory.__call__(config, model_path, environ)``
     - Yes
     - The training service starts
     - The ``TrainingComponent``
   * - ``TrainingComponentFactory.facts(config, model_path, environ)``
     - Yes
     - Any service needs the backend's name, artifact format or start rules
     - A ``TrainingBackendFacts``. It builds no component and makes no network call.
   * - ``TrainingBackendFacts.name``, ``artifact_format``, ``shares_scenarios``, ``concurrent_jobs``,
       ``parameters_schema(kind)``
     - Yes
     - Control and inference read what the backend is, without its component
     - What the backend is. The component holds equal facts as ``TrainingComponent.facts`` and states these
       only there. The four values without arguments are data, not methods: the facts class sets each as a class
       attribute, or when it makes a value
   * - ``TrainingBackendFacts.default_start_inputs``, ``default_start()``, ``start_files``,
       ``check_root_start(root)``, ``check_import_start(artifact_dir)``
     - Yes
     - Control makes the root version of a new scenario, and checks a start before a job trains from it
     - The files and the inputs of a new scenario's start; the files that the checks read (data, as ``name``
       is). A check raises exactly when the component's ``root_start`` or ``import_start`` would raise
   * - ``TrainingComponent.facts``
     - Yes
     - Reef reads what the backend is and what its checkpoints hold
     - The ``TrainingBackendFacts`` of the component's settings, which the component gets when it is made
       (``super().__init__(facts)``)
   * - ``TrainingComponent.submit(job)``, ``status(job_id)``, ``cancel(job_id)``
     - Yes
     - The training service runs a job, polls it, and stops it
     - ``status`` returns a ``JobStatus`` with the state and the saved checkpoints in increasing step order.
       A new checkpoint can appear before one reported on an earlier poll. The last poll must include all steps.
   * - ``TrainingComponent.accepted_job(job_id)``
     - No
     - Before control's trainer submits a job
     - The ``JobPayload`` of the job that the component accepted under this ID, or ``None``. Control's queue implements
       it, so the component of a backend keeps the default, ``None``
   * - ``TrainingComponent.run_scope``
     - No
     - Another worker takes a job that this worker lost, and this worker decides whether to cancel its local run
     - The same string for each worker that reaches the same runs, across hosts and restarts; a different string
       only for independent runs. The default, ``None``, keeps a run whose owner the component cannot tell.
       ``LocalJobComponent`` gives one ID for each jobs directory.
   * - ``TrainingComponent.import_start(artifact_dir)``
     - Yes
     - A trainer starts training from a version (``train-from``)
     - The start that later jobs train from
   * - ``TrainingComponent.check_draft(draft)``
     - No
     - Before Reef writes the data of a training request, which can take half an hour
     - The modalities that the job can train on. ``draft`` is a ``JobDraft``: ``job_id``, ``scenario``, ``parameters``
       and ``sample_kind``. Reef stops the write at the first sample with another modality; a raise refuses the job.
       The default returns ``TrainingBackendFacts.modalities``. A backend whose jobs name a training image checks the
       image and the parameters here. ``check_job`` still checks the whole job
   * - ``TrainingComponent.check_job(job)``
     - No
     - Before a job enters the queue
     - Nothing; a raise refuses the job, and the job uses no sample. A backend that cannot apply the job's
       ``algorithm_options`` parameter, the options of the job's algorithm, refuses the job here
   * - ``TrainingBackendFacts.builtin_algorithms``
     - Yes
     - A recipe run starts
     - Data, as ``name`` is. The names that a job's ``objective`` can give, such as ``sft`` and ``tttd``: the names of
       the table that the component resolves an objective with. Reef compares ``permissions.objectives`` of
       ``recipe.yml`` with them, and refuses to start a recipe that names another objective (400). ``None`` for a
       backend whose names depend on each job: Reef then checks no name at the start, and ``check_job`` checks each
       job's objective
   * - ``TrainingBackendFacts.algorithm_backend``
     - No
     - The backend runs algorithm classes beside its built-in ones
     - The kind of algorithm class that the backend runs, the ``backend`` key of a ``WeightAlgorithm``: ``slime``, or
       ``tinker`` for Tinker and Spindle. The default, ``None``, is a backend that runs only its built-in algorithms
   * - ``TrainingBackendFacts.job_defaults(kind)``
     - No
     - Before each job of that kind is submitted
     - The backend's own default parameters of a job of that kind. Reef puts them under the job's parameters, so
       a job's parameters name every value that trains it, and leaves them out of the job's ID. The default
       declares none

When a job's parameters can name something that changes later, such as a preset, the component also subclasses
``JobParameterResolver``. Its ``resolved_parameters(job)`` returns all parameters with each name replaced by the exact
value, for example the revision of the preset. Reef calls it in the check that accepts the job, before ``check_job``, and
queues the job with the result, so a retry or another worker trains the same values. The result must pass
``parameters_schema``, so the schema admits both forms. The job listing shows it under ``parameters``, and the
names that the user sent under ``request.parameters``, so put no credential in it. A worker that cannot run a resolved value
must refuse the job in ``submit``. ``check_draft`` still gets the names. Upgrade Data and then control before you
start a training service with such a component. An older Data Service refuses the answer, and the training request fails.
An older control ignores the answer, and the job keeps its names, as a job that is in the queue already does.

For work that survives a worker restart, subclass ``RecoverableTrainingComponent``. Give every
worker that can recover the same attempts a stable, non-secret ``run_scope``. Upgrade control,
Data and all workers sharing a coordination database before enabling the component. The database
adds a ``training_stop`` table. Existing local components need no change. A worker without access
to the coordination store cannot enable this protocol.

The jobs worker records a ``TrainingAttempt`` before calling ``submit_attempt(job, attempt)``.
Use its job ID, creation sequence and attempt number together in the backend's namespace.
A handoff within one scope leaves the run available for adoption. On success Reef clears
only the completed attempt's dispatch and requests stops for its predecessors. This releases
any run the successor left behind when it started fresh. If the successor adopts the run,
transfer ownership atomically so a predecessor's stop cannot reach the successor. Fence late
submissions and continue reporting status by job ID.

Cancellation ends the queue item immediately. It also makes the possible dispatches due for
``stop_attempt(attempt)``, even after queue retention. This call can race submission and repeat
after success. Block any delayed submission, stop the attempt and release its resources before
returning ``True``. Return ``False`` on uncertainty. Use a bounded backend timeout. Failures retry
after one second, doubling to a minute.

On a checkpoint refusal during training, the jobs worker requests a durable stop and logs
the start of a five-second wait. If the stop worker confirms termination in time, the jobs
worker collects the attempt's records. Keep them available to ``job_records`` after releasing
resources. Otherwise the job fails with the refusal and a message that records were skipped,
freeing the training slot. Stop delivery continues independently until confirmed, including
after worker replacement. Late confirmation does not add records to the failed job.

The health counters ``training_stops_pending`` and ``training_stops_repeated`` exclude running
jobs whose stop has yet to be requested. To retire a backend scope, first stop submitting new
work to it. Finish or cancel every outstanding job while a compatible worker is still running.
Then wait for ``training_stops_pending`` to reach zero before stopping the last compatible worker.
The worker counts the stops in each of its rounds, and ``GET /healthz`` of the training service reports
the last count. Accept the zero only when ``training_stops_age_seconds`` is shorter than the time from the
end of the last job to the moment when you sent the request. The counters are null before the first count and after one that failed. While a count or a stop hangs, they keep
their last values and the age grows.

The arguments and results:

.. list-table::
   :header-rows: 1

   * - Name
     - Type
     - Meaning
   * - ``config`` of ``prepare``
     - ``dict[str, Any]``
     - The configuration of the deployment. ``prepare`` can write values of its processes into it.
   * - ``settings``
     - ``Mapping[str, Any]``
     - The settings of the deployment, by field name of ``ServiceSettings``, such as ``training_backend_options``
   * - ``config``, ``model_path``, ``environ`` of the factory
     - The dataclass of ``config_type()`` or a mapping; ``str``; ``Mapping[str, str]``
     - The config that ``component_config`` returned, the model of the deployment, and the environment variables
   * - ``kind``
     - ``str``
     - The kind of the samples of a job: ``trajectory`` or ``task``
   * - ``root``
     - ``ScenarioRoot``
     - The first version of a scenario. ``root.local_directory()`` gives its files.
   * - ``artifact_dir``
     - ``Path``
     - The files of a published version. Reef can remove the directory later, so ``import_start`` copies what it
       needs.
   * - ``job``
     - ``TrainingJob``
     - One job (below)
   * - ``job_id``
     - ``str``
     - The ID of a job

``TrainingJob``, which ``check_job`` and ``submit`` get:

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Meaning
   * - ``job_id``
     - ``str``
     - The ID. A retry of the same job has the same one. A training request has one job ID for each component
   * - ``backend``
     - ``str``
     - The name of the backend
   * - ``scenario``
     - ``str``
     - The scenario whose trainer submits the job
   * - ``start``
     - ``str``
     - What the job trains from: a start that ``import_start`` or ``root_start`` returned, or the ``path`` of a checkpoint
   * - ``data``
     - ``JobDataRef``
     - The job data directory (below)
   * - ``parameters``
     - ``Mapping[str, Any]``
     - The JSON parameters, such as ``objective`` and ``algorithm_options``
   * - ``request_id``, ``component``, ``previous_job_id``, ``train_from_artifact_id``, ``model``
     - ``str | None``
     - The training request, the component of the scenario, the job before, the version that gave the start, and the
       model. ``None`` when the job has none.

``JobStatus``, which ``status`` returns:

.. list-table::
   :header-rows: 1

   * - Field
     - Type
     - Meaning
   * - ``job_id``
     - ``str``
     - The job
   * - ``state``
     - ``str``
     - ``running``, ``finished`` or ``failed``
   * - ``checkpoints``
     - ``tuple[SavedCheckpoint, ...]``
     - The checkpoints so far, in increasing order of ``step``. Each has ``step``; ``path``, the directory from which a
       later job can start; ``artifact_path``, the directory that Reef publishes as a version; and ``metrics``.
   * - ``metrics``
     - ``Mapping[str, Any]``
     - JSON metrics of the job
   * - ``error``
     - ``str | None``
     - Why the job failed: a text exactly when ``state`` is ``failed``

A finished job without checkpoints makes no version.

**Errors:**

.. list-table::
   :header-rows: 1

   * - Raised by
     - Error
     - Meaning
   * - ``check_draft``, ``check_job``, ``submit``
     - ``ValueError``
     - The backend refuses the job, for example its parameters. ``submit`` then records nothing.
   * - ``submit``
     - ``JobCheckPendingError``
     - Another process has not checked the job yet. Reef submits the same job again.
   * - ``submit``
     - ``RuntimeError``
     - The component is closed
   * - ``submit``
     - Any other error
     - The component may have the job or not, so the caller submits the same job again. Control's trainer does so for
       10 minutes after the first error, and then fails the training request. The training worker, which gives a
       queued job to the backend's component, does not use this time: the error ends its attempt at the job.
   * - ``status``
     - ``KeyError``
     - The component never got this job
   * - ``import_start``, ``check_import_start``, ``check_root_start``
     - ``ValueError``
     - The backend cannot start from these files

``cancel`` of a job that is unknown or has ended does nothing, and so does a second ``submit`` of one job ID. After a
restart, the component continues each job that has not ended, or reports it as failed.

**Job data.** ``TrainingJob.data`` names the job data directory of the job: its samples, in job order. A
component that trains in the Reef host reads ``job.data.read()``. A component that runs the job elsewhere copies
``job.data.uri`` there, and reads the files itself. The directory does not change after Reef writes it. Format 2
holds two files, and no file of a task:

.. list-table::
   :header-rows: 1

   * - File
     - Content
   * - ``job.json``
     - One JSON object with exactly four keys. ``format`` is the integer 2. ``key`` is the key of the samples:
       64 lowercase hexadecimal characters. ``sample_count`` is the number of lines of ``samples.jsonl``.
       ``kind`` is ``"trajectory"``, ``"task"``, or ``null`` for a job without samples.
   * - ``samples.jsonl``
     - One JSON object for each sample, one sample on each line, in job order. All samples have the same kind. A
       task line has no ``task_path``. Its ``files`` holds ``partition`` and ``digest``, the name of the task's
       directory in the task file store, and ``name``, the name of that directory.

For example, a job of one task:

.. code-block:: json

   {"format": 2, "key": "44867c1b22143c7def79ebf0aa6fecd892c818f8f8087bb49e1131f51df30680", "sample_count": 1, "kind": "task"}

.. code-block:: json

   {"kind":"task","source_agent_record_ids":[],"metadata":{},"files":{"partition":"data/team-a","digest":"50d858e0985ecc7f60418aaf0cc5ab587f42c2570a884095a9e8ccacd0f6545c","name":"add"}}

The key is the SHA-256 of the lines in order. Each line adds the bytes of its object as Python's
``json.dumps(line, sort_keys=True, separators=(",", ":"))`` writes them: no space between tokens, sorted keys,
and a ``\u`` escape for each character that is not ASCII. Two jobs of the same samples have the same key, so they
share one directory.

A job that trains a trajectory more than once has format 3. ``samples.jsonl`` holds each trajectory once, and the line
of a trajectory that trains ``n`` times, 2 or more, has the key ``"repeat": n``. ``job.json`` has the integer 3 as
``format`` and a fifth key, ``line_count``, the number of lines. Its ``sample_count`` counts each time that a trajectory
trains. A component that reads the files itself must check ``format``. With Reef's own functions,
``job_data_rows`` gives each line once with its ``repeat``, so that a component converts it once and repeats it by index.
``job_data_samples`` and ``read_job_data`` give a trajectory as often as it trains.

A job with a trajectory that holds an image has format 4. ``job.json`` has the integer 4 as ``format`` and always has
``line_count``, and a line can have ``repeat`` as in format 3. Each image that trains is a base64 ``data:`` URI in the
``source.path`` of its ATIF part. A component must train on the images of a trajectory, leave the trajectory out, or
refuse the job. It must not train on the text without the image. ``trained_turns`` raises ``ValueError`` for a
trajectory with an image, unless the caller sets ``keep_images``. The protocol of the training job defines
the modalities, ``text`` and ``image``, in ``reef.protocol.training.modalities``. ``reef.protocol.training.images`` says
which images can train. ``TrainingJob.data.modalities`` is what the job's data holds, and
``TrainingBackendFacts.modalities`` is what the backend's jobs can train on: ``text`` alone by default. With ``image``,
control accepts trajectory items with images. Reef refuses a job with another modality before the backend gets it. A
backend whose jobs name a training image refuses, in ``check_job``, a job with a modality that its image does not
state, and returns the modalities of the image from ``check_draft``, so that Reef stops before it writes the whole
data.

``reef.plugins.training_backend`` reads the format without a data store:

- ``job_header(directory)`` returns the header as a ``WrittenJobData``. It raises ``ValueError`` for another format,
  a missing or an extra key, a count that is a bool or negative, a key that is not 64 lowercase hexadecimal
  characters, or another kind.
- ``job_tasks(directory)`` returns a ``JobTask`` for each task, in job order. ``JobTask.name`` is one path
  component: not empty, not ``.`` or ``..``, and with no ``/``, ``\`` or NUL character.
- ``verify_job_data(directory)`` reads ``samples.jsonl`` one line at a time. It raises ``ValueError`` when the
  number of lines or the key differs from the header. Call it after you copy a directory across storage. Reef's own
  reads do not call it.

The place of a task's files in your copy of the task file store is your choice. This test keeps each partition in
one directory, ``mount``
(`tests/storage/test_job_data.py <../../tests/storage/test_job_data.py>`__):

.. code:: python

   header = verify_job_data(copy)
   task_directories = [mount / task.files.digest / task.name for task in job_tasks(copy)]

**Checkpoint files of a training image.** A backend and its image can opt into the version 1 checkpoint
format in ``reef.plugins.training_backend``. Give each job its own root and each attempt a fresh directory
``<root>/<step>/<attempt_id>/``. Sync the step directory and each parent in which you created a directory.
Finish writing and syncing the shards and leave them immutable. For each shard
record a ``CheckpointFile(relative_path, size_bytes, sha256)`` with the lowercase SHA-256 of its bytes.
Use slash-separated relative names. The directory path and the files must be free of symlinks.

In this example, ``attempt`` ends in ``7/run-a``, and ``files`` is the tuple of files the image wrote
(`tests/storage/test_checkpoint_manifest.py <../../tests/storage/test_checkpoint_manifest.py>`__).

.. code:: python

   manifest = CheckpointManifest(1, "job-1", "run-a", 7, files, {"seed": 10})
   marker = write_checkpoint_atomic(attempt, manifest)
   verified = verify_checkpoint(attempt)
   if verified.job_id != "job-1":
       raise ValueError("wrong training job")

The writer verifies the listed files, syncs their directories up to the attempt directory and publishes
``manifest.json`` last. It needs a POSIX filesystem with
hard links and directory sync. A second publication raises ``FileExistsError``. The JSON object holds
``schema_version``, ``job_id``, ``attempt_id``, ``step``, a nonempty list of ``files``, and a ``metadata`` object.
The manifest may use up to 16 MiB. Only the listed files belong to the checkpoint.

Before reporting success or resuming, call ``verify_checkpoint`` on the destination and check its job ID.
This checks the step and attempt against the directory, streams each file to check its size and digest, and
checks that a ``.safetensors`` header fits in its file. It does not load tensors or validate their shapes.
Treat a missing marker, any ``ValueError`` or any ``OSError`` as an unusable attempt.
If the final directory sync fails, another reader may already see a valid marker. A retry at the same
path then raises ``FileExistsError``. Keep the source files and use a fresh attempt directory.
Seeing the marker alone cannot establish that it will survive a restart.

**Setting.** In the deployment file, ``serve.yaml``, ``training.backend`` names the backend, and
``training.options`` holds its options (`tutorials/tinker/serve.yaml <../../tutorials/tinker/serve.yaml>`__):

.. code:: yaml

   training:
     backend: tinker
     ready-timeout: 1800
     timeout-s: 1800
     options:
       state-dir: ${REEF_TINKER_STATE_DIR}/tinker
       lora-rank: 32

``training.backend`` takes a built-in name, a reference, or the name of an entry point of the group
``reef.training_backends``. `Train with Tinker <../user-guide/production.rst#train-with-tinker>`__ has the options of
the two hosted backends.

.. list-table::
   :header-rows: 1

   * - Built-in backend
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - ``slime``
     - Your GPUs, on the Ray cluster that Reef starts or on yours at ``training.ray-address``
     - The `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__,
       with ``reef-infra[slime]``
     - None
     - One job at a time: the scenarios take turns on the training GPUs. Trains all parameters or LoRA.
     - Fake: `tests/slime_backend/ <../../tests/slime_backend>`__ replaces the GPU workers. Real runs on GPUs
       are in the results of the examples, such as `SAO <../../recipes/sao/README.md>`__ and
       `TTT-Discover <../../recipes/tttd/README.md>`__.
   * - ``tinker``
     - The Tinker service. The Reef host needs no GPU.
     - ``reef-infra[tinker]``
     - ``TINKER_API_KEY``
     - LoRA only. Its built-in algorithms are ``sft``, ``group_mean_baseline`` and ``tttd`` (TTT-Discover). Refuses a
       job with ``algorithm_options``.
     - Fake: `tests/tinker_backend/ <../../tests/tinker_backend>`__ replaces the Tinker SDK. Real, opt-in:
       `tutorials/tinker/smoke.py <../../tutorials/tinker/smoke.py>`__ trains one step, needs Docker, and
       costs Tinker credits.
   * - ``spindle_full``
     - A Spindle service that you deploy on Modal
     - ``reef-infra[tinker]`` and ``reef-infra[modal]``
     - The Spindle key in ``TINKER_API_KEY``, ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``, ``HF_TOKEN``
     - All parameters of one base model, ``training.options.base``, which the scenarios share. Each job pays for
       the GPU startup and the export. Refuses a job with ``algorithm_options``, as Tinker does.
     - Fake: `test_spindle_full.py <../../tests/spindle_backend/test_spindle_full.py>`__ replaces the SDK, Modal
       and the Hugging Face Hub

**Minimal example.** The test double of the repository runs in the Reef process
(`training_deployment.py <../../tests/support/training_deployment.py>`__). Its factory:

.. code:: python

   class LocalFactory(TrainingComponentFactory):
       kind = "test-local"

       def config_type(self):
           return Options

       def facts(self, config, model_path, environ):
           return LocalFacts()

       def __call__(self, config, model_path, environ):
           return LocalRuntime(config, model_path)


   component_factory = LocalFactory()

Its deployment class:

.. code:: python

   class LocalDeployment(InProcessTrainingDeployment):
       """A training backend that serves its own snapshots by default, as Tinker does."""

       component_type = "tests.support.training_deployment:component_factory"
       default_serving = "trainer"
       # Each scenario names the model that it trains.
       trains_scenario_models = True

       def trainer_serving_config(self, settings):
           return {"type": LocalServingFactory.kind}

The deployment file names the deployment class by its reference
(`weights.yaml <../../tests/contributing/data/production_interfaces/weights.yaml>`__). ``training.options`` are the
fields of the dataclass that the factory's ``config_type`` returns, with a hyphen for each underscore:

.. code:: yaml

   training:
     # The training backend: a TrainingDeployment class.
     backend: tests.support.training_deployment:LocalDeployment
     options:
       lora-rank: 8

**Guarantees and limits.**

- Reef has no training backend that runs on Modal, on AWS or on Google Cloud by itself. ``spindle_full`` trains on a
  Spindle service that you deploy on Modal yourself.
- No test of CI trains on a GPU or calls the Tinker service. The TTT-Discover recipe states that its Tinker backend
  has no measured results.
- An algorithm with its own loss needs one class for each backend
  (`Write an algorithm <write-an-algorithm.rst>`__). The built-in ``sft`` and ``tttd``
  algorithms have a class for Slime and a class for Tinker. ``slime_dataset``, ``sao``, ``sdft``, ``opd``,
  ``opsd``, ``sdpo`` and ``openclawrl`` have a class for Slime only, and ``group_mean_baseline`` for Tinker only.

Activation rule
---------------

**What it does.** It decides whether a version serves when no recipe round decides it: a version that a training job
of `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__ made. It serves at once, after its
evaluation, or only when a person activates it. Control asks the rule at two moments:

#. A training job publishes a version. When the rule answers yes, inference loads the version.
#. An evaluation of a version finishes. When the rule answers yes, control activates the version.

The rule alone decides, for a harness as for weights: what a version changes plays no role. A recipe round decides
which of its own versions serves (`Decide which version serves <write-a-recipe.rst#decide-which-version-serves>`__), and
the rule has no effect on it.

**Base class.** None to subclass: a scenario takes a built-in rule only. A client sets the rule, and a client must not
choose the code that the service imports. For a decision of your own, give the recipe `tests
<../user-guide/recipes/recipe-scripts.rst#the-tests-script>`__: a script that picks the version that serves.

**Setting.** ``activation`` of the scenario, set with `POST /reef/scenarios/{scenario}/update
<../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. ``module`` names the rule, and
``config`` holds its settings:

.. code:: bash

   curl -sS "$REEF_URL/reef/scenarios/demo/update" \
     -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
     -d '{"activation": {"module": "never"}}'

``{"activation": null}`` restores the default, ``always``.

.. list-table::
   :header-rows: 1

   * - Built-in rule
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - ``always`` (default)
     - Control
     - None
     - None
     - Takes no config
     - `test_activation_rules.py <../../tests/evaluation/test_activation_rules.py>`__ needs no external service
   * - ``never``
     - Control
     - None
     - None
     - A person sets what serves, with ``served`` of ``POST /reef/scenarios/{scenario}/update``
     - `test_activation_rules.py <../../tests/evaluation/test_activation_rules.py>`__ needs no external service
   * - ``evaluated``
     - Control, after the evaluation service scored the version
     - None
     - Those of the `sandbox <#sandbox>`__ of the evaluation
     - Activates a version whose mean score is at least ``config.min_mean_score``, which is required. With
       ``config.min_scored_share``, from 0 to 1, at least that share of the rollouts must also have a score. The
       default, 0, sets no limit. The rule needs the scenario setting ``artifact_evaluation``, which says how to
       evaluate each new version.
     - Fake: `test_artifact_evaluations.py <../../tests/api/test_artifact_evaluations.py>`__ runs the
       evaluations with a stand-in for the sandbox

**Errors.** Reef refuses the update (400) for a rule that is not built in, for a config that the rule cannot use, and
for ``evaluated`` without ``artifact_evaluation``.

**Guarantees and limits.**

- The rule decides from the version alone: its component and one evaluation. It reads no record, no training
  metric and no earlier version.
- An evaluation whose harness is an item of the data store activates nothing.

`Hold new versions back <../user-guide/operate.rst#hold-new-versions-back>`__ sets each rule step by step.

Sandbox
-------

**What it does.** It runs a task away from the Reef process. Two services start sandboxes:

- The evaluation service runs each rollout of an evaluation, and each round of a `recipe directory
  <../user-guide/recipes/recipe-directory.rst>`__, in one Harbor environment: Docker, E2B or Modal
  (``sandbox.tasks``). With ``sandbox.recipe-rounds``, it runs the whole Harbor run of each round in one cloud sandbox.
- The training service runs harness jobs on a program executor: the runs with which a method tries a harness
  (``sandbox.harness-runs``), and the coding agent of a method, such as ``reefine`` (``sandbox.harness-agent``).

**Base class.** A cloud sandbox provider is a subclass of ``RemoteExecutor`` and one of ``RemoteSession``
(`reef/execution/sandbox/remote.py <../../reef/execution/sandbox/remote.py>`__). Import them from
``reef.plugins.sandbox``. The base classes copy the files, open the tunnel to the Reef host and close the sandbox. The subclasses write the provider's calls.

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - Called when
     - Returns
   * - ``RemoteExecutor.from_config(section, environ)``
     - Yes
     - Reef starts. ``section`` holds the options that ``provider_options`` names, with ``forward_ports`` and
       ``env_from``.
     - The executor
   * - ``RemoteExecutor.preflight()``
     - Yes
     - Reef starts, so that a provider that cannot run fails the startup
     - Nothing; a raise stops the startup
   * - ``RemoteExecutor.open()``
     - Yes
     - A run starts
     - A ``RemoteSession``: one running sandbox
   * - ``RemoteExecutor.has_image()``, ``with_program(program, binary)``
     - Yes
     - Reef binds the executor to the program that it runs
     - Whether the image is known; the executor with an image built for the program
   * - ``RemoteExecutor.reap()``
     - Yes
     - Before the first sandbox of a process, to stop the sandboxes that an earlier run of the deployment left
     - The count of stopped sandboxes
   * - ``RemoteSession.write_file``, ``read_file``, ``run``, ``start``, ``public_url``, ``stop``
     - Yes
     - During a run: the base class copies the files, starts the relay and stops the sandbox with them
     - See the block below
   * - ``RemoteSession.launch(argv, *, root, workspace, env, timeout, ...)``
     - Yes
     - Each process of a run
     - A ``ProcessOutcome``. The provider runs the process in a bubblewrap jail (``protected_command``).
   * - ``RemoteExecutor.limits_network``
     - For ``sandbox.recipe-rounds``
     - Reef reads the section: True says that the next three methods work
     - A class attribute, False by default
   * - ``RemoteSession.limit_network(hosts)``
     - With ``limits_network``
     - The image of a recipe round is built, and before a script starts
     - Nothing. From then on, the sandbox reaches only ``hosts``, or no internet without them; a raise ends the round
   * - ``RemoteSession.execute(command, *, env, timeout)``
     - With ``limits_network``
     - Each command of a recipe round, such as the image's build and Harbor
     - A ``ProcessOutcome`` with the last 1 MiB of each output stream. The command runs as root, outside the jail, with
       the variables of ``env``. The provider kills it after ``timeout`` seconds.
   * - ``RemoteSession.read_stream(path)``
     - With ``limits_network``
     - A recipe round ended: ``read_tree`` copies Harbor's jobs directory with it
     - The bytes of a sandbox file, piece by piece
   * - ``RemoteSession.tunnel_headers()``
     - No
     - Reef opens the tunnel
     - The headers that the provider requires at a public address; none by default

The session's abstract methods, as the base class declares them:

.. code:: python

   @abstractmethod
   def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
       """Write ``data`` to ``path`` in the sandbox."""

   @abstractmethod
   def read_file(self, path: str) -> bytes:
       """The bytes of ``path`` in the sandbox."""

   @abstractmethod
   def run(self, command: str, *, as_root: bool = False) -> None:
       """Run the shell ``command`` in the sandbox to its end; raise when it fails."""

   @abstractmethod
   def start(self, command: str, *, as_root: bool = False) -> None:
       """Start the shell ``command`` in the sandbox and return while it runs."""

   @abstractmethod
   def public_url(self, port: int) -> str:
       """The ``https`` address at which the provider exposes the sandbox's ``port``."""

   @abstractmethod
   def stop(self) -> None:
       """Stop the sandbox."""

A provider's ``open`` starts the relays with ``RemoteSession.forward_all(ports)``. It starts several ports at the same
time, so these methods must accept calls from several threads.

``launch`` gets these arguments:

.. list-table::
   :header-rows: 1

   * - Argument
     - Type
     - Default
     - Meaning
   * - ``argv``
     - ``Sequence[str]``
     - Required
     - The program and its arguments
   * - ``root``
     - ``Path``
     - Required
     - The directory of the run on the Reef host. The session copies it into the sandbox.
   * - ``workspace``
     - ``Path``
     - Required
     - The working directory, inside ``root``
   * - ``env``
     - ``Mapping[str, str]``
     - Required
     - The variables of the process. The explicit environment of the deployment goes over them.
   * - ``timeout``
     - ``float``
     - Required
     - Seconds. Kill the whole process tree when they pass.
   * - ``writable_paths``, ``readonly_paths``
     - ``Sequence[Path]``
     - ``()``
     - More paths that the process can write or read

It returns ``ProcessOutcome(exit_code: int, stdout: str, stderr: str)``. The arguments of the executor's methods:
``section`` is a ``Mapping[str, object]``, ``environ`` a ``Mapping[str, str]``, ``program`` the ``SandboxProgram`` to
run, and ``binary`` the ``str`` name of its executable in the image.

**Errors:**

.. list-table::
   :header-rows: 1

   * - Error
     - Raise it when
   * - ``SandboxUnavailableError``
     - The provider cannot run on this host, or an option is wrong. Raised in ``preflight``, it stops the startup.
   * - ``ProgramLaunchError``
     - The process did not start
   * - ``ProgramTimeoutError``
     - The process ran longer than ``timeout``

**Setting.** The ``sandbox`` section of the deployment file, ``serve.yaml``, has one subsection for each purpose.
Each subsection names a ``provider``:

- ``sandbox.tasks.provider`` is the Harbor environment of the evaluations and the recipe rounds (default ``docker``).
  An evaluation can name another in its request: ``"sandbox": "e2b"`` in the body of
  ``POST /reef/scenarios/{scenario}/evaluations``.
- ``sandbox.harness-runs`` is the sandbox of the runs of a harness job (default ``none``), with the provider's
  options beside ``provider``
  (`harness.yaml <../../tests/contributing/data/production_interfaces/harness.yaml>`__):

.. code:: yaml

   sandbox:
     harness-runs:
       # Where the runs of a harness job execute: none, host, e2b, modal, or a RemoteExecutor class.
       provider: tests.support.remote_sandbox_plugin:StandInRemoteExecutor
       # The provider's options: its from_config gets them.
       region: eu

- ``sandbox.harness-agent`` selects the sandbox of the coding agent in the same way. It takes ``host``, ``none``,
  ``e2b``, ``modal`` or a class reference. Unset, it is the host's sandbox, where the host has one.

- ``sandbox.recipe-rounds`` gives each recipe round a cloud sandbox of its own (`Run each round in a one-time sandbox
  <../user-guide/production.rst#run-each-round-in-a-one-time-sandbox>`__). It takes ``e2b`` or a class reference. The
  class sets ``limits_network`` to True, and its sessions implement the three methods that this needs. Its image holds
  Docker and Harbor (`docker/Dockerfile.recipe-round <../../docker/Dockerfile.recipe-round>`__): the section must set
  the option that ``image_option`` names. ``from_config`` gets the options of ``provider_options`` only: the section
  refuses ``forward_ports`` and ``env_from``. A stop of the round, or its time limit, closes the session from another
  thread while a call still waits, so ``stop`` must work then.

One evaluation process holds ``evaluation.max-sandboxes`` sandboxes at once (4 by default), in any environment.

.. list-table::
   :header-rows: 1

   * - Built-in sandbox
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - ``docker``: tasks
     - The Docker daemon of the host of the evaluation service
     - None
     - None
     - Builds the image of each task on that host
     - Fake: `test_rollout_worker.py <../../tests/evaluation/test_rollout_worker.py>`__ runs each rollout with
       a stand-in for the task run. The tests start no container.
   * - ``e2b``: tasks, harness runs, harness agent
     - E2B sandboxes
     - ``reef-infra[e2b]``
     - ``E2B_API_KEY``
     - A task with several Compose services needs an AgentENV deployment. For a harness: E2B grants a sandbox
       one hour at a time, and Reef renews it; ``egress_hosts`` and ``limits`` are refused.
     - Fake: `test_e2b_executor.py <../../tests/harness/test_e2b_executor.py>`__ and
       `tests/sandbox/ <../../tests/sandbox>`__. Real, opt-in:
       `test_e2b_run.py <../../tests/smoke/test_e2b_run.py>`__ with ``REEF_TEST_E2B=1``.
   * - ``modal``: tasks, harness runs, harness agent
     - Modal sandboxes
     - ``reef-infra[modal]``
     - ``MODAL_TOKEN_ID``, ``MODAL_TOKEN_SECRET``, or the profile of ``~/.modal.toml``
     - A sandbox lives 24 hours at most. For a harness: the sandboxes are in the Modal app ``reef-sandboxes``,
       and ``egress_hosts`` and ``limits`` are refused.
     - Fake: `test_modal_executor.py <../../tests/sandbox/test_modal_executor.py>`__ replaces the Modal SDK.
       Real, opt-in: `test_modal_sandbox.py <../../tests/smoke/test_modal_sandbox.py>`__ with
       ``REEF_TEST_MODAL=1``.
   * - ``host``: harness runs, harness agent (its default)
     - bubblewrap on Linux, Seatbelt on macOS, on the Reef host
     - None; ``bwrap`` on the host
     - None
     - On Seatbelt, addresses of the local network stay reachable, and memory limits do not apply
     - Real: the tests marked ``sandbox`` run bubblewrap in CI
       (`test_native_harness.py <../../tests/harness/test_native_harness.py>`__). Seatbelt: tests that run on
       macOS only, which CI does not run.
   * - ``none``: harness runs (its default), harness agent
     - The Reef host, with no isolation
     - None
     - None
     - The program has the privileges of the Reef process
     - Real: `test_program_executor.py <../../tests/harness/test_program_executor.py>`__ runs local processes

**Minimal example.** The smallest subclass, a test double that starts no sandbox
(`remote_sandbox_plugin.py <../../tests/support/remote_sandbox_plugin.py>`__). The block in "Setting" names it.
`The E2B executor <../../reef/execution/sandbox/e2b/executor.py>`__ is a complete one.

.. code:: python

   @dataclass(frozen=True)
   class StandInRemoteExecutor(RemoteExecutor):
       """A third-party provider that starts no sandbox: it keeps the ``region`` option of the sandbox section."""

       provider: ClassVar[str] = "stand-in"
       provider_options: ClassVar[frozenset[str]] = frozenset({"region"})

       region: str = ""

       @classmethod
       def from_config(cls, section: Mapping[str, object], environ: Mapping[str, str]) -> Self:
           return cls(region=str(section.get("region", "")))

       def has_image(self) -> bool:
           return True

       def with_program(self, program: SandboxProgram, binary: str) -> Self:
           return self

       def open(self) -> RemoteSession:
           raise NotImplementedError("the stand-in provider starts no sandbox")

       def preflight(self) -> None:
           return None

       def reap(self) -> int:
           return 0

**Guarantees and limits.**

- An evaluation runs in Docker, E2B or Modal. Reef has no base class for another evaluation environment:
  ``RemoteExecutor`` plugs into the harness runs only.
- The settings ``egress_hosts`` and ``limits`` of the local sandbox do not apply to a cloud sandbox: E2B and Modal
  refuse them.
- A cloud sandbox image that holds ``reef-native`` needs the one of the Reef release that runs it: build the image again
  when you upgrade Reef. Older releases do not read the task from standard input, so each run exits with an error before
  it starts the task, and Reef still scores it.
- The tests of CI use stand-ins for Docker, E2B and Modal. Only the opt-in tests start a real sandbox.

Harness adapter
---------------

**What it does.** It describes one coding agent whose harness Reef changes: which files Reef may evolve, how the agent
reaches the model, how a run starts it, and where it writes its sessions.

The training and evaluation services render
the harness tree for the agent, and run the agent on each task. The harness service gives the rendered tree to the
clients that connect.

**Base class.** None to subclass: an adapter is a file ``adapter.yaml``, which Reef loads as an
``AdapterDescriptor`` (`reef/harness/adapters/descriptor.py <../../reef/harness/adapters/descriptor.py>`__). Two of
its keys can name optional classes.

.. list-table::
   :header-rows: 1

   * - Key of ``adapter.yaml``
     - Required
     - Reef reads it when
     - What it gives
   * - ``name``, ``binary``
     - Yes
     - Reef resolves the adapter and starts the agent
     - The name that a deployment selects, and the program to run
   * - ``evolve``
     - Yes
     - Reef validates and renders a harness tree
     - Each kind of file that Reef may evolve, with the path where the agent reads it
   * - ``sessions``
     - Yes
     - After the agent exits
     - The path and the format of the agent's session log
   * - ``dirs``
     - No
     - A run starts
     - The agent's directories under the run's root, each with the variable that moves it there
   * - ``model``
     - No
     - Reef renders the tree for a run
     - For each model API, the config that points the agent at the model endpoint
   * - ``run.task``
     - Yes
     - Each evaluation run
     - The arguments of one headless run; ``{task}`` is the task's text
   * - ``config``
     - Yes: the target ``primary``
     - Reef renders the tree
     - The agent's config files, with their defaults and their checks
   * - ``install``, ``run.layer``, ``host_env``
     - No
     - Reef installs the agent; a client connects
     - The pinned version and its source; how a person's machine runs the agent
   * - ``renderer``: an ``AdapterRenderer`` class
     - No
     - Reef renders the tree
     - The render steps that the declaration cannot state
   * - ``execution_validator``: an ``ExecutionValidator`` class
     - No
     - Before a run
     - Nothing; a raise refuses the executor for this adapter

**Errors.** Reef raises ``DescriptorError`` for an ``adapter.yaml`` that it cannot read, such as one with an unknown
key, a missing key or a wrong type. The message names the key. A render step raises ``RenderError`` to refuse a tree.

**Setting.** ``harness.adapter`` in the deployment file, ``serve.yaml``, names the adapter; the default is ``pi``
(`serve.yaml <../../recipes/gepa/examples/aime/serve.yaml>`__):

.. code:: yaml

   harness:
     adapter: pi

Reef installs the pinned version of each agent on the host that runs the runs, unless ``harness.binary`` names a
binary. No adapter needs an install extra of Reef, and none needs credentials: Reef writes the model endpoint and its
key into the agent's config.

The workflow ``harness-smoke`` runs the tests of the six real agents when a pull request
changes the harness code.

.. list-table::
   :header-rows: 1

   * - Built-in adapter
     - What it runs on
     - Model APIs
     - Tested by
   * - ``claude``
     - Claude Code, from npm
     - Anthropic API only
     - Real: `test_real_claude.py <../../tests/smoke/test_real_claude.py>`__ runs the agent against a stand-in
       model
   * - ``codex``
     - OpenAI Codex CLI, from npm
     - Responses API only
     - Real: `test_real_codex.py <../../tests/smoke/test_real_codex.py>`__ runs the agent against a stand-in
       model
   * - ``opencode``
     - OpenCode, from npm
     - OpenAI and Anthropic APIs
     - Real: `test_real_opencode.py <../../tests/smoke/test_real_opencode.py>`__ runs the agent against a
       stand-in model
   * - ``pi`` (default)
     - pi, from npm
     - OpenAI, Responses and Anthropic APIs
     - Real: `test_real_pi.py <../../tests/smoke/test_real_pi.py>`__ runs the agent against a stand-in model
   * - ``dsh``
     - DeepSeek Harness, from npm
     - OpenAI and Anthropic APIs. No ``reef-client harness connect``.
     - Real: `test_real_dsh.py <../../tests/smoke/test_real_dsh.py>`__ runs the agent against a stand-in model
   * - ``hermes``
     - Hermes Agent, from Git
     - OpenAI API only. No ``reef-client harness connect``.
     - Real: `test_real_hermes.py <../../tests/smoke/test_real_hermes.py>`__ runs the agent against a stand-in
       model
   * - ``native``
     - Reef's own agent loop
     - OpenAI API only. No ``reef-client harness connect``.
     - Real: `test_native_harness.py <../../tests/harness/test_native_harness.py>`__ runs the loop against a
       stand-in model
   * - ``python``
     - A Python program, which ``uv`` runs
     - OpenAI API only. No ``reef-client harness connect``.
     - Fake: `test_harbor_task_run.py <../../tests/harness/test_harbor_task_run.py>`__ checks the run with a
       stand-in for the task's container

**Minimal example.** The smallest built-in descriptor, of the ``python`` adapter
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

A deployment names an adapter by its name only. A package registers the name with an entry point of the group
``reef.harness_adapters``, which names a function that returns the descriptor. The package of the Terminus 2 adapter
registers the name ``terminus`` this way
(`reef_terminus <../../recipes/meta_harness/examples/terminus/reef_terminus/__init__.py>`__):

.. code:: python

   def descriptor() -> AdapterDescriptor:
       """The terminus adapter: the ``reef.harness_adapters`` entry point that installing this package registers."""
       return load_descriptor(Path(__file__).parent / ADAPTER_FILE)

.. code:: toml

   [project.entry-points."reef.harness_adapters"]
   terminus = "reef_terminus:descriptor"

`Write a harness adapter <../user-guide/connect-an-agent.rst#write-an-adapter>`__ has the parts of a tree and the
rules that an adapter keeps.

**Guarantees and limits.**

- ``harness.adapter`` takes a name, not a class reference: an adapter of your own needs an installed package with the
  entry point.
- ``reef-client harness connect`` works with the four adapters that declare ``run.layer``: ``claude``, ``codex``,
  ``opencode`` and ``pi``.
- The tests run each real agent against a stand-in model, not against the model of a provider.

Storage
-------

**What it does.** The stores keep the state of a deployment: the records and the work queues, the versions, the data
items, and the files of trajectories and tasks. Each Reef process builds the stores at startup, from the ``storage``
section.

The services never call each other: they share the stores. So the processes of a deployment on several
hosts must all reach the same ones.

**Base class.** Each store has one base class. Reef builds each class with its ``from_config``:

.. list-table::
   :header-rows: 1

   * - Setting
     - Base class
     - ``from_config`` gets
     - Implementation to read
   * - ``storage.artifact-backend``
     - ``ArtifactBackend`` (`backend.py <../../reef/artifact/backend.py>`__)
     - ``config``, and ``context`` with ``work_dir`` and ``cache_dir``
     - ``InMemoryRepositoryBackend`` (`memory.py <../../reef/artifact/memory.py>`__)
   * - ``storage.segment-backend``
     - ``SegmentStore`` (`segments.py <../../reef/storage/data/segments.py>`__)
     - ``config`` and ``directory``, a local directory for the segments or for a cache
     - ``LocalSegmentStore``, in the same file
   * - ``storage.task-file-backend``
     - ``TaskFileStore`` (`tasks.py <../../reef/storage/data/tasks.py>`__)
     - ``config`` and ``directory``, the value of ``storage.task-file-dir``
     - ``LocalTaskFileStore`` (`local_tasks.py <../../reef/storage/data/local_tasks.py>`__)

Reef keeps the records, commits and settings of the scenarios (``storage.record-backend``) and the data items
(``storage.data-store``) in its own SQLite or PostgreSQL storage; no class of a deployment takes their place.

A use change in SQLite or PostgreSQL also replaces one opaque token per affected owner and scenario in
``data_sync_revision``. The transaction writes these rows last in sorted order, after taking its ordinary
scenario and item locks. Each row holds only the scope, token and change time. Archiving the scenario removes
the row. The existing sync queue remains the fast path.

Each control checks up to 64 loaded scopes per watcher round. A sweep starts every five seconds or on
the next round after a longer sweep finishes. A successful local wake advances only that control's in-memory
cursor to the token it read. Failure leaves the token eligible next sweep. Debug logs report delivery age and
retries separately from write outcomes. Reloading reads current data and restarting can repeat the wake.

The new table is created on open and needs no backfill. Upgrade all writers and controls before relying on
recovery. An older binary leaves the rows intact but does not update them. After a mixed rollout or rollback,
use `Request a data sync <../reference/http-api-data-items.rst#post-reef-namespaces-owner-data-sync>`__
for affected loaded scenarios once every writer and control has upgraded.

The artifact backend is the store that an object store such as S3 or GCS replaces. Its members:

.. list-table::
   :header-rows: 1

   * - Member
     - Required
     - Called when
     - Returns
   * - ``from_config(config, *, context)``
     - Yes
     - Each Reef process starts
     - The ``ArtifactBackend``
   * - ``build_backend(scenario)``
     - Yes
     - A service needs the versions of a scenario for the first time in this process. ``ArtifactBackend`` keeps
       the result for later calls. Calls for different scenarios can run at the same time.
     - The ``RepositoryBackend`` of that scenario
   * - ``has_archived_registration(scenario)``
     - Yes
     - A scenario is created: a deleted scenario's ID is never used again
     - Whether a delete archived the scenario's registration
   * - ``has_persisted_registration``, ``persisted_registrations``, ``archive_persisted_registration``
     - No: the default is a store that registers in memory only
     - A service asks whether a scenario exists, control lists the scenarios when it starts, a scenario is deleted
     - The registrations that the store keeps between runs
   * - ``RepositoryBackend.register``, ``current``
     - Yes
     - A scenario is created or loaded
     - The reference of the scenario's newest stored version
   * - ``RepositoryBackend.publish``, ``materialize``, ``resolve_snapshot``
     - Yes
     - Control commits a version; a service needs the files of a version
     - The reference of the stored version; the version with its files in a local directory
   * - ``RepositoryBackend.contents`` (a ``StoredContents``: ``store``, ``materialize``, ``discard``,
       ``discard_all``), ``RepositoryBackend.publish_parts``
     - Yes
     - The training service stores a checkpoint's files, and control commits them as a version by name
     - See the docstring of each in `contents.py <../../reef/artifact/contents.py>`__ and ``backend.py``
   * - ``RepositoryBackend.artifact_snapshot``
     - Yes
     - Reef reads the ID of an artifact. ``register``, ``publish`` and ``publish_parts`` bind the IDs of the version
       that they store
     - The stored version that the ID names; a publication that binds an ID to other files or metadata raises
       ``ArtifactConflictError``
   * - ``RepositoryBackend.commit_snapshot``
     - Yes
     - After the scenario commits a version that was published without moving the head
     - Nothing
   * - ``RepositoryBackend.head``, ``RepositoryBackend.metadata``
     - No: the default reads ``current`` once, and then ``snapshot_metadata`` of that version
     - A service loads a scenario, or asks whether it has a registration
     - ``head``: the head and its metadata without the artifact ID, both of one version; ``metadata``: the metadata
       alone. ``None`` when the scenario has no head.
   * - ``RepositoryBackend.file_downloads``
     - No: the default is ``None``, and Reef serves the files itself
     - The default ``component_downloads`` calls it
     - A ``FileDownload`` with a signed URL for each file of the version, in path order
   * - ``RepositoryBackend.component_downloads``
     - No: the default calls ``file_downloads`` for the whole version, and selects
     - A client lists the files of an artifact. Override it to sign only the files whose path starts with ``prefix``.
     - As ``file_downloads``, for those files. Each path stays relative to the version.
   * - ``materialize_component_files``
     - No: the default makes the whole component local
     - A client downloads one file of an artifact, or a service reads a few small files. Override it to fetch only
       the files of ``paths``.
     - The component, in a local directory that holds at least those files

The signatures of the abstract methods of a ``RepositoryBackend``. ``materialize(ref) -> Artifact`` is abstract too, in
its base class ``ArtifactRepository``:

.. code-block:: python

   register(root: Artifact, *, metadata: Mapping[str, object]) -> SnapshotRef
   current() -> SnapshotRef
   publish(artifact: Artifact, *, expected_parent: SnapshotRef, advance_head: bool = True) -> SnapshotRef
   publish_parts(parts: Mapping[str | None, StoredFiles], *, metadata: Mapping[str, object],
                 expected_parent: SnapshotRef, advance_head: bool) -> SnapshotRef
   commit_snapshot(ref: SnapshotRef, *, expected_parent: SnapshotRef) -> None
   resolve_snapshot(revision: str) -> SnapshotRef
   artifact_snapshot(artifact_id: str) -> SnapshotRef

.. list-table::
   :header-rows: 1

   * - Name
     - Meaning
   * - ``SnapshotRef``
     - The place of a stored version: ``revision``, and ``parent_revision``, which is ``None`` for the first one
   * - Head
     - The version that ``current`` returns
   * - ``expected_parent``
     - The version that must be the head now, so that two writers cannot both move it
   * - ``advance_head``
     - ``False`` stores the version and leaves the head. ``commit_snapshot`` moves the head later.
   * - ``metadata``
     - JSON values that Reef stores with the version. They hold the IDs of its artifacts.

**Errors** of an artifact backend:

.. list-table::
   :header-rows: 1

   * - Error
     - Raise it when
   * - ``ArtifactConflictError``
     - The head is not ``expected_parent``, or an artifact ID already names other content
   * - ``ArtifactNotFoundError``
     - The repository holds no such version, artifact ID or stored content, or the scenario has no head
   * - ``ArtifactPublicationError``
     - The files cannot be stored
   * - ``ValueError``
     - ``from_config`` cannot use the config

The segment store is the smallest of the three contracts. Its abstract methods for segments, as the base class
declares them:

.. code:: python

   @abstractmethod
   def write(self, partition: str, segment_id: str, data: bytes) -> None: ...

   @abstractmethod
   def read(self, partition: str, lines: Sequence[SegmentLine]) -> tuple[bytes, ...]: ...

   @abstractmethod
   def delete(self, partition: str, segment_id: str) -> None: ...

.. list-table::
   :header-rows: 1

   * - Name
     - Meaning
   * - ``partition``, ``segment_id``
     - Two strings that name one segment together. The data store never writes one name twice.
   * - ``data``
     - The bytes of the segment. It must be durable when ``write`` returns.
   * - ``lines``
     - The places to read. A ``SegmentLine`` has ``segment_id``, and ``offset`` and ``length`` in bytes. ``read``
       returns the bytes of each line in order, without the newline.

``read`` raises ``SegmentNotFoundError`` for a segment that is missing, or a line past its end. ``delete`` of a
missing segment does nothing.

A segment store also gives its ``DirectoryStore`` to ``SegmentStore.__init__``. The data store keeps the data
directories of training jobs in it, as ``segments.directories``. Its abstract methods:

.. code:: python

   @abstractmethod
   def read_directory_uri(self, key: str) -> str | None: ...

   @abstractmethod
   def write_directory(self, key: str, source: Path) -> str: ...

   @abstractmethod
   def open_directory(self, uri: str) -> Path: ...

   @abstractmethod
   def delete_directory(self, key: str) -> None: ...

.. list-table::
   :header-rows: 1

   * - Method
     - What it does
   * - ``read_directory_uri``
     - Returns the URI of the directory ``key``, or ``None`` when the store does not hold all of it
   * - ``write_directory``
     - Copies the files under ``source`` as the directory ``key``, and returns its URI. When the store holds the key
       already, it keeps the first copy.
   * - ``open_directory``
     - Returns a local directory with the files at ``uri``. It stays readable until ``delete_directory`` of its key or
       the end of the process that opened it. A store with a cache must not remove its copy earlier.
   * - ``delete_directory``
     - Removes the directory. A missing one is no error.

The base class also has ``check_readable(partition, segment_ids)``, which is not abstract. The data store calls it
before it publishes a reference to a segment. The default reads the first byte of each segment with ``read``. If
your ``read`` can answer from a cache, override ``check_readable`` to read the place that keeps the segments, and
raise ``SegmentNotFoundError`` for a segment that is not there.

The task file store keeps each task directory under the digest of its files, in a partition: one for each scenario,
and ``data/<owner>`` for the task items of each data owner. The members of ``TaskFileStore``, beside ``from_config``:

.. list-table::
   :header-rows: 1

   * - Method
     - Required
     - What it does
   * - ``write(partition: str, source: Path) -> str``
     - Yes
     - Saves a copy of the task directory ``source``, and returns the digest of its files. The copy is durable when the
       method returns.
   * - ``path(partition: str, digest: str) -> Path``
     - Yes
     - Returns a local task directory with these files. It has the name of the saved directory.
   * - ``contains(partition: str, digest: str, name: str) -> bool``
     - Yes
     - Whether the partition holds a complete directory ``name`` with these files
   * - ``archive(partition: str) -> tuple[str, ...]``
     - Yes
     - Moves the files of the partition into an archive, and returns where it is. The scenario storage calls it when it
       archives a scenario.
   * - ``stored_path(partition: str, digest: str) -> Path``
     - No. The default is ``path``.
     - Returns the files as ``write`` saved them, for a template build. Override it if your ``path`` gives a changed view of
       the files.
   * - ``hold(path: Path)``
     - No. The default holds nothing.
     - Returns a context manager that keeps the directory on disk. Override it if your store removes the directories of a
       local cache, and keep each held directory.
   * - ``close()``
     - No. The default does nothing.
     - Releases the resources of the store

``write`` raises ``TaskStoreError`` for a source that holds an entry other than a file or a directory. ``path`` raises
it for a digest that the store does not hold.

**Setting.** Each store has one key of the ``storage`` section of the deployment file, ``serve.yaml``. A class of your
own takes the mapping form, with ``module`` and ``config``.

.. list-table::
   :header-rows: 1

   * - Setting
     - What it stores
     - Values
     - Default
   * - ``storage.record-backend``
     - Records, commits and the settings of each scenario
     - ``sqlite``, ``postgres`` (``storage.record-database-url``)
     - ``sqlite``
   * - ``storage.coordination-backend``
     - The work queues, the served versions and the control lease
     - ``sqlite``, ``postgres``
     - Follows ``record-backend``
   * - ``storage.data-store``
     - The data items: records, trajectories, tasks, artifacts
     - ``sqlite``, ``postgres`` (``storage.data-database-url``, else ``storage.record-database-url``)
     - Follows ``record-backend``
   * - ``storage.artifact-backend``
     - The versions: the files of each artifact
     - ``git_lfs``, or an ``ArtifactBackend`` class
     - ``git_lfs``, in the local repository ``storage.artifact-repository``
   * - ``storage.segment-backend``
     - The content of trajectories, and the data directories of training jobs
     - ``local``, or a ``SegmentStore`` class
     - Unset: the content is in the database of the data store
   * - ``storage.task-file-backend``
     - The files of tasks
     - ``local``, or a ``TaskFileStore`` class
     - ``local``, in ``storage.task-file-dir``

.. list-table::
   :header-rows: 1

   * - Built-in store
     - What it runs on
     - Install extra
     - Credentials (environment variables)
     - Limits
     - Tested by
   * - ``sqlite``
     - Files under ``storage.agent-record-dir``
     - None
     - None
     - One host
     - Real: `tests/storage/ <../../tests/storage>`__ writes SQLite files
   * - ``postgres``
     - Any PostgreSQL that the hosts reach
     - ``reef-infra[postgres]``
     - The URL in ``storage.record-database-url``
     - The role must create schemas. No managed product, such as RDS or Cloud SQL, is tested.
     - Real: `test_postgres_records.py <../../tests/storage/test_postgres_records.py>`__ runs on PostgreSQL 16
       in CI; without ``REEF_TEST_POSTGRES_URL`` the tests skip
   * - ``git_lfs``, local repository
     - A bare Git repository with Git LFS, on a local disk or on NFS
     - None; Git LFS on the host
     - None
     - Hosts share the repository only on a filesystem where ``flock`` reaches every host: NFS, and not SMB or
       a FUSE mount of an object store
     - Real Git with a stand-in for the ``git-lfs`` program:
       `test_reef_git_lfs.py <../../tests/artifact/test_reef_git_lfs.py>`__
   * - ``git_lfs``, Hugging Face repository
     - A repository on Hugging Face, with ``refs: branches-and-tags``
     - None; Git LFS on the host
     - ``HF_TOKEN``, named by ``token_env``
     - The token must write to the repository
     - `test_reef_git_lfs.py <../../tests/artifact/test_reef_git_lfs.py>`__ checks the config and the Git
       settings. No test calls Hugging Face.
   * - ``local`` segments and task files
     - Directories under ``storage.agent-record-dir`` and ``storage.task-file-dir``
     - None
     - None
     - Across hosts, a disk that every host mounts
     - Real: `test_data_segments.py <../../tests/storage/test_data_segments.py>`__ and
       `test_task_file_store.py <../../tests/storage/test_task_file_store.py>`__ write local directories
   * - S3, for imports and exports only
     - ``s3://`` URIs of an artifact import, a data import and a data export
     - ``reef-infra[s3]``
     - The credential chain of boto3
     - Not a store: no version, record or task file lives in S3
     - Fake: `test_artifact_sources.py <../../tests/artifact/test_artifact_sources.py>`__ reads with boto3 from
       a stand-in HTTP server. The writer of exports has no test in the repository.

`Keep the state <../user-guide/production.rst#keep-the-state>`__ has the Hugging Face config, the backup and the
upgrade.

**Minimal example.** An artifact backend, the test double of the repository
(`artifact_backend_plugin.py <../../tests/support/artifact_backend_plugin.py>`__):

.. code:: python

   class MemoryArtifactBackend(ArtifactBackend):
       """In-memory scenario backends whose snapshots live under the context's cache directory."""

       def __init__(self, context: RepositoryBackendContext, *, label: str) -> None:
           super().__init__()
           self.context = context
           self.label = label
           self.archived: set[str] = set()

       @classmethod
       def from_config(cls, config: Mapping[str, Any], *, context: RepositoryBackendContext) -> Self:
           return cls(context, label=str(config["label"]))

       def build_backend(self, scenario: str) -> InMemoryRepositoryBackend:
           return InMemoryRepositoryBackend(scenario, directory=self.context.cache_dir / "snapshots")

       def archive_persisted_registration(self, scenario: str) -> tuple[str, ...]:
           self.archived.add(scenario)
           return ()

       def has_archived_registration(self, scenario: str) -> bool:
           return scenario in self.archived

The deployment file names it in the mapping form, beside records on PostgreSQL
(`weights.yaml <../../tests/contributing/data/production_interfaces/weights.yaml>`__):

.. code:: yaml

   storage:
     # Records and work queues on PostgreSQL.
     record-backend: postgres
     record-database-url: ${REEF_RECORD_DATABASE_URL}
     # The artifact backend: an ArtifactBackend class. Its from_config gets config.
     artifact-backend:
       module: tests.support.artifact_backend_plugin:MemoryArtifactBackend
       config:
         label: demo

**Guarantees and limits.**

- A change of backend does not move the data. Choose the stores before the first training job.
- Reef has no backend for S3, GCS or Azure Blob Storage for the versions, the segments or the task files. Each one is
  a class that you write. The data items, and the records, commits and settings of the scenarios, are always in
  Reef's own SQLite or PostgreSQL storage: no class takes its place.
- Reef has no guide page for a storage class of your own. The base class and its docstrings are the contract.
- Google Cloud has no built-in integration. AWS has the S3 reader and writer only.

Change trajectory sets in one transaction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``DataStore.trajectory_writes`` is a ``TrajectoryWrites`` from ``reef.plugins.data_store``, or None when the store
lacks it (RFC #1519). SQLite and PostgreSQL have it. Check for None before you change anything.

``publish(owner, sets, items, add_ids, retire_ids)`` changes which trajectories are in the trajectory sets ``sets``:
new items and the stored items of ``add_ids`` join them, and the items of ``retire_ids`` leave them. All of it
commits, or none. A reader sees the sets before the call or after it.

- Only memberships in ``sets`` change. A concurrent change of another trajectory or another set is kept.
- An item that leaves its last set moves to the deleted items, also when a scenario uses it directly. A restore puts
  it back in its sets.
- After a lost reply, send the same call again. When no other write came between, it changes nothing.
- One call names 1 to ``MAX_ITEMS_PER_CREATE`` trajectories. The caller chooses them and checks permissions.
- ``expected_instance_ids`` refuses the write when a set was deleted and created again.

``replace_content(owner, item_id, content, expected_digest=..., unused_by=...)`` replaces the content of a trajectory
only while it still has the content that you read, and no scenario of ``unused_by`` uses it (RFC #3386). Use it for
maintenance that must not make a trainer read the trajectory again. It returns:

- ``replaced``: the content was written. Each scenario that uses the trajectory reads it again.
- ``unchanged``: the trajectory has this content already, such as after a lost reply.
- ``conflict``: the trajectory has other content than ``expected_digest``. Read it again.
- ``protected``: a scenario of ``unused_by`` uses it, directly or through a set that it holds.

Publish trajectories under a work claim
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``TrajectoryPublisher`` from ``reef.plugins.data_store`` when a worker may create trajectories only while it
holds a queue item (RFC #1525). The producer must name the data owner in the work payload's ``owner`` field.

1. Check ``TrajectoryPublisher.supported(store, queue)``. Both stores must open the same PostgreSQL URL locally.
   Their schemas can differ. The constructor raises ``ValueError`` for SQLite, remote queues and different URLs.
   If the claim is required, stop on an unsupported deployment.
2. Give ``TrajectoryPublisher(store, queue).publish(owner, claim, group_number, items)`` the ``WorkItem`` returned by
   ``take`` and 1 to ``MAX_ITEMS_PER_CREATE`` trajectories. Use a stable nonnegative group number across retries.
   As with ``DataStore.create``, the caller checks scenario permissions and can pass ``expected_instance_ids``.
3. After a lost reply or cancellation, call ``receipts(owner, work)`` on the publisher with a fresh read of the
   work item. Each receipt gives the original worker, attempt and ordered triples of item ID, insertion sequence
   and digest. Page by passing the last group number as ``after``. Work retention deletes the receipts with the
   work item. A new item with the same ID starts with no receipts.

The worker stages content and any segments before taking locks. Segmented creates, replacements and
publications take the segment table lock before the owner and scenario advisory locks. This lets reclamation
wait for a writer without blocking another writer that holds an advisory lock the first writer needs.
On one connection the publisher locks the newly staged segment rows against reclamation and checks the backing files. It then locks the work row, checks
the stored owner, creation sequence, worker, attempt and lease, then takes the ordinary data write locks. It
rechecks expiry before commit. A lost claim raises ``WorkLeaseLostError`` and rolls back the new rows and
receipt. An expiry sweep skips a locked row and can retry after publication. Finish, progress and file writes
remain separate from this transaction.

For an already committed group, repeating the same ordered IDs, content, metadata and set preconditions returns
the original receipt even after cancellation. Changing that input raises ``ItemConflictError``. Reading a receipt
never recreates an item or rolls back a later edit. The operation uses normal create semantics for existing IDs.
It leaves unrelated memberships intact.

More plug points
----------------

These settings also take a class of your own. Each has a base class, and the linked page or file gives its contract.

.. list-table::
   :header-rows: 1

   * - Plug point
     - Setting
     - Base class
     - Who calls it
     - Contract
   * - Trial observer
     - ``evaluation.trial-observer``
     - ``TrialObserver``
     - The evaluation service, after each trial and before it removes the trial directory
     - `trials.py <../../reef/evaluation/service/trials.py>`__
   * - Task template builder
     - ``evaluation.task-template-builder``
     - ``TaskTemplateBuilder``
     - The evaluation service, for each task of an ``e2b`` evaluation
     - `task_templates.py <../../reef/evaluation/service/task_templates.py>`__.
       A builder whose images a service outside Reef makes raises ``TemplatePendingError``, which frees the worker's
       slot until the next check. Upgrade the data service before the evaluation service, and every evaluation worker
       before such a builder.
   * - Scenario admission
     - ``reef.scenario-admission``
     - ``ScenarioAdmission``
     - A service that creates or loads a scenario, in place of ``reef.max-scenarios`` and
       ``reef.max-loaded-scenarios``
     - `admission.py <../../reef/control/scenario/admission.py>`__
   * - Artifact source reader
     - ``storage.artifact-sources``
     - ``ArtifactSourceReader``
     - An artifact import, for a URI scheme beside ``hf``, ``file`` and ``s3``
     - `sources.py <../../reef/artifact/sources.py>`__
   * - Executor
     - ``execution.<role>.backend``
     - ``Executor``
     - ``reef serve``, for the processes and the workers that it starts
     - `base.py <../../reef/execution/executor/base.py>`__
   * - Recipe sources
     - ``reef.recipe-sources``
     - ``RecipeSources``. Built in: ``DirectorySources``, a directory.
     - Control, when a client uploads a recipe directory
     - `sources.py <../../reef/control/recipe/sources.py>`__

Next steps
----------

- `Run Reef in production <../user-guide/production.rst>`__: the same choices, as tasks.
- `Write a recipe <write-a-recipe.rst>`__: the recipe directory of a method.
- `Settings <../reference/configuration-settings.rst>`__: every key of the deployment file.
- `Services <../reference/services.rst>`__: the routes and the work queues of each service.
