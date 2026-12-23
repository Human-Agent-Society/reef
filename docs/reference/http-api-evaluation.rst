HTTP API: evaluation
====================

An artifact evaluation runs a model artifact on the Harbor tasks of the scenario's ``eval`` split; what the scenario
serves does not change. Each rollout runs one task once in a sandbox and stores its score. Its model calls are record
items of the owner that never train and outlive record retention. The runtime needs ``serves_any_artifact`` (Tinker
has it); a model artifact of a scenario with a harness returns 400. Reads send ``Cache-Control: no-store``.

An evaluation of a harness artifact runs the artifact's tree in each task's container, on the model that the scenario
serves now. No candidate starts, so any runtime that serves the scenario can answer. The adapter must install with npm,
uv or git and speak the runtime's dialect. The evaluation keeps the route of the model that it started with. Reef
checks it when a rollout starts: when the scenario serves that model no more, or at another route, the rollout fails. A
rollout that runs goes on for as long as the model answers.

An evaluation of the served model names no artifact: a ``harness`` runs the tasks on the model that the scenario
serves now. It keeps and checks the route of that model in the same way, and any runtime that serves the scenario can answer. It
never activates an artifact. Upgrade every evaluation worker before you start such an evaluation: an older worker
refuses its rollouts.

Both evaluations run on the version that is active, or not at all. After an activation, or a change of the serving
config, inference can take some time to load the model, and the earlier version serves meanwhile. Reef then refuses the
evaluation with 409 ``model_not_ready``. The same request passes once the active version serves. When its start failed,
the message has the ``error`` of the startup status; Reef starts it again by itself, or a person activates another
version. An artifact that loads beside the active one in a traffic split refuses nothing, and neither does another
harness on the same model. An automatic evaluation waits by itself. When control stops during that wait, the evaluation
does not start, and control logs the artifact: start its evaluation by hand.

An evaluation can also run tasks without an artifact and a model, to check the tasks: the harness ``oracle`` runs each
task's own solution, and ``nop`` does nothing. A sound task scores 1 with ``oracle`` and 0 with ``nop``. It works on
every scenario, whatever its runtime. Upgrade every evaluation worker before you start such an evaluation: an older
worker refuses its rollouts.

Start an evaluation
-------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations``

   **Served by:** `control <services.rst#control>`__

Starts an evaluation.

**Request:** JSON body; unknown keys return 400:

.. container:: config

   ``artifact_id`` : string
       An artifact of the scenario. Required, except in two cases, which take none. The harness
       ``{"name": "oracle"}`` or ``{"name": "nop"}`` checks the tasks without a model. Another harness beside
       ``model`` evaluates the model that the scenario serves. Both cases refuse ``component``, ``serving_config`` and
       ``stop_when_decided``; the first one also refuses ``log_probs``.

   ``component`` : string
       Its component, when more than one component has an artifact kind.

   ``serving_config`` : object
       Optional serving fields of the loaded component for this evaluation. A field replaces the saved field
       of the same name. The runtime checks the values before control queues work. Each rollout and retry uses
       the settings that control accepted, even if the scenario serves no traffic or its settings change later.
       The evaluation does not change the saved settings or the live routes.

   ``model`` : string
       ``active``, the model that the scenario serves now. A harness artifact takes it in place of ``harness``.
       Without an artifact, it goes beside ``harness``. The stored request holds the name of that model.

   ``harness`` : object
       Required, except for a harness artifact. The agent: ``{"name": "terminus-2"}``, with optional ``kwargs``
       (`Options of terminus-2`_); a whole Harbor agent
       configuration with ``{model}``, ``{base_url}`` and
       ``{api_key}`` placeholders and its variables in ``env``; or ``{"item": "<id>"}``, a ``harness`` artifact of
       the owner with a source and an adapter.

       To request command-line dependencies for a tree, a profile or an application, put
       ``reef-deps.json`` at the source root (inside the ZIP for an archived application). For example,
       ``{"deps":["rg"]}`` adds ripgrep to the agent's ``PATH``. The file takes at most 4 KiB and
       accepts only ``deps``, a list of distinct supported commands. The initial catalog supplies ``rg``
       from ``@vscode/ripgrep`` 1.18.0 for Linux x64 and arm64. The worker downloads the pinned build
       from ``registry.npmjs.org`` on a cache miss, checks its SHA-256 and uploads the binary through Harbor.
       The sandbox needs no network access for this step. Services and verifiers keep their own ``PATH``.
       An adapter can set ``deps: [rg]`` in ``adapter.yaml``. An artifact can add dependencies but cannot
       remove adapter defaults. OpenCode includes ``rg`` by default.

       For applications only, set ``metadata.harbor_package.deps_manifest`` to ``true`` at upload
       to opt in. Without this flag, an existing application can keep using a file with that name as data.
       The worker checks the declaration against the pinned release on every attempt. Workers predating
       dependency support reject these new pins. Upgrade workers before accepting new declarations.

       For a profile with ``metadata.adapter`` set to ``harbor``, supply ``agent.json`` (up to 16 KiB).
       The only other file allowed is ``reef-deps.json``.
       Supply a Harbor trial agent configuration such as ``{"name":"terminus-2","kwargs":{"max_turns":8}}``.
       The supported agent is ``terminus-2`` with the OpenAI API. Its optional ``kwargs`` are the
       `Options of terminus-2`_. Reef supplies the
       model and endpoint and stores the resolved agent in each rollout. Omit ``env`` and ``config``.
       Alternatively, mark a Harbor item with ``metadata.harbor_package`` (an object). Submit the same
       ``{"harness":{"item":"..."}}`` request. The source is a directory or one ZIP with an optional
       enclosing folder. Use a standard ZIP up to 64 MiB with at most 2000 entries including directories,
       at most 1000 files and at most 100 MiB of file data. Include a Harbor v1 ``harbor-agent.json``
       with a python-uv project, Python 3.12,
       ``pyproject.toml`` and ``uv.lock``. The ACP application receives ``OPENAI_MODEL``,
       ``OPENAI_BASE_URL`` and a placeholder ``OPENAI_API_KEY``. Harbor runs the ACP session and records
       its trajectory. Use Chat Completions through this endpoint so Reef attributes calls to the candidate.

       A package can include a root ``compose.yaml``. With Compose, the profile above can replace the
       ACP project. Declare only ``services``, with 1 to 8 services. Each takes an image pinned by digest,
       an optional literal command array and an optional map of literal environment strings. Reserve
       ``main`` for Harbor. Services run read-only as UID 65534 on the trial's internal Docker network.
       Agents should wait for their dependencies to become ready. Use a task without Compose unless
       the deployment opts into task services below. Set ``[verifier].environment_mode = "separate"``.
       Preinstall Python 3.12 for ACP or tmux and asciinema for Terminus in the task image.
       Packages cannot initialize runtimes. Task artifacts and verifier collection hooks cannot
       refer to application services.

       The deployment selects package sources in ``REEF_HARBOR_PACKAGE_SOURCES`` on control and workers.
       This JSON object maps task environment names to ``catalog`` or ``workspace``. The default is
       ``{"docker":"catalog"}``. Setting it replaces the whole map. An omitted environment refuses packages.
       For example, ``{"docker":"catalog","e2b":"workspace","modal":"catalog"}`` authorizes three environments.
       Grant access only after testing the deployment's isolation, image access and network controls.

       For a catalog source, mount a read-only ``REEF_HARBOR_RELEASES`` directory on control
       and workers. Each approved release is a reviewed directory at
       ``<mount>/<sha256(owner)>/<directory_checksum without sha256:>``. Use the UTF-8 workspace owner
       and ``reef.artifact.files.directory_checksum`` of the package root. Never auto-promote uploads.
       Both sides verify the grant and contents. Remove a release to refuse new attempts. Workers also
       need ``<mount>/runner/`` with Linux wheels for ``agent-client-protocol==0.12.1`` and its dependencies
       matching the task architecture. The project's frozen sync runs offline, so vendor dependencies.
       Reef supplies its checked uv archive. Existing profile and tree items need no release catalog.

       For a workspace source, the configured source reader must implement ``open_harbor_package(uri, owner)``.
       Check the workspace, storage prefix and size limits before reading any bytes. Return a bounded
       source or reject the request. The built-in readers reject it.

       An environment may opt into combined services with a class method
       ``supports_harbor_task_services()`` that returns ``True``. It must run the checked overlay as
       the entire agent-side project with the task image as ``main``. It must never merge the raw task file
       a second time. The task's ``environment/docker-compose.yaml`` must meet the same restrictions as
       package services. The names must be distinct across both sets, with at most eight in total.
       The separate verifier gets no application overlay. Keep this option off until all workers
       understand the combined project. A Compose-capable provider has no implicit grant.

       Harbor loads the same environment class for package checks and trials. An optional class method
       ``validate_harbor_package(*, compose: bool)`` can reject unsupported configurations with ``ValueError``.
       Reef's prepared E2B class accepts standalone ACP only. A deployment can supply a Compose-capable
       subclass. Reef passes the validated service file through Harbor's ``extra_docker_compose`` for the
       agent only. Harbor checks the environment's Compose capability and clears this list for a separate
       verifier. Standalone ACP requests no network before installation and execution. Docker keeps its
       internal network overlay even for a standalone agent. Other environments must support offline
       execution through Harbor's network policy. Modal uses dynamic network policies for standalone ACP.
       Modal service projects require a VM with an isolated network and cannot request GPUs.
       Keep application services and host secrets out of grading.

       Before upgrading or rolling back, pause new package evaluations, retries and resumes. Keep
       them paused until control and every worker run the target version. Let in-flight start requests
       settle. Check both catalog and workspace evaluations. Control can queue waiting rollouts as
       running ones end. Let each affected evaluation finish on the current version or cancel the
       entire evaluation. Confirm that it has ended and no waiting, queued, running or retrying
       rollouts remain before changing any worker.

       * **Upgrade.** Check for duplicate keys in package Compose files and task collection from
         application services. New workers reject both, even with combined services disabled.
         Retry and resume keep the original digest. Leave incompatible evaluations stopped.
         Correct the task or package, upload or approve any new release and start a new evaluation.
         Completed scores remain in the original evaluation.
       * **Rollback.** Follow the same procedure for every evaluation that combines task services
         with a package. After they end, disable combined services before replacing any worker.
         Older workers reject these trials. Keep their starts, retries and resumes paused until
         the deployment supports combined services again.

       To upgrade a workspace deployment, update its environment to accept Harbor's overlay files in place
       of the former application keyword. Configure the source map on every process. Roll out the workers
       before accepting new packages. An attempt pinned to one source cannot switch to another.

       Workspace workers need the same reader and offline ACP runner wheels. They need no per-upload
       catalog copy. Each attempt reads the item in the scenario owner's workspace and verifies
       the bytes against the digest pinned at admission. Deleting an item, changing its bytes or revoking
       the grant stops new attempts. Only the item ID, workspace scope and digest enter the agent settings.
       The worker checks the grant before opening the candidate endpoint and removes the private copy
       after the trial. Dedicated evaluations can reserve model capacity before rollouts start. Revocation
       blocks the trial and its model calls but does not prevent this earlier reservation. Deploy workers
       before enabling admission.

       For a tree item, the adapter installs with npm, uv or git and fits the runtime's dialect. Optional
       ``env`` holds shell variables without ``${`` (``REEF_CONTEXT_WINDOW``,
       ``REEF_MAX_OUTPUT_TOKENS`` and
       ``REEF_AGENT_TIMEOUT_SECONDS`` set limits), and ``config`` merges into ``config/<target>.json`` but for
       model-binding keys. The adapter must support the task's skills and each MCP transport the task uses.
       For example, pi supports task skills and MCP tools over stdio, SSE and Streamable HTTP. It exposes
       a tool as ``mcp__<server>__<tool>``. Pi replaces characters outside ``A-Z``, ``a-z``, ``0-9``, ``_`` and ``-``
       with underscores. If it replaces a character, the separator is ambiguous or the name exceeds 64 characters,
       pi changes the prefix to ``mcp_h__``. It then keeps up to 51 characters and appends an underscore
       and a 12-digit hexadecimal hash of the name pair.
       Reef rejects task MCP servers that require custom HTTP headers.
       An item harness cannot run automatic evaluation or activation.

   ``task_names`` : list : all
       Distinct eval tasks; or ``collection``, a `collection <http-api-data-items.rst#collections>`__ of the owner, in
       which a shared task runs once.

   ``benchmark`` : string
       A benchmark of the scenario's owner. The evaluation runs its tasks, or those of them in ``task_names``, in place
       of the eval tasks: also tasks that the scenario trains on or does not use. It never activates the artifact, and
       it always pins the task files that it accepted. Not with ``collection``, and not in the scenario's
       ``artifact_evaluation`` setting.

   ``num_samples``, ``sample_seed`` : integer or null
       At most ``num_samples`` tasks, ranked by the SHA-256 of ``<name>`` or ``<sample_seed>:<name>``. ``benchmark``
       averaging first covers every benchmark. The stored ``task_names`` keep the selection.

   ``rollouts_per_task`` : integer : 1
       Rollouts of each task.

   ``sandbox`` : string or null
       The sandbox provider of the tasks, a Harbor environment such as ``e2b``; null or left out uses the
       deployment's ``sandbox.tasks.provider``. A request that names ``environment``, the old name, gets 400.

   ``max_concurrent_rollouts`` : integer or null
       Rollouts at once; ``evaluation.max-sandboxes`` limits each process.

   ``max_failed_fraction`` : number or null
       Between 0 and 1: stop when more rollouts fail, checked once 10 ended (or all of a smaller run).

   ``log_probs`` : boolean : false
       Ask every agent call for token IDs and log probabilities: ``logprobs`` and ``return_token_ids``, also
       ``return_prompt_token_ids`` on Chat Completions, and ``message.output_text.logprobs`` on Responses. The stored calls and ATIF metrics
       keep them. The provider must support them; Anthropic refuses Reef's extensions.

   ``start_id`` : string
       An idempotency key of at most 256 characters: the same body returns the same evaluation, also after a
       restart. A new ID that starts with ``recipe:`` is refused: recipes use these IDs.

**Response:** 202 with ``{evaluation_id, state, request, created_at, finished_at, policy_evaluation, mean_score,
benchmark_scores, error, recipe_call}``; a repeated ``start_id`` returns it in its current state. Without an artifact,
``request.artifact_id`` and ``request.component`` are null. For an evaluation of the tasks alone,
``policy_evaluation.model`` is null too. ``request.benchmark`` is
present only when the request named one.

**Errors:**

.. container:: errors

   400
       An invalid field, an unknown or empty task selection, benchmark or collection, a harness that does not fit, a
       runtime that cannot serve the artifact, or ``model`` in a scenario that serves no model.
   409
       A known ``start_id`` with another body. Or ``model_not_ready``: the evaluation needs the model that the
       scenario serves, and inference has not loaded the active version yet. Try the same request again later.
   501
       ``start_id`` on a store without keyed starts.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/evaluations \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
        -d '{"artifact_id": "8f3c...", "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}'

   .. code:: json

      {"evaluation_id": "e1a2...", "state": "running", "request": {"artifact_id": "8f3c...", "...": "..."},
       "created_at": 1767000000.0, "finished_at": null, "policy_evaluation": null, "mean_score": null,
       "benchmark_scores": [], "error": null}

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
       What happens when the context is full and ``enable_summarize`` is false. By default the run fails, and the rollout
       has no score. With true, the run ends, and the verifier scores what the agent left. It needs ``enable_summarize``
       false (else 400).

An evaluation measures the policy of a training job only with the agent of the job. A Slime task job without an agent of
its own runs ``{"enable_summarize": false, "score_full_context": true}``. When the job also sets the thinking or the
length of a reply, set ``enable_thinking`` and ``max_reply_tokens`` to the same values.

Read evaluation capabilities
----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluation-capabilities``

   **Served by:** `control <services.rst#control>`__

Says whether the store supports ``start_id``.

**Request:** no body.

**Response:** 200 with ``{evaluation_start_id}``. Add ``?harbor_packages=1`` to request a
``harbor_packages`` object for the default task environment. Its ``source`` is ``disabled``,
``catalog`` or ``workspace``. The booleans ``standalone``, ``services`` and ``task_services``
give the deployment policy for an agent alone, application services and a task with services.
A missing object means unknown. This read creates no sandbox and cannot check a worker's
version or capacity. Each attempt checks its grant, actual files and verifier again.

List evaluations
----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists evaluations, newest first.

**Request:** query ``limit`` (default 50) and ``summary=true``.

**Response:** 200 with ``{scenario, evaluations}``, each as the single read. With ``summary=true``, ``request`` has no
``task_names``, ``collection`` no ``benchmarks``, ``policy_evaluation`` only ``harness``, and each row adds
``start_id`` and ``tasks_digest``: the SHA-256 of the sorted-key compact JSON of ``[task_names, collection name,
collection benchmarks, collection average]``. One digest means the same tasks and averaging.

Read an evaluation
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one evaluation.

**Request:** query ``score_levels=true`` adds score counts.

**Response:** 200:

.. container:: config

   ``state`` : string
       ``queued``, ``running``, ``finished`` or ``failed``.

   ``request``, ``created_at``, ``finished_at`` : object, number
       The normalized request, and Unix seconds. When the evaluation pinned its task files,
       ``request.task_digests`` lists the accepted file digest of each task: entry ``i`` is the digest of
       ``request.task_names[i]``. An evaluation without file pins has no ``task_digests``. The list of evaluations
       and the summaries leave it out.

   ``policy_evaluation`` : object
       ``{harness, model, scores}`` when finished. For an artifact with explicit dependencies,
       the result includes ``reef-deps.json`` in ``harness.plugin`` after rendering. The adapter never
       receives that file. Applications also record the digest in ``release.json``.

   ``mean_score``, ``benchmark_scores`` : number, list
       The mean of the scored rollouts (a missing score does not count as 0), or of the benchmark means with
       ``benchmark`` averaging; and each benchmark's task count and mean. With ``benchmark`` averaging,
       ``mean_score`` is null until every benchmark has a score.

   ``error`` : string or null
       Why it failed.

   ``recipe_call`` : object or null
       ``{trainer, call_id}`` when a recipe started the evaluation (``StartEvaluation``): ``trainer`` is the key of
       the trainer whose recipe asked for it (empty for the only trainer of a scenario), and ``call_id`` is the
       decision's ``call_id``. For an evaluation that a script of a recipe round started, ``trainer`` is
       ``round/<component>``. Null for an evaluation that a client or the automatic evaluation started. A client
       cannot set it.

   ``progress`` : object or null
       ``total``, ``ended`` (without cancelled), ``scored``, ``failed``, ``cancelled``, ``running``,
       ``trial_end_known``, ``timed_out``, ``truncated``, ``mean_score``, ``eta_seconds`` and ``benchmarks``.
       ``trial_end_known`` counts the scored rollouts whose result records how the trial ended; a rollout that an
       older Reef scored does not record it. Among those, ``timed_out`` counts the rollouts whose agent ran out of the
       task's time, and ``truncated`` the rollouts with ``truncated_calls`` above 0. Each benchmark has the same
       counts. Progress that an older Reef kept reads ``0`` for all three. With
       ``score_levels=true``, ``score_levels`` counts ``full`` (≥ 1), ``part``, ``zero`` (≤ 0), ``failed`` and
       ``pending``. It stays after the queue deletes the rollouts.

       ``failed_by_cause`` counts the failed rollouts by `failure cause <#failure-causes>`__; its counts add up to
       ``failed``. ``scored_share`` is ``scored`` divided by ``total``, or null when ``total`` is 0. Each benchmark
       has both. In progress that an older Reef kept, ``failed_by_cause`` is null: that Reef did not count causes.

List rollouts
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the rollouts by task and repeat.

**Request:** query ``calls=false`` drops the call totals. With ``limit`` (1 to 500), also ``offset`` (default 0),
``state`` (``all``, ``running``, ``failed``), ``benchmark`` and ``sort`` (``task``, or ``score``: lowest task mean
first).

**Response:** 200 with ``{scenario, evaluation_id, rollouts}``, plus ``total`` and ``offset`` with ``limit``, and
``task_means`` of a filtered or score-sorted page. A rollout has its task, index, repeat, ``state`` (also
``waiting``), attempt counts, times, ``score`` (null until it ends, ``"failed"`` when scoring failed), ``rewards``,
``error``, ``cause`` (the `failure cause <#failure-causes>`__ of a rollout that ended with no score, else null; also
null for a rollout that a cancel or a failure stop ended),
``trial_exception`` (the class of the error that ended the trial, such as ``AgentTimeoutError``),
``truncated_calls`` (null for an older result or a rollout with no result), and three call totals.
Each total is ``{count, failed, prompt_tokens, completion_tokens}`` or null if Reef kept no matching call.

- ``calls`` counts agent calls across all attempts.
- ``verifier_calls`` counts verifier calls across all attempts.
- ``latest_calls`` counts agent calls for ``attempt_count`` only. It stays null until that attempt has a call.
  It is also null if the queue no longer holds the rollout.

``truncated_calls`` counts the agent calls of the attempt that gave the result whose finish reason shows that a token
limit cut the reply short. After a retry, ``calls.count`` can include truncated calls from an earlier attempt
that ``truncated_calls`` leaves out. The finish reasons are ``length`` (Chat
Completions), ``max_output_tokens`` (Responses), and ``max_tokens`` or ``model_context_window_exceeded`` (Messages). A Chat Completions ``length`` can also be a stop at the context window,
which the reply does not tell apart; it counts. A Responses call that would pass the context window gets an error, not
a reply, so it does not count.

A rollout that finds no sandbox capacity waits from 30 seconds, doubling to 10 minutes, without using an attempt. It
shows as ``waiting`` and takes no place of ``max_concurrent_rollouts``, so another ready rollout of the evaluation runs
meanwhile; after its wait, it runs again when the limit lets it. A cancel ends it as cancelled. A call refused with
429 runs again up to five attempts, after ``Retry-After``, within 60 seconds and the inference timeout; a 502, 503,
504 or an answer cut before its first byte, up to four. The service fails a call that answers 5xx. It also fails a
call that answers 200 without a complete answer. A complete answer reaches its terminal event, which sets the
``finish_reason`` of a chat completion, the ``stop_reason`` of a message, or the ``completed`` or ``incomplete``
status of a response. These answers are not complete:

- a stream that a closed connection ends before its terminal event;
- a stream that sends an error event, before or after its terminal event;
- an engine abort (``finish_reason`` ``abort``), or a chat choice whose ``finish_reason`` is ``error``.

A buffered 200 answer that holds its terminal field is complete. Such failures make an attempt invalid when the last call
failed or failed calls took 5% of the time between the first and the last call.

A payment or access refusal that reaches the agent fails the rollout with a null score, also when a later call
succeeds. A rate-limit refusal fails it only when no later call of the same kind succeeds. When the agent declares
tools, only calls with tools count; a refused last call without tools also fails a trial that ended with an error.
The endpoint answers a 401, and a 403 that names no spending cap and no flagged input, with the code
``access_denied``. A 403 spending cap is a payment refusal. An OpenRouter 403 for flagged input fails only the
attempt.

Failure causes
~~~~~~~~~~~~~~

A rollout that ended with no score has one cause from a closed list. A client can group and count by it, and does
not need to read ``error``. The cause also decides whether the failed attempt runs again:

- ``retry``: the failure is not the candidate's. The rollout runs again while it has attempts left (the setting
  ``storage.work_max_attempts``, 3 by default).
- ``count``: another attempt would fail the same way. The rollout ends with no score.
- ``stop_run``: the deployment's provider refused it, so each rollout would meet the same refusal. The rollout ends
  with no score, and does not run again.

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

Lists the model calls of a rollout without bodies, by attempt and end. An agent call appears when it ends, a verifier
call after its attempt.

**Request:** query ``caller``: ``agent`` (default) or ``verifier``.

**Response:** 200 with ``{scenario, evaluation_id, task_index, repeat, calls}``. A call has ``attempt`` (from 1),
``index`` (from 0 per caller and attempt), ``label`` (a verifier's), ``path``, ``status``, ``started_at``,
``duration_s``, ``tool_calls``, and the provider's ``prompt_tokens`` (with cache tokens on Messages),
``completion_tokens`` and ``finish_reason`` (``incomplete_details.reason`` or ``status`` on Responses), null when
absent.

**Errors:**

.. container:: errors

   400
       Another ``caller``, or a path number that is not an integer.

Read a call
-----------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one call with its bodies.

**Request:** query ``caller``.

**Response:** 200 with the list fields, ``request`` and ``response``: the JSON bodies, also of errors; null when not
JSON or not kept.

**Errors:**

.. container:: errors

   404
       An unknown call, or no data store.

Build a rollout's trajectories
------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Builds the ATIF trajectories of a rollout from its status-200 calls. A call continues a conversation when its
messages start with all messages of an earlier call; replaced retries drop out.

**Request:** query ``caller``: ``agent`` (default) or ``verifier``.

**Response:** 200 with ``{scenario, evaluation_id, task_index, repeat, trajectories}`` by attempt and conversation;
empty when the queue no longer holds the rollout. Each trajectory has ``extra.reef``:

.. container:: config

   ``records`` : list
       Per call, ``agent_record_id``, ``created_at``, ``artifact_id`` (null) and ``payload`` without the
       conversation, tools and response, which the steps hold.

   ``reward`` : number or null
       The score, on each scored conversation of the last attempt. With several conversations, a single-turn call
       without tools, such as a title, gets none.

   ``evaluation`` : object
       ``{evaluation_id, task, task_index, repeat, attempt, caller, conversation, scored}``. ``scored`` is true
       exactly when the conversation carries a numeric reward, including zero; a failed score gives
       ``scored: false``. A verifier trajectory has ``file`` in place of ``conversation``, no reward, and
       ``scored: false``. An agent trajectory of the last attempt also has ``extra_instructions`` when the rollout
       added text after the task's instruction: the list of these texts, in the order the agent received them. A
       task adds the text of its ``extra_instructions.md`` file.

**Errors:**

.. container:: errors

   400
       Another ``caller``.

Stream an evaluation's trajectories
-----------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Streams the agent trajectories of the evaluation as ``application/x-ndjson``, by task and repeat. The file can
become `trajectory items <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__.

**Request:** query ``attempts=all`` for every attempt; default the last of each rollout.

**Response:** 200 with the stream, without the rollouts that the queue no longer holds.

**Errors:**

.. container:: errors

   400
       Another ``attempts``.

Cancel an evaluation
--------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Stops the unfinished rollouts and their sandboxes with ``cancelled by request``. An ended evaluation stays.

**Request:** no body.

**Response:** 200 with the evaluation.

Retry failed rollouts
---------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry``

   **Served by:** `control <services.rst#control>`__

Runs the failed, unscored rollouts again; earlier calls and attempt counts stay. At the end, the activation rule
applies. After ``max_failed_fraction`` stopped an evaluation, retry, then resume.

**Request:** optional JSON body ``{"max_concurrent_rollouts": <n or null>, "timed_out": <bool>}``. Without
``max_concurrent_rollouts`` the limit stays, and null removes it. With ``"timed_out": true``, the retry also runs the
rollouts that scored after their agent ran out of time (``AgentTimeoutError``). The new attempt replaces the score.

**Response:** 202 with the ``running`` evaluation.

**Errors:**

.. container:: errors

   400
       Another key or value.
   409
       No rollout to run again, or the rollouts expired.

Resume an evaluation
--------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume``

   **Served by:** `control <services.rst#control>`__

Runs the cancelled, early-stopped and never-started rollouts, as retry does. Work that a restart lost counts as
failed, not resumed.

**Request:** optional JSON body ``{"max_concurrent_rollouts": <n or null>}``, as for retry.
``timed_out`` returns 400.

**Response:** 202 with the ``running`` evaluation.

**Errors:**

.. container:: errors

   400
       Another key or value.
   409
       No such rollout, or the rollouts expired.
