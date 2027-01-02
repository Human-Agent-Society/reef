HTTP API
========

Use HTTP to call a model, send feedback or manage a deployment. Reef accepts OpenAI Chat Completions, OpenAI Responses
and Anthropic Messages. Its own operations are under ``/reef/``.

This page holds what all routes share, then `every route <#routes>`__ with a link to its entry. `Connect an agent
<../user-guide/connect-an-agent.rst>`__ walks through a model call and its report. The scripts of a recipe use
Python in place of these routes: `Recipe script API <recipe-script-api.rst>`__.

A first call
------------

With `a running Reef <../getting-started/quickstart.rst>`__, this call creates a scenario that serves a model of the
provider:

.. code:: bash

   export REEF_URL=http://127.0.0.1:8900
   curl -sS -X POST "$REEF_URL/reef/scenarios" \
     -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"name": "hello-reef", "model": "gpt-4o-mini"}'

.. code:: json

   {"scenario": "hello-reef", "owner": "hello-reef", "components": {"records": "artifact:a1"},
    "artifact_id": "artifact:a1"}

- **Base URL.** The default is ``http://127.0.0.1:8900``, which the examples use. ``reef.port`` changes the port.
- **Bodies.** A request body is one JSON object, and so is a response, except for a file, a page, a stream or an error.
  A body can hold 64 MiB. A record import can hold 10 MiB, and a recipe source 5 MiB.
- **Example IDs.** The examples shorten IDs, such as ``artifact:a1`` for an artifact and ``7d21`` for a receipt.
- **Services.** ``reef serve`` runs every `service <services.rst>`__ in one process. In a deployment that runs them
  apart, **Served by** in each entry names the services that answer the route.

Authentication
--------------

Send ``Authorization: Bearer <token>``. A client that cannot send this header sends the token in ``x-api-key``.
``reef.tokens`` sets the accepted **service tokens** (`Server settings <configuration-settings.rst#server>`__); without
one, authentication is off. A service token opens every route except the `round routes
<http-api-recipe-runs.rst#the-round-routes>`__, which take a round token. Give a client a **client token** instead, which
opens one scenario. Put a gateway in front of Reef for permissions of single users.

``/healthz``, ``/readyz`` and CORS preflights need no token. A missing or wrong token returns 401 ``invalid service
token``, and so does a credential on a route that it does not open. A client token gets 403 there, with the reason. Reef
never reads a token from a query.

Five other credentials open fewer routes:

.. list-table::
   :header-rows: 1
   :widths: 16 34 50

   * - Credential
     - Who gets it
     - What it opens
   * - Client token
     - A client, from ``reef token create`` (`reef token create <cli.rst#reef-token-create>`__)
     - The `client routes <#client-tokens>`__ of one scenario, until the token expires
   * - Evaluation token
     - Reef's own evaluation calls
     - The ``POST`` `evaluation calls <http-api-inference.rst#post-reef-scenarios-scenario-evaluation-v1-route>`__:
       ``/reef/scenarios/{scenario}/evaluation/v1/*``, and the same path after ``components/{component}`` or
       ``artifacts/{artifact_id}``
   * - Round token
     - Each script of a recipe's round
     - The `round routes <http-api-recipe-runs.rst>`__ of its scenario, while its round runs the script. The token of
       ``src`` also opens the ``POST`` calls ``/reef/scenarios/{scenario}/evaluation/v1/*`` of its scenario
       (`Call the served model <http-api-recipe-runs.rst#call-the-served-model>`__) and
       ``/reef/scenarios/{scenario}/models/{model}/v1/*`` (`Call a named model
       <http-api-inference.rst#call-a-named-model>`__)
   * - Page key
     - The ``key`` of a returned ``page_path``
     - The two `harness pages <http-api-harness.rst#get-reef-harness-artifacts-step-page>`__ of one scenario
   * - Signed URL
     - A download with ``?signed=1`` returns it
     - That download, until the URL expires (`archive
       <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id-archive>`__)

Client tokens
~~~~~~~~~~~~~

A client token names one scenario and the time at which it expires. It opens these routes for that scenario:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Use
     - Routes
   * - Call the model
     - ``POST /v1/*``, ``POST /reef/scenarios/{scenario}/v1/*``,
       ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/*``
   * - Report
     - ``POST /reef/report``
   * - Read the scenario
     - ``GET /reef/scenarios/{scenario}/records``, ``/records/{record_id}``, ``/artifacts``, ``/operations``,
       ``/commits``, ``/contract`` and ``/inference/status``

- **Scenario.** ``/v1/*`` and ``/reef/report`` need one ``x-reef-scenario`` header with the token's scenario. A missing,
  repeated or other scenario returns 403.
- **Records.** The token cannot turn recording off: a call with ``x-reef-rollout`` or ``x-reef-client-records-cut``
  returns 403. As with a service token, a call that is not streamed may have no record when the client disconnects before the
  answer, though the engine may have done work.
- **Reads.** The token reads every record of its scenario, also those of other clients. Clients that must not read each other's calls
  need separate scenarios.
- **Bound calls.** The call with a binding, ``.../v1/chat/completions/attempt``, needs a service token, as the read of
  the binding does.
- **Creation.** The token never creates a scenario: a report to a scenario that does not exist returns 404. An
  inference replica beside an external router reads the scenario's registration in the artifact store before each call
  with a client token. It returns 503 when it cannot read it. ``/readyz`` does not check that read.
- **End.** An expired token returns 401 ``the client token expired``. To end a token earlier, remove the service token
  that signed it from ``reef.tokens`` (`Give a client a token
  <../user-guide/production.rst#give-a-client-a-token>`__).
- **Name.** The token names the scenario, not its creation. It also opens a scenario that is created again with the same
  name.

Headers
-------

Request headers:

.. container:: config

   ``x-reef-scenario`` : string
       The scenario, when the path does not name it. Model requests, reports, record imports, training requests and
       harness routes need it (else 400).

   ``x-reef-session-key`` : string
       Your ID of a conversation. It keeps the conversation in one bucket of a `traffic split
       <http-api-inference.rst#how-a-request-selects-its-artifact>`__. The artifact of the bucket can change: with the
       weights, or while the artifact has no route and the active one answers.

       Send the same key on each turn. The record holds its digest in ``metadata.session_key_sha256``.
       Calls with a key can only extend calls with the same key. Different branches and rewritten histories
       can still give one conversation several trajectories.

   ``x-reef-tag-<name>`` : string
       A tag of the inference record, stored in ``metadata.tags``. A recipe can read it. ``x-reef-tag-artifact_id``
       names the client's harness.

       A proxy can set ``x-reef-tag-trajectory-scope`` to a stable opaque caller ID. Override client values on
       every call. The tag partitions trajectory matching within a scenario, including calls with a session key.
       Without a session key or a valid parent, a scoped call must resend a previous reply immediately after
       the earlier request. Reef uses the longest such request. If two calls still match, it starts a new path.
       Calls without either scope or key retain the original prefix and retry rules.

   ``x-reef-parent`` : string
       The receipt of the earlier call of the same scenario that this model call follows, stored in ``metadata.parent``
       of the inference record. Reef links the call to that call when the scope and session match and the
       earlier request is a prefix. Otherwise it
       links the call by its messages, as without the header. A recipe can read it as the order of the turns, also when
       the messages do not continue, such as after an agent rewrote its transcript.

   ``x-reef-rollout`` : ``1`` or ``true``
       A call of Reef's own rollouts, without a record. A stream returns 400.

   ``x-reef-client-records-cut`` : ``1`` or ``true``
       The client itself appends the record of a stream that it cuts (`POST /reef/records
       <http-api-records.rst#post-reef-records>`__), such as a gateway that ends the stream with its own text. Reef then
       keeps no record of a stream that the client cut. It still records a stream that fails for another reason, and a
       stream that the client cuts while the receipt goes out.

Response headers:

.. container:: config

   ``x-reef-agent-record-id`` : string
       The receipt of a model request.

   ``x-reef-artifact-id`` : string
       The artifact that answered, or the artifact of a harness tree.

Errors
------

A refused request gets a JSON body that says what is wrong:

.. code:: bash

   curl -sS -i "$REEF_URL/reef/scenarios/missing/settings" -H "Authorization: Bearer $REEF_TOKEN"

.. code:: text

   HTTP/1.1 404 Not Found
   Content-Type: application/json; charset=utf-8
   X-Request-ID: 4f0c2a9e8d1b4c7e9a3f5b6d2e1c0a98
   Cache-Control: no-store

   {"error": {"code": "scenario_not_found", "message": "unknown scenario 'missing'", "retryable": false,
              "details": {}},
    "request_id": "4f0c2a9e8d1b4c7e9a3f5b6d2e1c0a98"}

.. container:: config

   ``error.code`` : string
       The failure, in lower-case words joined by ``_``. Act on the code. The message is for a person and can change.

   ``error.message`` : string
       What is wrong.

   ``error.retryable`` : boolean
       Whether the same request can pass later without a change, such as after ``commit_pending``, ``model_not_ready`` or
       an unavailable store. When Reef knows the wait, the answer also has ``Retry-After``.

   ``error.details`` : object
       The fields of some failures: ``max_body_bytes`` of a 413, the ``key`` of a refused JSON value, and the
       ``upstream_status`` of a failed engine. An empty object for the others.

   ``request_id`` : string
       The ID of the failure in Reef's log, also in the ``X-Request-ID`` header.

The answer has ``Cache-Control: no-store``, so that no cache repeats it.

**Model routes.** ``/v1/*`` and the routes below ``/reef/scenarios/{scenario}`` that end in ``/v1/...`` answer as a model
provider does: with the message as text, or with a JSON body that the entry names. A read of the inference status is
not a model route.

These statuses mean the same on every route. The code is the one of the table when a failure has no more specific one:

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Status
     - When
     - What to do
   * - 400 ``invalid_request``
     - An invalid body, query or header, or a value that Reef or its store refuses. JSON has no ``NaN`` or ``Infinity``.
     - Correct the request.
   * - 401 ``unauthenticated``
     - A missing or wrong credential, or one that does not open the route.
     - Check the token.
   * - 403 ``forbidden``
     - An origin that ``reef.console-origins`` does not list, a ``Host`` header refused on an unauthenticated
       deployment, a round route without a round token, or a round token whose round is over or that does not allow the
       call. Also a client token on another route or scenario.
     - Use an allowed origin or host. For a client token, see `Client tokens`_. For a round route, see `Round errors <http-api-recipe-runs.rst#round-errors>`__.
   * - 404 ``not_found``
     - An unknown scenario, artifact, item, evaluation or route.
     - Check the ID.
   * - 409 ``conflict``
     - A known ID with other content, a change while a training commit waits, a deleted scenario's name,
       ``reef.max-scenarios`` reached, or two aborted attempts.
     - Read ``code``: use a new ID, or try again later.
   * - 413 ``limit_exceeded``
     - A body over its limit.
     - Send less in one request.
   * - 422 ``invalid_request``
     - A recipe source whose bytes do not match its digest.
     - Compute the digest again.
   * - 500 ``internal_error``
     - An internal fault of Reef.
     - Read the service's log.
   * - 501 ``not_implemented``
     - An operation that the store or backend does not support.
     - Change the deployment.
   * - 502 ``bad_gateway``
     - An engine that failed or returned no JSON object.
     - Try again, and read the engine's log.
   * - 503 ``unavailable``
     - A store, engine or route that is not available, a record that Reef cannot write, or a full scenario cache.
     - Try again, after ``Retry-After`` seconds when it is there.
   * - 504 ``upstream_timeout``
     - An engine that did not answer within ``inference.timeout-s``.
     - Try again.

**Engine errors.** An engine's 4xx keeps its message. Reef keeps 400, 401, 402, 403, 404, 408, 409, 422 and 429, with
the engine's ``Retry-After``, and returns 400 for other 4xx. The code is ``upstream_error``, or
``rate_limit``, ``payment_required`` or ``access_denied`` when the engine names that limit. For such a limit, a
model route answers with the JSON body ``{"error": {"message": "...", "code": "..."}}``; for another engine 4xx, it
answers the message as plain text. An engine's 5xx becomes 502.

Pagination
----------

A list returns a page and a cursor. Send the cursor back in the query parameter that the route names, such as
``after``. A null cursor ends the list. Some routes also give a cursor with a full last page: the page after it is then
empty. Pages can change between reads.

Browser consoles
----------------

``reef.console-origins`` lists the exact origins that may call Reef from a browser, with ``GET``, ``POST`` and
``DELETE`` and the headers ``Authorization``, ``Content-Type``, ``If-Match`` and ``x-reef-scenario``. They can read
``ETag``, ``x-reef-agent-record-id`` and ``x-reef-artifact-id``. Without the setting, Reef sends no CORS headers; other origins
get 403.

When authentication is disabled (no ``reef.tokens`` and no custom authorizer), Reef also checks the HTTP ``Host``
header on every service (except role-authenticated internal queue routes under ``/internal/v1``) to limit DNS
rebinding. It accepts ``localhost``, ``*.localhost``, IP literals, hostnames in ``reef.console-origins``, a
non-wildcard ``reef.host``, and entries in ``reef.allowed-hosts``. Other, duplicate, or malformed ``Host`` headers get
403. Deployments with ``reef.tokens`` or a custom authorizer do not enforce this ``Host`` check.

Routes
------

Each route links to its entry.

Inference
~~~~~~~~~

Model calls in the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages formats, and the calls of evaluation
rollouts.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /v1/chat/completions <http-api-inference.rst#post-v1-chat-completions>`__
     - Create a chat completion
   * - `POST /v1/responses <http-api-inference.rst#post-v1-responses>`__
     - Create a response
   * - `POST /v1/messages <http-api-inference.rst#post-v1-messages>`__
     - Create a message
   * - `POST /v1/messages/count_tokens <http-api-inference.rst#post-v1-messages-count-tokens>`__
     - Count message tokens
   * - `POST /reef/scenarios/{scenario}/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-v1-route>`__
     - Call a model with the scenario in the path
   * - `POST /reef/scenarios/{scenario}/evaluation/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-evaluation-v1-route>`__
     - Make an evaluation call
   * - `POST /reef/scenarios/{scenario}/models/{model}/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-models-model-v1-route>`__
     - Call a named model
   * - `POST /reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-components-component-evaluation-v1-route>`__
     - Make a component's evaluation call
   * - `POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-artifacts-artifact-id-v1-route>`__
     - Call one artifact
   * - `POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route} <http-api-inference.rst#post-reef-scenarios-scenario-artifacts-artifact-id-evaluation-v1-route>`__
     - Make an evaluation call to one artifact
   * - `GET /reef/scenarios/{scenario}/inference/target <http-api-inference.rst#get-reef-scenarios-scenario-inference-target>`__
     - Read a serving binding
   * - `POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/chat/completions/attempt <http-api-inference.rst#post-reef-scenarios-scenario-artifacts-artifact-id-v1-chat-completions-attempt>`__
     - Run a bound chat call
   * - `POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/chat/completions/attempt <http-api-inference.rst#post-reef-scenarios-scenario-artifacts-artifact-id-evaluation-v1-chat-completions-attempt>`__
     - Run a bound evaluation call
   * - `GET /reef/scenarios/{scenario}/inference/status <http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__
     - Read inference startup status

Records
~~~~~~~

Reports about earlier calls, stored records and the operation history.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/report <http-api-records.rst#post-reef-report>`__
     - Report feedback
   * - `POST /reef/records <http-api-records.rst#post-reef-records>`__
     - Store a record
   * - `POST /reef/records/batch <http-api-records.rst#post-reef-records-batch>`__
     - Store records in a batch
   * - `GET /reef/scenarios/{scenario}/records <http-api-records.rst#get-reef-scenarios-scenario-records>`__
     - List records
   * - `GET /reef/scenarios/{scenario}/records/{record_id} <http-api-records.rst#get-reef-scenarios-scenario-records-record-id>`__
     - Read a record
   * - `GET /reef/scenarios/{scenario}/operations <http-api-records.rst#get-reef-scenarios-scenario-operations>`__
     - List operations
   * - `GET /reef/scenarios/{scenario}/commits <http-api-records.rst#get-reef-scenarios-scenario-commits>`__
     - List commits (older name)

Scenarios
~~~~~~~~~

Create, list, change, restore, redeploy and archive scenarios, and keep recipe sources.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/scenarios <http-api-scenarios.rst#post-reef-scenarios>`__
     - Create a scenario
   * - `GET /reef/scenarios <http-api-scenarios.rst#get-reef-scenarios>`__
     - List scenarios
   * - `GET /reef/scenarios/{scenario}/settings <http-api-scenarios.rst#get-reef-scenarios-scenario-settings>`__
     - Read settings
   * - `GET /reef/scenarios/{scenario}/contract <http-api-scenarios.rst#get-reef-scenarios-scenario-contract>`__
     - Read the client contract
   * - `POST /reef/scenarios/{scenario}/update <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
     - Update settings
   * - `POST /reef/scenarios/{scenario}/restore <http-api-scenarios.rst#post-reef-scenarios-scenario-restore>`__
     - Restore a commit
   * - `PUT /reef/recipe-sources/{sha256} <http-api-scenarios.rst#put-reef-recipe-sources-sha256>`__
     - Keep a recipe source
   * - `GET /reef/recipe-sources/{sha256} <http-api-scenarios.rst#get-reef-recipe-sources-sha256>`__
     - Read whether control keeps a recipe source
   * - `POST /reef/scenarios/{scenario}/redeploy <http-api-scenarios.rst#post-reef-scenarios-scenario-redeploy>`__
     - Redeploy serving
   * - `DELETE /reef/scenarios/{scenario} <http-api-scenarios.rst#delete-reef-scenarios-scenario>`__
     - Archive a scenario

Artifacts
~~~~~~~~~

List artifacts, read their files and import new ones.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `GET /reef/scenarios/{scenario}/artifacts <http-api-artifacts.rst#get-reef-scenarios-scenario-artifacts>`__
     - List artifacts
   * - `GET /reef/scenarios/{scenario}/artifacts/{artifact_id}/files <http-api-artifacts.rst#get-reef-scenarios-scenario-artifacts-artifact-id-files>`__
     - List or download artifact files
   * - `POST /reef/scenarios/{scenario}/artifacts <http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__
     - Import an artifact

Training
~~~~~~~~

Training requests, jobs, the training start and samples.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/train <http-api-training.rst#post-reef-train>`__
     - Request training
   * - `GET /reef/scenarios/{scenario}/jobs <http-api-training.rst#get-reef-scenarios-scenario-jobs>`__
     - List jobs
   * - `GET /reef/namespaces/{owner}/jobs <http-api-training.rst#get-reef-namespaces-owner-jobs>`__
     - List the jobs of an owner
   * - `GET /reef/scenarios/{scenario}/jobs/{job_id} <http-api-training.rst#get-reef-scenarios-scenario-jobs-job-id>`__
     - Read a job
   * - `GET /reef/scenarios/{scenario}/requests <http-api-training.rst#get-reef-scenarios-scenario-requests>`__
     - List training requests
   * - `POST /reef/scenarios/{scenario}/jobs/{job_id}/cancel <http-api-training.rst#post-reef-scenarios-scenario-jobs-job-id-cancel>`__
     - Cancel a job
   * - `POST /reef/scenarios/{scenario}/requests/{request_id}/cancel <http-api-training.rst#post-reef-scenarios-scenario-requests-request-id-cancel>`__
     - Cancel a training request
   * - `POST /reef/scenarios/{scenario}/train-from <http-api-training.rst#post-reef-scenarios-scenario-train-from>`__
     - Set the training start
   * - `GET /reef/scenarios/{scenario}/samples <http-api-training.rst#get-reef-scenarios-scenario-samples>`__
     - List samples

Evaluation
~~~~~~~~~~

Start, read, cancel, retry and resume evaluations; read their rollouts, calls and trajectories.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/scenarios/{scenario}/evaluations <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__
     - Start an evaluation
   * - `GET /reef/scenarios/{scenario}/evaluation-capabilities <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluation-capabilities>`__
     - Read evaluation capabilities
   * - `GET /reef/scenarios/{scenario}/evaluation-starts/{start_id} <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluation-starts-start-id>`__
     - Find an evaluation by its start ID
   * - `GET /reef/scenarios/{scenario}/evaluations <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations>`__
     - List evaluations
   * - `GET /reef/namespaces/{owner}/evaluations <http-api-evaluation.rst#get-reef-namespaces-owner-evaluations>`__
     - List the evaluations of an owner
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id} <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id>`__
     - Read an evaluation
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id-rollouts>`__
     - List rollouts
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id-rollouts-task-index-repeat-calls>`__
     - List a rollout's calls
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/calls/{attempt}/{index} <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id-rollouts-task-index-repeat-calls-attempt-index>`__
     - Read a call
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/rollouts/{task_index}/{repeat}/trajectories <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id-rollouts-task-index-repeat-trajectories>`__
     - Build a rollout's trajectories
   * - `GET /reef/scenarios/{scenario}/evaluations/{evaluation_id}/trajectories <http-api-evaluation.rst#get-reef-scenarios-scenario-evaluations-evaluation-id-trajectories>`__
     - Stream an evaluation's trajectories
   * - `POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/cancel <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations-evaluation-id-cancel>`__
     - Cancel an evaluation
   * - `POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/retry <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations-evaluation-id-retry>`__
     - Retry failed rollouts
   * - `POST /reef/scenarios/{scenario}/evaluations/{evaluation_id}/resume <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations-evaluation-id-resume>`__
     - Resume an evaluation

Harness
~~~~~~~

Harness trees, harness artifacts and adapters, and the pages of steps and training requests.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `GET /reef/harness <http-api-harness.rst#get-reef-harness>`__
     - Read a harness tree
   * - `POST /reef/harness/import <http-api-harness.rst#post-reef-harness-import>`__
     - Import installed harness files
   * - `GET /reef/harness/artifacts <http-api-harness.rst#get-reef-harness-artifacts>`__
     - List harness artifacts
   * - `GET /reef/harness/adapters <http-api-harness.rst#get-reef-harness-adapters>`__
     - List harness adapters
   * - `GET /reef/harness/artifacts/{step}/page <http-api-harness.rst#get-reef-harness-artifacts-step-page>`__
     - Open a step page
   * - `GET /reef/harness/artifacts/{step}/records <http-api-harness.rst#get-reef-harness-artifacts-step-records>`__
     - Read a step's kept files
   * - `GET /reef/harness/requests/{record_id}/page <http-api-harness.rst#get-reef-harness-requests-record-id-page>`__
     - Open a training request page
   * - `GET /reef/harness/requests/{record_id}/progress <http-api-harness.rst#get-reef-harness-requests-record-id-progress>`__
     - Read training request progress

Data items
~~~~~~~~~~

Read, change and delete items; deleted items, collections and the sets that a scenario holds.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `GET /reef/namespaces/{owner}/data <http-api-data-items.rst#get-reef-namespaces-owner-data>`__
     - List items
   * - `POST /reef/namespaces/{owner}/data/count <http-api-data-items.rst#post-reef-namespaces-owner-data-count>`__
     - Count items
   * - `POST /reef/namespaces/{owner}/data/sync <http-api-data-items.rst#post-reef-namespaces-owner-data-sync>`__
     - Request a data sync
   * - `GET /reef/namespaces/{owner}/data/{item_id} <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id>`__
     - Read an item
   * - `POST /reef/namespaces/{owner}/data/read <http-api-data-items.rst#post-reef-namespaces-owner-data-read>`__
     - Read many items
   * - `POST /reef/namespaces/{owner}/data/metadata <http-api-data-items.rst#post-reef-namespaces-owner-data-metadata>`__
     - Change item metadata
   * - `POST /reef/namespaces/{owner}/data/metadata/lists <http-api-data-items.rst#post-reef-namespaces-owner-data-metadata-lists>`__
     - Add and remove list values
   * - `DELETE /reef/namespaces/{owner}/data/{item_id} <http-api-data-items.rst#delete-reef-namespaces-owner-data-item-id>`__
     - Delete an item
   * - `GET /reef/namespaces/{owner}/data/{item_id}/archive <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id-archive>`__
     - Download an item
   * - `GET /reef/namespaces/{owner}/data/groups/{key} <http-api-data-items.rst#get-reef-namespaces-owner-data-groups-key>`__
     - Group items by a metadata key
   * - `GET /reef/namespaces/{owner}/data/sets/{kind} <http-api-data-items.rst#get-reef-namespaces-owner-data-sets-kind>`__
     - List sets
   * - `POST /reef/namespaces/{owner}/data/sets/{kind} <http-api-data-items.rst#post-reef-namespaces-owner-data-sets-kind>`__
     - Create a stored set
   * - `GET /reef/namespaces/{owner}/data/sets/{kind}/{name} <http-api-data-items.rst#get-reef-namespaces-owner-data-sets-kind-name>`__
     - Read a stored set
   * - `PUT /reef/namespaces/{owner}/data/sets/{kind}/{name} <http-api-data-items.rst#put-reef-namespaces-owner-data-sets-kind-name>`__
     - Update a stored set
   * - `GET /reef/scenarios/{scenario}/tasks <http-api-data-items.rst#get-reef-scenarios-scenario-tasks>`__
     - List a scenario's tasks
   * - `GET /reef/namespaces/{owner}/deleted-items <http-api-data-items.rst#get-reef-namespaces-owner-deleted-items>`__
     - List deleted items
   * - `POST /reef/namespaces/{owner}/deleted-items/restore <http-api-data-items.rst#post-reef-namespaces-owner-deleted-items-restore>`__
     - Restore deleted items
   * - `DELETE /reef/namespaces/{owner}/deleted-items/{item_id} <http-api-data-items.rst#delete-reef-namespaces-owner-deleted-items-item-id>`__
     - Remove a deleted item for good
   * - `GET /reef/namespaces/{owner}/collections <http-api-data-items.rst#get-reef-namespaces-owner-collections>`__
     - List collections
   * - `PUT /reef/namespaces/{owner}/collections/{name} <http-api-data-items.rst#put-reef-namespaces-owner-collections-name>`__
     - Create or replace a collection
   * - `GET /reef/namespaces/{owner}/collections/{name} <http-api-data-items.rst#get-reef-namespaces-owner-collections-name>`__
     - Read a collection
   * - `DELETE /reef/namespaces/{owner}/collections/{name} <http-api-data-items.rst#delete-reef-namespaces-owner-collections-name>`__
     - Delete a collection
   * - `POST /reef/namespaces/{owner}/collections/{name}/scenarios <http-api-data-items.rst#post-reef-namespaces-owner-collections-name-scenarios>`__
     - Hold a collection's benchmarks
   * - `GET /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks <http-api-data-items.rst#get-reef-namespaces-owner-scenarios-scenario-benchmarks>`__
     - List held benchmarks
   * - `PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name} <http-api-data-items.rst#put-reef-namespaces-owner-scenarios-scenario-benchmarks-name>`__
     - Hold a benchmark
   * - `DELETE /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name} <http-api-data-items.rst#delete-reef-namespaces-owner-scenarios-scenario-benchmarks-name>`__
     - End a benchmark hold
   * - `GET /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets <http-api-data-items.rst#get-reef-namespaces-owner-scenarios-scenario-trajectory-sets>`__
     - List held trajectory sets
   * - `PUT /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name} <http-api-data-items.rst#put-reef-namespaces-owner-scenarios-scenario-trajectory-sets-name>`__
     - Hold a trajectory set
   * - `DELETE /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name} <http-api-data-items.rst#delete-reef-namespaces-owner-scenarios-scenario-trajectory-sets-name>`__
     - End a trajectory set hold

Data uploads
~~~~~~~~~~~~

Upload trajectories, tasks, records and artifacts; background imports and exports.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/namespaces/{owner}/data/trajectories <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__
     - Upload trajectories
   * - `POST /reef/namespaces/{owner}/data/tasks <http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__
     - Upload tasks
   * - `PUT /reef/namespaces/{owner}/data/tasks/{item_id} <http-api-data-upload.rst#put-reef-namespaces-owner-data-tasks-item-id>`__
     - Replace a task's files
   * - `POST /reef/namespaces/{owner}/data <http-api-data-upload.rst#post-reef-namespaces-owner-data>`__
     - Upload records and artifacts
   * - `POST /reef/namespaces/{owner}/data/imports <http-api-data-upload.rst#post-reef-namespaces-owner-data-imports>`__
     - Start an import
   * - `GET /reef/namespaces/{owner}/data/imports/{transfer_id} <http-api-data-upload.rst#get-reef-namespaces-owner-data-imports-transfer-id>`__
     - Read an import
   * - `POST /reef/namespaces/{owner}/data/exports <http-api-data-upload.rst#post-reef-namespaces-owner-data-exports>`__
     - Start an export
   * - `GET /reef/namespaces/{owner}/data/exports/{transfer_id} <http-api-data-upload.rst#get-reef-namespaces-owner-data-exports-transfer-id>`__
     - Read an export

Recipe runs
~~~~~~~~~~~

Start, read and stop a scenario's recipe run; what the scripts of its rounds read and write with their round token.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `POST /reef/scenarios/{scenario}/recipe-runs <http-api-recipe-runs.rst#post-reef-scenarios-scenario-recipe-runs>`__
     - Start a recipe run
   * - `GET /reef/scenarios/{scenario}/recipe-runs <http-api-recipe-runs.rst#get-reef-scenarios-scenario-recipe-runs>`__
     - List the recipe runs
   * - `GET /reef/scenarios/{scenario}/recipe-runs/{run_id} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-recipe-runs-run-id>`__
     - Read a recipe run
   * - `GET /reef/scenarios/{scenario}/recipe-runs/{run_id}/rounds/{round}/output <http-api-recipe-runs.rst#get-reef-scenarios-scenario-recipe-runs-run-id-rounds-round-output>`__
     - Read the output of a round
   * - `POST /reef/scenarios/{scenario}/recipe-runs/{run_id}/stop <http-api-recipe-runs.rst#post-reef-scenarios-scenario-recipe-runs-run-id-stop>`__
     - Stop a recipe run
   * - `GET /reef/scenarios/{scenario}/rounds/v1/round <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-round>`__
     - Read the round
   * - `GET /reef/scenarios/{scenario}/rounds/v1/state/{owner} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-state-owner>`__
     - List the keys of a state
   * - `GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-state-owner-key>`__
     - Read a state value
   * - `PUT /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key} <http-api-recipe-runs.rst#put-reef-scenarios-scenario-rounds-v1-state-owner-key>`__
     - Write a state value
   * - `DELETE /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key} <http-api-recipe-runs.rst#delete-reef-scenarios-scenario-rounds-v1-state-owner-key>`__
     - Remove a state value
   * - `POST /reef/scenarios/{scenario}/rounds/v1/propose <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-propose>`__
     - Propose a candidate
   * - `GET /reef/scenarios/{scenario}/rounds/v1/records <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-records>`__
     - List the scenario's records
   * - `GET /reef/scenarios/{scenario}/rounds/v1/records/{record_id} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-records-record-id>`__
     - Read one record
   * - `POST /reef/scenarios/{scenario}/rounds/v1/sets <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-sets>`__
     - Register a trajectory set
   * - `GET /reef/scenarios/{scenario}/rounds/v1/sets/{key} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-sets-key>`__
     - Read a trajectory set
   * - `POST /reef/scenarios/{scenario}/rounds/v1/tasks <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-tasks>`__
     - Register tasks
   * - `GET /reef/scenarios/{scenario}/rounds/v1/tasks <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-tasks>`__
     - List the tasks of a benchmark
   * - `GET /reef/scenarios/{scenario}/rounds/v1/tasks/{item_id}/archive <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-tasks-item-id-archive>`__
     - Download a task
   * - `POST /reef/scenarios/{scenario}/rounds/v1/train <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-train>`__
     - Train
   * - `GET /reef/scenarios/{scenario}/rounds/v1/train/{key} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-train-key>`__
     - Read a training
   * - `POST /reef/scenarios/{scenario}/rounds/v1/evaluations <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-evaluations>`__
     - Evaluate
   * - `GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-evaluations-key>`__
     - Read an evaluation
   * - `GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key}/rollouts/{task_index}/{repeat} <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-evaluations-key-rollouts-task-index-repeat>`__
     - Read a rollout of an evaluation
   * - `GET /reef/scenarios/{scenario}/rounds/v1/artifacts/{artifact_id}/tree <http-api-recipe-runs.rst#get-reef-scenarios-scenario-rounds-v1-artifacts-artifact-id-tree>`__
     - Read the files of an artifact
   * - `POST /reef/scenarios/{scenario}/rounds/v1/artifacts <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-artifacts>`__
     - Import an artifact
   * - `POST /reef/scenarios/{scenario}/rounds/v1/resume <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-resume>`__
     - Set when the next round opens
   * - `POST /reef/scenarios/{scenario}/rounds/v1/finish <http-api-recipe-runs.rst#post-reef-scenarios-scenario-rounds-v1-finish>`__
     - Finish the run

Status
~~~~~~

Liveness, readiness and the state of the deployment.

.. list-table::
   :header-rows: 1
   :widths: 66 34

   * - Route
     - What it does
   * - `GET /healthz <http-api-status.rst#get-healthz>`__
     - Check liveness
   * - `GET /readyz <http-api-status.rst#get-readyz>`__
     - Check readiness
   * - `GET /reef/status <http-api-status.rst#get-reef-status>`__
     - Read deployment status
