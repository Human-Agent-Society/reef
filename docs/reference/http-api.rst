HTTP API
========

Use HTTP to call a model, send feedback or manage a deployment. Reef accepts OpenAI Chat Completions,
OpenAI Responses and Anthropic Messages. Reef-specific operations use ``/reef/*``.

`Connect an agent <../user-guide/connect-an-agent.rst>`__ walks through a request and its report.
For Python code that processes feedback inside a recipe, see `Python protocols <python-protocols.rst>`__.

Endpoints
---------

Each page holds the endpoints of one resource, one section per endpoint: its route, the services that answer it, then
its request, response, errors and an example. ``reef serve`` runs every `service <services.rst>`__ in one process;
**Served by** names the ones that answer when they run apart.

.. list-table::
   :header-rows: 1
   :widths: 18 64 18

   * - Page
     - What it covers
     - Served by
   * - `Inference <http-api-inference.rst>`__
     - Model calls in the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages formats, and the calls of evaluation rollouts.
     - inference
   * - `Records <http-api-records.rst>`__
     - Reports about earlier calls, stored records and the operation history.
     - control, data
   * - `Scenarios <http-api-scenarios.rst>`__
     - Create and list scenarios; read and update their settings; restore, redeploy and archive them; give a recipe a command.
     - control, data
   * - `Artifacts <http-api-artifacts.rst>`__
     - List artifacts, read their files and import new ones.
     - control, data
   * - `Training <http-api-training.rst>`__
     - Training requests, jobs, the training start, samples and sample processing.
     - control, data
   * - `Evaluation <http-api-evaluation.rst>`__
     - Start, read, cancel, retry and resume evaluations; read their rollouts, calls and trajectories.
     - control, data
   * - `Harness <http-api-harness.rst>`__
     - Harness trees, harness artifacts and adapters, and the pages of steps and training requests.
     - harness, control
   * - `Data items <http-api-data-items.rst>`__
     - Read, change and delete items; deleted items, collections and the sets that a scenario holds.
     - data
   * - `Data uploads <http-api-data-upload.rst>`__
     - Upload trajectories, tasks, records and artifacts; background imports and exports.
     - data
   * - `Recipe runs <http-api-recipe-runs.rst>`__
     - Start, read and stop a scenario's recipe run; what the scripts of its rounds read and write with their round token.
     - control
   * - `Status <http-api-status.rst>`__
     - Liveness, readiness and the state of the deployment.
     - all

Authentication
--------------

Send ``Authorization: Bearer <token>``, or ``x-api-key`` without an ``Authorization`` header. Set accepted tokens in
``reef.tokens`` (`Server settings <configuration-settings.rst#server>`__); without one,
authentication is off. Each token opens every route; a gateway in front of Reef sets per-user permissions.
``/healthz``, ``/readyz`` and CORS preflights need no token. A failed check returns 401 ``invalid service token``.

Four credentials open fewer routes; Reef never reads a token from a query:

- **Evaluation token:** a recipe's own evaluation calls get it. It opens only the ``POST`` evaluation calls:
  ``/reef/scenarios/{scenario}/evaluation/v1/*``, and the same path after ``components/{component}`` or
  ``artifacts/{artifact_id}``
  (`Inference <http-api-inference.rst#post-reef-scenarios-scenario-evaluation-v1-route>`__).
- **Round token:** each script of a recipe's round gets one. It opens only the round routes of its scenario while its
  round runs the script (`Recipe runs <http-api-recipe-runs.rst>`__). The token of ``src`` also opens the ``POST``
  calls ``/reef/scenarios/{scenario}/evaluation/v1/*`` of its scenario
  (`Call the served model <http-api-recipe-runs.rst#call-the-served-model>`__).
- **Page key:** the ``key`` of a returned ``page_path``. It opens the two harness pages of one scenario.
- **Signed URL:** ``?signed=1`` on a download returns a URL that opens it until it expires
  (`archive <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id-archive>`__).

Headers
-------

.. container:: config

   ``x-reef-scenario`` : request
       The scenario, when the path does not name it: model requests, reports, record imports, training requests and
       harness routes need it (else 400).

   ``x-reef-tag-<name>`` : request
       Stored in ``metadata.tags`` of an inference record; Reef does not read it. ``x-reef-tag-artifact_id`` names
       the client's harness.

   ``x-reef-parent`` : request
       The receipt of the earlier call of the same scenario that this model call follows. Stored in
       ``metadata.parent`` of the inference record. Reef links the call to that call when the call's messages continue
       it; otherwise Reef links it by its messages, as without the header. A recipe can read it as the order of the
       turns, also when the messages do not continue, such as after an agent rewrote its transcript.

   ``x-reef-rollout`` : request
       ``1`` or ``true``: a call of Reef's own rollouts, without a record; a stream returns 400.

   ``x-reef-client-records-cut`` : request
       ``1`` or ``true``: the client appends the record of a stream that it cuts (``POST /reef/records``), such as
       a gateway that ends the stream with its own text. Reef then keeps no record of a stream that the client cut.
       It still records a stream that fails for another reason, and a stream that the client cuts after Reef appended
       its record, while its receipt goes out.

   ``x-reef-agent-record-id`` : response
       The receipt of a model request.

   ``x-reef-artifact-id`` : response
       The artifact that answered, or of a harness tree.

A body can hold 64 MiB, a record import 10 MiB.

Errors
------

A refused request gets this JSON body, with the status in the table below:

.. code-block:: json

   {
     "error": {
       "code": "scenario_not_found",
       "message": "unknown scenario 'math'",
       "retryable": false,
       "details": {}
     },
     "request_id": "4f0c2a9e8d1b4c7e9a3f5b6d2e1c0a98"
   }

- ``code`` names the failure in lower-case words joined by ``_``. Act on the code, not on the message: the message
  is for a person and can change.
- ``retryable`` is ``true`` when the same request can pass later without a change, such as ``commit_pending``,
  ``model_not_ready`` or an unavailable store. When Reef knows the wait, the answer also has ``Retry-After``.
- ``details`` holds the fields of some failures: ``max_body_bytes`` of a 413, the ``key`` of a refused JSON value,
  and the ``upstream_status`` of a failed engine. It is an empty object for the others.
- ``request_id`` is also in the ``X-Request-ID`` header. Reef logs it with the failure.

A refusal without a more specific code has the code of its status: ``invalid_request`` (400), ``unauthenticated``
(401), ``forbidden`` (403), ``not_found`` (404), ``method_not_allowed`` (405), ``conflict`` (409),
``limit_exceeded`` (413) or ``unavailable`` (503).

The model routes (``/v1/*`` and the routes below ``/reef/scenarios/{scenario}`` that end in ``/v1/...``) answer
as a model provider does: the error's text, or a JSON body that its section names. An inference status read is not
a model route.

.. list-table::
   :header-rows: 1
   :widths: 12 88

   * - Status
     - When
   * - 400
     - An invalid body, query or header, or a value that the recipe or store refuses.
   * - 401
     - A missing or wrong credential.
   * - 403
     - An origin that ``reef.console-origins`` does not list, a ``recipe`` change without the service token, or an
       engine's 403.
   * - 404
     - An unknown scenario, artifact, item, evaluation or route.
   * - 409
     - A known ID with other content, a change while a training commit waits, a deleted scenario's name,
       ``reef.max-scenarios`` reached, or two aborted attempts.
   * - 413
     - A body over its limit.
   * - 501
     - An operation that the store or backend does not support.
   * - 502, 504
     - An engine that failed or returned no JSON object; one that did not answer within ``inference.timeout-s``.
   * - 503
     - A store, engine or route that is not available, a record that Reef cannot write, or a full scenario cache
       (with ``Retry-After``).

An engine's 4xx keeps its message. Reef keeps 400, 401, 402, 403, 404, 408, 409, 422 and 429, with the engine's
``Retry-After``, and returns 400 for other 4xx. Its code is ``upstream_error``, or ``rate_limit``,
``payment_required`` or ``access_denied`` when the engine names that limit.

Pagination
----------

A list returns a page and a cursor. Send the cursor back in the query parameter that the route names, such as
``after``; it is null on the last page. Pages can change between reads.

Browser consoles
----------------

``reef.console-origins`` lists the exact origins that may call Reef from a browser, with ``GET``, ``POST`` and
``DELETE`` and the headers ``Authorization``, ``Content-Type`` and ``x-reef-scenario``. They can read
``x-reef-agent-record-id`` and ``x-reef-artifact-id``. Without the setting, Reef sends no CORS headers; other origins
get 403.
