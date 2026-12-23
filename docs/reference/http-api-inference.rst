HTTP API: inference
===================

Reef sends a provider body to the engine of one artifact that the scenario serves, stores a record of the exchange,
and returns the answer with the record's ID: the receipt that a `report <http-api-records.rst#post-reef-report>`__
names.

How a request selects its artifact
----------------------------------

- **Model.** ``model`` that names a served artifact selects it; any other value means the active artifact.
- **Traffic split.** With a `split <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__, a request for
  the active artifact goes to its conversation's bucket. ``x-reef-session-key`` sets the bucket; without it, the
  system text, the first message and the first user message set it. A request without a message, or with
  ``previous_response_id`` and no session key, uses the active artifact. Rollout calls and requests that name an
  artifact skip the split. The record keeps ``artifact_id`` and ``metadata.traffic`` (bucket and weights).
- **Retry.** An aborted non-streaming answer, or an engine's refusal of the model name before any output, runs once
  more. A request that selected its artifact keeps it, or gets 503 with ``Retry-After: 1``; others can reach a new
  active artifact.
- **Streams.** A stream does not run again after its first frame. When it fails later, Reef closes the connection:
  the client reads a transport error and gets no receipt, and the record does not train.

Create a chat completion
------------------------

.. container:: endpoint

   ``POST /v1/chat/completions``

   **Served by:** `inference <services.rst#inference>`__

Answers an OpenAI Chat Completions request and stores its record.

**Request:** headers ``x-reef-scenario``, and optionally ``x-reef-session-key``, ``x-reef-tag-*``,
``x-reef-parent``, ``x-reef-rollout`` and ``x-reef-client-records-cut`` (`Headers <http-api.rst#headers>`__). Reef reads these keys of the provider body:

.. container:: config

   ``model`` : string
       A served artifact, or anything else for the active artifact.

   ``stream`` : boolean : false
       ``true`` for server-sent events.

   ``logprobs``, ``return_token_ids`` : boolean
       SGLang and vLLM: add ``choices[0].logprobs.content``, ``prompt_token_ids`` and ``choices[0].token_ids``; a
       stream sends token IDs in its last chunk. ``top_logprobs`` holds only the sampled token; SGLang puts the
       alternatives in ``choices[0].meta_info.output_top_logprobs``.

Sampling parameters pass through, with the scenario's ``serving_config``. A weight engine replaces ``lora_path``
with the served adapter.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-agent-record-id`` : header
       The receipt; none for a rollout call. A stream sends ``reef.agent_record_id`` in a chunk with empty
       ``choices`` before ``[DONE]``.

   ``x-reef-artifact-id`` : header
       The artifact that answered.

When the provider sends token usage, its usage chunk comes before the receipt chunk. The receipt chunk has empty
``choices``, carries ``reef.agent_record_id``, and does not repeat ``usage``; ``[DONE]`` follows it. A client that
reads only the last JSON chunk must therefore retain the latest non-null ``usage`` value until the terminator:

.. code:: python

   import json
   import os
   import urllib.request

   request = urllib.request.Request(
       "http://127.0.0.1:8900/v1/chat/completions",
       method="POST",
       headers={
           "Authorization": f"Bearer {os.environ['REEF_TOKEN']}",
           "Content-Type": "application/json",
           "x-reef-scenario": "hello-reef",
       },
       data=json.dumps({
           "model": "active",
           "messages": [{"role": "user", "content": "Say hello."}],
           "stream": True,
           "stream_options": {"include_usage": True},
       }).encode(),
   )

   usage = None
   receipt = None
   with urllib.request.urlopen(request) as response:
       for raw_line in response:
           line = raw_line.strip()
           if not line.startswith(b"data:"):
               continue
           data = line.removeprefix(b"data:").strip()
           if data == b"[DONE]":
               break
           event = json.loads(data)
           if event.get("usage") is not None:
               usage = event["usage"]
           if event.get("reef"):
               receipt = event["reef"]["agent_record_id"]

   print(usage)    # Retained from the provider's earlier usage chunk.
   print(receipt)  # reef.agent_record_id from the later receipt chunk.

**Errors:**

.. container:: errors

   400
       A body that is not a JSON object, that the handler refuses or that Reef cannot convert, or a streaming rollout
       call.
   404
       A scenario that does not exist or serves nothing.
   503
       While the artifact starts, the JSON ``{"error": {"type": "inference_starting", ...}}`` with ``Retry-After: 30``;
       after a failed start, type ``inference_start_failed``. Also when Reef cannot write the record: it never answers
       without one.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: 3f9c...
      x-reef-agent-record-id: 7d21...

      {"id": "chatcmpl-...", "choices": [{"message": {"role": "assistant", "content": "Hello."}}]}

Create a response
-----------------

.. container:: endpoint

   ``POST /v1/responses``

   **Served by:** `inference <services.rst#inference>`__

As ``POST /v1/chat/completions``, with an OpenAI Responses body. Reef `converts <../user-guide/connect-an-agent.rst#the-model-call>`__
the call for a model that answers Chat Completions.

**Request:** as for chat completions.

**Response:** as for chat completions. A stream sends ``reef.agent_record_id`` on ``response.completed`` or
``response.incomplete``.

Create a message
----------------

.. container:: endpoint

   ``POST /v1/messages``

   **Served by:** `inference <services.rst#inference>`__

As ``POST /v1/chat/completions``, with an Anthropic Messages body. Reef `converts <../user-guide/connect-an-agent.rst#the-model-call>`__
the call for a model that answers Chat Completions.

**Request:** as for chat completions. ``logprobs`` and ``return_token_ids`` add ``logprobs.content``,
``prompt_token_ids`` and ``token_ids`` as Reef extensions, in ``message_delta`` on a stream.

**Response:** as for chat completions. A stream sends ``reef.agent_record_id`` on ``message_stop``.

Count message tokens
--------------------

.. container:: endpoint

   ``POST /v1/messages/count_tokens``

   **Served by:** `inference <services.rst#inference>`__

As ``POST /v1/chat/completions``, with an Anthropic token count body. Reef stores a record.

**Request:** as for chat completions.

**Response:** as for chat completions.

Call a model with the scenario in the path
------------------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

``/v1/{route}`` with the scenario in the path, for a client without ``x-reef-scenario``, such as an installed
harness. ``route`` is ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

**Request:** as for ``/v1/{route}``.

**Response:** as for ``/v1/{route}``.

**Errors:**

.. container:: errors

   404
       Another ``route``.

Make an evaluation call
-----------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

A model call of an evaluation rollout, or of the ``src`` script of a recipe's round, without a record.

**Request:** as for ``/v1/{route}``, without a stream. The `evaluation token <http-api.rst#authentication>`__
opens it, and the round token of ``src`` while its round runs
(`Call the served model <http-api-recipe-runs.rst#call-the-served-model>`__).

**Response:** 200 with the engine's body and ``x-reef-artifact-id``.

**Errors:**

.. container:: errors

   400
       ``"stream": true``.
   403
       ``round_closed``: a round token whose round no longer runs ``src``.

Make a component's evaluation call
----------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

The evaluation call of a scenario with several components. Reef does not read ``component``.

**Request:** as for the evaluation call. A round token does not open this route (401).

**Response:** as for the evaluation call.

Call one artifact
-----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

Calls one served artifact, also one with weight 0, and stores the record. The split and ``x-reef-rollout`` do not
apply.

**Request:** as for ``/v1/{route}``.

**Response:** as for ``/v1/{route}``.

**Errors:**

.. container:: errors

   404
       An artifact that the scenario does not serve.
   503
       An artifact that starts, or whose start failed.

Make an evaluation call to one artifact
---------------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

The same call without a record.

**Request:** as for the recorded call, without a stream.

**Response:** 200 with the engine's body and ``x-reef-artifact-id``.

Read a serving binding
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/inference/target``

   **Served by:** `inference <services.rst#inference>`__

Reads the binding of one serving row, for one exact chat call. It reserves nothing.

**Request:** query ``model``: a row name of 1 to 256 characters; default ``active``.

**Response:** 200 with ``Cache-Control: no-store``:

.. container:: config

   ``model``, ``artifact_id`` : string
       The row name, which is the ``{artifact_id}`` of the attempt route, and its artifact.

   ``binding_id`` : string
       The SHA-256 of the row and its settings, as 64 lowercase hex characters.

   ``contract_version``, ``protocol``, ``streaming`` : constant
       ``1``, ``openai_chat_completions`` and ``false``.

**Errors:**

.. container:: errors

   400
       An empty ``model``, or one of more than 256 characters.
   404
       No row of that name.
   503
       Reef cannot read the serving state, or it changed during the read.

Run a bound chat call
---------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/chat/completions/attempt``

   **Served by:** `inference <services.rst#inference>`__

Runs one non-streaming chat call on the row of a binding, at most once, and stores its record.

**Request:** a Chat Completions body without a stream, and:

.. container:: config

   ``x-reef-binding-id`` : header
       The ``binding_id`` of ``GET .../inference/target``.

   ``x-reef-attempt-id`` : header
       The caller's ID of the attempt: 1 to 128 letters, digits or ``._:-``. Reef does not deduplicate on it.

**Response:** 200 with the engine's body, both headers, ``x-reef-artifact-id`` and ``x-reef-agent-record-id``.

**Errors:**

.. container:: errors

   400
       A missing or malformed header, or a stream. Binding headers on other model routes also return 400.
   404
       No row of that name.
   409
       The binding changed (read the target again), or the engine aborted the call.
   503
       Unreadable serving state, or the engine refused the binding (``Retry-After: 1``).

After a timeout or a lost answer, the call may have run: do not send it again.

Run a bound evaluation call
---------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/chat/completions/attempt``

   **Served by:** `inference <services.rst#inference>`__

The same bound call without a record.

**Request:** as for the recorded attempt.

**Response:** 200 with the engine's body, both binding headers and ``x-reef-artifact-id``.

Read inference startup status
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/inference/status``

   **Served by:** `inference <services.rst#inference>`__

Reads the startup state of a served artifact. The read starts nothing.

**Request:** query ``model``: ``active`` (default), or a served artifact ID or alias.

**Response:** 200 with ``Cache-Control: no-store``:

.. container:: config

   ``artifact_id`` : string
       The artifact.

   ``state`` : string
       ``pending``, ``starting``, ``ready`` or ``failed``. A published route stays ``ready`` while others start. A
       failed start runs again after 60 seconds, doubling to one hour; the same ``served`` mapping, an activation, a
       restore or a redeploy retries at once.

   ``error`` : string or null
       Why the start failed.

   ``engine`` : string or null
       For a ready artifact: ``warm``, ``starting`` or ``idle``. An idle engine starts on the next request.

   ``engine_detail`` : string or null
       What a starting engine does now.

   ``engine_replicas`` : object or null
       ``{serving, starting, replicas}``; each replica has ``id``, ``state``, ``started_at``, ``startup`` and
       ``load`` (``{running_requests, waiting_requests, output_tokens_per_second, measured_at}`` while serving).

   ``startup`` : object or null
       ``{steps, estimate_seconds}`` while starting. A step has ``phase`` (``prepare``, ``start``, ``load``),
       ``started_at``, ``ended_at`` (null while current) and ``detail``. Times are Unix seconds.

**Errors:**

.. container:: errors

   404
       An unknown scenario, or a model that it does not serve.
   503
       Unreadable startup state.

Routed deployments
------------------

With ``reef.routing-manifest`` (`Scenario routing <configuration-routing.rst>`__), a deployment that trains nothing
and has a service token sends ``POST /v1/chat/completions`` to external targets. Its scenarios mount no recipe: they
keep their records.

- When ``reef serve`` runs the router, Reef serves only that route, ``POST /reef/report`` and ``GET /healthz``; other
  routes return 404. A `managed deployment <configuration-routing.rst#managed-routing-lifecycle>`__ returns 503 to
  model requests until it opens admission.
- With the `external router lifecycle <configuration-routing.rst#external-router-lifecycle>`__, only that route with
  a manifest scenario is routed; the inference service adds ``GET /readyz``.

The routed request:

- **Request.** ``x-reef-scenario`` is a manifest scenario. ``model`` is the automatic model name, for which the router
  selects a target from the messages, or a target ID of the scenario, which pins it. Reef changes only ``model``, and
  every attempt keeps the target.
- **Response.** 200 with the target's body and ``x-reef-agent-record-id``; no ``x-reef-artifact-id``.
- **Record.** Each attempt stores an inference record with ``payload.metadata.routing``: ``target_id``, ``role``,
  ``provider_model``, ``model_revision``, ``identity_source``, ``snapshot_version``, ``router_config_hash``,
  ``original_selector``, ``reason`` (``default``, ``rule`` or ``explicit_pin``), ``rule_name``, ``policy_id``,
  ``policy_version``, ``purpose``, ``request_id``, ``attempt_index``, ``prior_attempt_ids``, ``execution_outcome``
  (``completed``, ``aborted``, ``error``, ``timeout``, ``cancelled``, ``unknown``), ``delivery_outcome``
  (``not_started``, ``incomplete``, ``unconfirmed``), ``client_visible`` and ``elapsed_seconds``. A pin has null
  ``router_config_hash`` and ``rule_name``. ``model_revision`` is the configured identity, not a check of the
  weights. Reef writes the record before it delivers the answer, so the delivery fields do not confirm receipt.
  Report on the receipt of the attempt that succeeded.
- **Errors**, before a target runs. Reef does not retry them or try another target; the text starts with the code.

  - 400: no scenario or model, an unknown target, the private entrypoint as ``model``, a repeated ``x-reef-*``,
    ``authorization``, ``x-api-key`` or ``content-type`` header, a client ``x-reef-routing-*``,
    ``x-reef-sr-decision``, ``x-selected-model`` or nonempty ``x-reef-artifact-id``, a body with repeated keys or
    non-finite numbers, ``x-reef-rollout`` (``unsupported_rollout``), or messages that the router cannot classify.
  - 403: a scenario that the manifest does not list (``unknown_scenario``), or another scenario's target
    (``target_not_allowed``).
  - 408: a managed deployment's body that did not arrive within 30 seconds.
  - 413: a router request over 10 MiB. 429: a full router. 504: a router timeout.
  - 502: a malformed router reply, a selection that does not fit the manifest, or refused router credentials.
  - 503: a disabled target, an unreachable router (``routing_unavailable``), or a router runtime that is not verified
    or changed (``routing_unpublished``, ``routing_runtime_changed``).
