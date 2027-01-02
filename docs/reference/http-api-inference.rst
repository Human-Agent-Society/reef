HTTP API: inference
===================

Reef sends the body of a model call to the engine of one artifact that the scenario serves. It stores a record of the
exchange, and returns the answer with the record's ID. This ID is the **receipt** that a `report
<http-api-records.rst#post-reef-report>`__ names.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - To
     - Call
   * - Call the model as an agent
     - ``/v1/chat/completions``, ``/v1/responses`` or ``/v1/messages``, with the scenario in ``x-reef-scenario``
   * - The same, from a client that cannot send a header
     - ``/reef/scenarios/{scenario}/v1/{route}``
   * - Call the model in an evaluation, without a record
     - ``/reef/scenarios/{scenario}/evaluation/v1/{route}``
   * - Call a model outside Reef that ``inference.models`` names
     - ``/reef/scenarios/{scenario}/models/{model}/v1/{route}``
   * - Call one artifact
     - ``/reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route}``
   * - Call exactly the artifact and settings that you read before
     - ``GET /reef/scenarios/{scenario}/inference/target``, then a `bound call
       <#post-reef-scenarios-scenario-artifacts-artifact-id-v1-chat-completions-attempt>`__
   * - Wait until an artifact answers
     - ``GET /reef/scenarios/{scenario}/inference/status``

How a request selects its artifact
----------------------------------

- **Model.** ``model`` that names a served artifact selects it. Any other value means the active artifact; use
  ``active``.
- **Traffic split.** With a `split <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__, each conversation
  that names no artifact goes to one of 100 buckets, and the weights share out the buckets. The bucket comes from
  ``x-reef-session-key``. Without it, it comes from the system text, the first message and the first user message.

  - A conversation stays in its bucket. A changed weight can give the bucket to another artifact.
  - The active artifact answers when Reef cannot identify the conversation: a request without a message, or with
    ``previous_response_id`` and no session key. It also answers when the selected artifact has no route yet.
  - Rollout calls and requests that name an artifact skip the split.
  - The record keeps ``artifact_id`` and ``metadata.traffic`` (the bucket and the weights).

- **Weight loads.** An engine refuses calls while it loads weights. Reef holds such a call, streaming or not, and sends
  it again until the engine accepts it. After 60 seconds, or ``inference.timeout-s`` when that is shorter, the answer is
  503 with ``Retry-After: 1``. Give the client a time limit longer than the load. A call with binding headers is not
  held: it gets the 503 at once.
- **Aborted answers.** Reef runs a call once more when the engine aborts a non-streaming answer. A second abort is 409.
- **The artifact of a retry.** In both cases, a request that selected its artifact keeps it, or gets 503 with
  ``Retry-After: 1`` at once when the artifact is no longer served. Another request can reach a new active artifact.
- **Streams.** A stream does not run again after its first frame. When it fails later, Reef closes the connection: the
  client reads a transport error and gets no receipt. When the engine aborts it, the stream ends normally, but without
  a receipt. Neither record trains.
- **Unencodable or unlinkable records.** After an engine or provider answers, only an unavailable store may cost the
  client its answer (HTTP 503). If building, encoding, or linking the record fails on its bodies (for example, a lone
  UTF-16 surrogate in ``tool_use.input`` or response text, an integer over Python's digit limit, or malformed message
  fields), all four record writers (inference service, routed inference, evaluation calls, and ``RunCallStore``) store
  a fallback record instead:

  - ``payload.raw_record`` holds ``{"encoding": "ascii_json", "reason": "<error>", "request_json": "<ASCII JSON>",
    "response_json": "<ASCII JSON>"}``. Non-ASCII characters, including lone surrogates, are escaped as ASCII, and
    non-finite floats (``NaN``, ``Infinity``, ``-Infinity``) are written as strings so the stored text is valid
    RFC 8259 UTF-8 JSON. When JSON encoding fails, the encoder falls back to JSON-encoded ``repr(value)``, and if
    ``repr`` also fails (for example, a container holding an integer over Python's digit limit), it falls back to
    ``"<unencodable <type>>"``, which loses the body contents. The original bodies are preserved only when retained by
    the JSON or ``repr`` encoder.
  - Conversation fields (``messages``, ``input``, ``system``, ``instructions``, ``tools``) are omitted so trajectory
    indexing never parses the unencodable bodies, and ``payload.response`` is ``{}`` (recording ``text_available: False``
    in the ATIF step patch while keeping ``raw_record`` in ``extra.reef.records[i].payload``). A reader tells a
    fallback record from an empty reply by the presence of ``payload.raw_record``.
  - Valid ``artifact_id`` and finite UTF-8 ``metadata`` (or ``metadata.traffic`` / ``metadata.routing`` when client
    metadata cannot be encoded) are preserved.

Create a chat completion
------------------------

.. container:: endpoint

   ``POST /v1/chat/completions``

   **Served by:** `inference <services.rst#inference>`__

Answers an OpenAI Chat Completions request and stores its record.

**Request:** the JSON body of the OpenAI API. Reef reads these headers and keys:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``x-reef-session-key`` : header : none
       Your ID of the conversation. It keeps the conversation in one bucket of a `traffic split
       <#how-a-request-selects-its-artifact>`__.

   ``x-reef-tag-<name>``, ``x-reef-parent``, ``x-reef-rollout``, ``x-reef-client-records-cut`` : headers : none
       See `Headers <http-api.rst#headers>`__.

   ``model`` : string : the active artifact
       The ID of a served artifact, or ``active``.

   ``messages`` : list : required
       The conversation, as in the OpenAI API.

   ``stream`` : boolean : false
       ``true`` for server-sent events.

   ``logprobs`` : boolean : false
       SGLang and vLLM: add ``choices[0].logprobs.content``. Its ``top_logprobs`` holds only the sampled token; SGLang
       puts the alternatives in ``choices[0].meta_info.output_top_logprobs``.

   ``return_token_ids`` : boolean : false
       SGLang and vLLM: add ``prompt_token_ids`` and ``choices[0].token_ids``. A stream sends them in its last chunk.
       The record has them also without this field (``inference.record-token-ids``), and training then uses these tokens
       instead of rendering the text of the call again.

Sampling parameters pass through, with the scenario's ``serving_config``. A weight engine replaces ``lora_path`` with
the served adapter. SGLang takes its own fields in ``sglang_sampling_params``, and vLLM in ``vllm_sampling_params``.
For SGLang, an unknown field or a value that the engine cannot use gives 400. So do ``stop_regex``, ``n``,
``beam_width`` and ``custom_params``, and more than 20 ``top_logprobs``.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-agent-record-id`` : header
       The receipt. Missing for a rollout call and for a stream.

   ``x-reef-artifact-id`` : header
       The artifact that answered.

   ``reef.agent_record_id`` : stream field
       The receipt of a stream, in a chunk with empty ``choices`` before ``data: [DONE]``.

With ``"stream_options": {"include_usage": true}``, the chunk with the token usage comes before the receipt chunk. The
receipt chunk has no ``usage``. A client that reads only the last chunk therefore misses the usage: keep the last
``usage`` that is not null until ``data: [DONE]``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-agent-record-id: 7d21

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

The end of the same call with ``"stream": true``:

.. container:: example

   .. code:: text

      data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "my-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

      data: {"object":"chat.completion.chunk","id":"chatcmpl-1","model":"my-model","choices":[],"reef":{"agent_record_id":"7d21"}}

      data: [DONE]

**Errors:** an engine's own 4xx also passes through (`Errors <http-api.rst#errors>`__).

.. container:: errors

   400
       No scenario, a body that is not a JSON object, that the handler refuses or that Reef cannot convert, or a
       streaming rollout call.
   404
       A scenario that does not exist or serves nothing.
   409
       The engine aborted the call twice. Send it again.
   502
       The engine failed, or its answer cannot be used.
   503
       The artifact starts: the JSON ``{"error": {"type": "inference_starting", ...}}`` with ``Retry-After: 30``. Or its
       start failed: type ``inference_start_failed``; read the `startup status
       <#get-reef-scenarios-scenario-inference-status>`__. Or Reef cannot write the record: it never answers without
       one.
   504
       The engine did not answer within ``inference.timeout-s``.

Create a response
-----------------

.. container:: endpoint

   ``POST /v1/responses``

   **Served by:** `inference <services.rst#inference>`__

Answers an OpenAI Responses request and stores its record. Reef `converts
<../user-guide/connect-an-agent.rst#the-model-call>`__ the call for a model that answers Chat Completions.

**Request:** the JSON body of the OpenAI API. Reef reads these headers and keys:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``x-reef-session-key`` : header : none
       Your ID of the conversation. It keeps the conversation in one bucket of a `traffic split
       <#how-a-request-selects-its-artifact>`__.

   ``x-reef-tag-<name>``, ``x-reef-parent``, ``x-reef-rollout``, ``x-reef-client-records-cut`` : headers : none
       See `Headers <http-api.rst#headers>`__.

   ``model`` : string : the active artifact
       The ID of a served artifact, or ``active``.

   ``input`` : string or list : required
       The input, as in the OpenAI API.

   ``stream`` : boolean : false
       ``true`` for server-sent events.

**Response:** 200 with a Responses body and:

.. container:: config

   ``x-reef-agent-record-id`` : header
       The receipt. Missing for a rollout call and for a stream.

   ``x-reef-artifact-id`` : header
       The artifact that answered.

   ``reef.agent_record_id`` : stream field
       The receipt of a stream, on ``response.completed`` or ``response.incomplete``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/v1/responses \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" -d '{"model": "active", "input": "Say hello."}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-agent-record-id: 7d21

      {"id": "resp_1", "object": "response", "status": "completed", "model": "my-model",
       "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                   "content": [{"type": "output_text", "text": "Hello.", "annotations": []}]}],
       "usage": {"input_tokens": 9, "output_tokens": 2, "total_tokens": 11}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__. When
Reef converts the request to another API, it answers 400 and names a field that the other API cannot express, such as
``previous_response_id``. A handler that speaks the Responses API itself may accept it.

Create a message
----------------

.. container:: endpoint

   ``POST /v1/messages``

   **Served by:** `inference <services.rst#inference>`__

Answers an Anthropic Messages request and stores its record. Reef `converts
<../user-guide/connect-an-agent.rst#the-model-call>`__ the call for a model that answers Chat Completions.

**Request:** the JSON body of the Anthropic API. Reef reads these headers and keys:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``x-reef-session-key`` : header : none
       Your ID of the conversation. It keeps the conversation in one bucket of a `traffic split
       <#how-a-request-selects-its-artifact>`__.

   ``x-reef-tag-<name>``, ``x-reef-parent``, ``x-reef-rollout``, ``x-reef-client-records-cut`` : headers : none
       See `Headers <http-api.rst#headers>`__.

   ``model`` : string : the active artifact
       The ID of a served artifact, or ``active``.

   ``messages`` : list : required
       The conversation, as in the Anthropic API.

   ``max_tokens`` : integer
       The most tokens of the answer, as in the Anthropic API.

   ``stream`` : boolean : false
       ``true`` for server-sent events.

   ``logprobs``, ``return_token_ids`` : boolean : false
       Reef extensions for SGLang and vLLM: add ``logprobs.content``, and ``prompt_token_ids`` and ``token_ids``. A
       stream sends them in ``message_delta``.

**Response:** 200 with a Messages body and:

.. container:: config

   ``x-reef-agent-record-id`` : header
       The receipt. Missing for a rollout call and for a stream.

   ``x-reef-artifact-id`` : header
       The artifact that answered.

   ``reef.agent_record_id`` : stream field
       The receipt of a stream, on ``message_stop``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/v1/messages \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "max_tokens": 64, "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-agent-record-id: 7d21

      {"id": "msg_1", "type": "message", "role": "assistant", "model": "my-model",
       "content": [{"type": "text", "text": "Hello."}], "stop_reason": "end_turn", "stop_sequence": null,
       "usage": {"input_tokens": 9, "output_tokens": 2}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__. When
Reef converts the request to another API, it answers 400 and names a part that the other API cannot express, such as a
document block. A handler that speaks the Messages API itself may accept it.

Count message tokens
--------------------

.. container:: endpoint

   ``POST /v1/messages/count_tokens``

   **Served by:** `inference <services.rst#inference>`__

Counts the tokens of an Anthropic Messages request. Reef does not convert this call: the model's API must answer it.

**Request:** the JSON body of the Anthropic API, without a stream:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``model`` : string : the active artifact
       The ID of a served artifact, or ``active``.

   ``messages`` : list : required
       The conversation, as in the Anthropic API.

**Response:** 200 with the body of the Anthropic API and the headers of ``POST /v1/messages``. Reef stores a record of
this call too.

.. container:: config

   ``input_tokens`` : integer
       The number of tokens.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/v1/messages/count_tokens \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: json

      {"input_tokens": 9}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__.

Call a model with the scenario in the path
------------------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

The same call as ``/v1/{route}``, for a client that cannot send ``x-reef-scenario``, such as an installed harness.

**Request:**

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   ``x-reef-session-key`` : header : none
       Your ID of the conversation. It keeps the conversation in one bucket of a `traffic split
       <#how-a-request-selects-its-artifact>`__.

   ``x-reef-tag-<name>``, ``x-reef-parent``, ``x-reef-rollout``, ``x-reef-client-records-cut`` : headers : none
       See `Headers <http-api.rst#headers>`__.

   body : JSON object : required
       The body of ``/v1/{route}``.

**Response:** that of ``/v1/{route}``, with the receipt.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/reef/scenarios/hello-reef/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-agent-record-id: 7d21

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__, and:

.. container:: errors

   404
       Another ``route``.

Make an evaluation call
-----------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

Calls the scenario's model without a record. Evaluation rollouts use it, and the ``src`` script of a recipe's round.

**Request:** the `evaluation token <http-api.rst#authentication>`__ opens this route, and so does the round token of
``src`` while its round runs (`Call the served model <http-api-recipe-runs.rst#call-the-served-model>`__).

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   body : JSON object : required
       The body of ``/v1/{route}``, without a stream.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-artifact-id`` : header
       The artifact that answered. There is no receipt.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i http://127.0.0.1:8900/reef/scenarios/hello-reef/evaluation/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__, and:

.. container:: errors

   400
       ``"stream": true``.
   403
       ``round_closed``: a round token whose round no longer runs ``src``.

Call a named model
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/models/{model}/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

Calls a model outside Reef that `inference.models <configuration-inference.rst#name-models-outside-reef>`__ names. Reef
puts the provider's model ID in the body, adds the provider's key and sends the call. It makes no record and starts
no engine.

**Request:** the round token of ``src`` opens this route for its own scenario while its round runs, and so does a
service token (`authentication <http-api.rst#authentication>`__).

.. container:: config

   ``scenario`` : path : required
       The scenario of the round token. With a service token, Reef does not check that it exists.

   ``model`` : path : required
       A name of ``inference.models``.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   body : JSON object : required
       The body of ``/v1/{route}``. Reef replaces its ``model``. ``"stream": true`` streams.

Reef converts a call to the API of the entry, and the answer back:

.. list-table::
   :header-rows: 1

   * - ``route``
     - ``api: openai``
     - ``api: anthropic``
     - ``api: responses``
   * - ``chat/completions``
     - Unchanged
     - Converted, without streams
     - Converted, without streams
   * - ``messages``
     - Converted
     - Unchanged
     - 400
   * - ``responses``
     - Converted
     - 400
     - Unchanged
   * - ``messages/count_tokens``
     - 400
     - Unchanged
     - 400

So ``chat/completions`` reaches every model. For ``anthropic`` and ``responses``:

- ``"stream": true`` returns 400.
- The Messages API needs a limit for the answer. Without ``max_tokens`` or ``max_completion_tokens``, Reef sends 32000.
  A model that allows fewer tokens refuses that, so name a limit for it.
- Messages have text and images. An image has a ``data:`` or an ``https:`` URL. Tools are functions.
- The conversation is in ``messages``. The fields that Reef makes from it return 400: ``input`` and ``instructions`` for
  ``responses``, and ``system`` for ``anthropic``.
- ``store`` goes to a Responses provider. The Messages API has no such field, so Reef leaves it out there.
- Reef also leaves out ``metadata``, ``prompt_cache_key``, ``safety_identifier``, ``service_tier`` and ``user``.
- Another field that the API does not have, such as ``logprobs``, goes to the provider, which can refuse it.

A call cannot use what a Responses provider stored, because every scenario calls it with the same key. These return 400:

- a value of ``previous_response_id``, ``conversation`` or ``prompt``, and ``"background": true``
- an item of ``input`` that names a stored item: an ``item_reference``, or a ``reasoning`` item without its
  ``encrypted_content``

Send the whole conversation: in ``messages`` for ``chat/completions``, and in ``input`` for ``responses``. To send
reasoning back in ``input``, ask for it with ``"include": ["reasoning.encrypted_content"]``.

**Response:** 200 with an answer in the format of ``route``, whatever ``api`` the entry has. ``chat/completions``
always returns a chat completion. Where the table says *Unchanged*, this is the provider's own body. The provider's
other headers do not reach the caller.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/models/judge/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-5",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:**

.. container:: errors

   400
       A body that is no JSON object, a call that Reef cannot convert to the API of the entry, or one that uses what a
       Responses provider stored. The provider's own 400 starts with ``model '<name>' returned 400``.
   401
       A missing or wrong token, the round token of the tests or of another scenario, or an evaluation token.
   403
       ``round_closed``: a round token whose round no longer runs ``src``.
   404
       A name that ``inference.models`` does not have; the message lists the names. Or another ``route``.
       Each name, in a deployment with ``reef.routing-manifest``.
   502
       The provider answers 5xx, a redirect or no JSON object, or Reef cannot reach it.
   504
       The provider does not answer within ``timeout-s`` of the entry.

The provider's 401, 402, 403, 404, 408, 409, 422, 425 and 429 keep their status, and another 4xx becomes 400. The answer
has the first 400 characters of the provider's message. The entry's key shows as ``***``. Reef leaves out a message
that is not JSON or that has the key in an escaped form. The log of the service has the name of the model and the
status, not the message.

A stream that fails after its first event ends with a closed connection. The client reads a transport error.

Make a component's evaluation call
----------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/components/{component}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

The evaluation call of a scenario with several components.

**Request:** the evaluation token opens this route; a round token does not (401).

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``component`` : path : required
       A component's name. Reef does not read it.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   body : JSON object : required
       The body of ``/v1/{route}``, without a stream.

**Response:** that of the `evaluation call <#post-reef-scenarios-scenario-evaluation-v1-route>`__.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i \
        http://127.0.0.1:8900/reef/scenarios/hello-reef/components/weights/evaluation/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__, and:

.. container:: errors

   400
       ``"stream": true``.

Call one artifact
-----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

Calls one served artifact and stores the record. The traffic split and ``x-reef-rollout`` do not apply.

**Request:**

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``artifact_id`` : path : required
       A served artifact, also one with weight 0.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   body : JSON object : required
       The body of ``/v1/{route}``.

**Response:** that of ``/v1/{route}``, with the receipt.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i \
        http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts/artifact:b2/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:b2
      x-reef-agent-record-id: 7d21

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:** those of `POST /v1/chat/completions <#post-v1-chat-completions>`__, and:

.. container:: errors

   404
       An artifact that the scenario does not serve. Serve it first, also with weight 0
       (`Served artifacts <http-api-scenarios.rst#served-artifacts>`__).
   503
       An artifact that starts, or whose start failed.

Make an evaluation call to one artifact
---------------------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/{route}``

   **Served by:** `inference <services.rst#inference>`__

Calls one served artifact without a record. The evaluation of an artifact uses it.

**Request:** the evaluation token opens this route; a round token does not (401).

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``artifact_id`` : path : required
       A served artifact, also one with weight 0.

   ``route`` : path : required
       ``chat/completions``, ``responses``, ``messages`` or ``messages/count_tokens``.

   body : JSON object : required
       The body of ``/v1/{route}``, without a stream.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-artifact-id`` : header
       The artifact that answered. There is no receipt.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i \
        http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts/artifact:b2/evaluation/v1/chat/completions \
        -H "Authorization: Bearer $REEF_TOKEN" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:b2

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:** those of the `recorded call <#post-reef-scenarios-scenario-artifacts-artifact-id-v1-route>`__, and:

.. container:: errors

   400
       ``"stream": true``.

Read a serving binding
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/inference/target``

   **Served by:** `inference <services.rst#inference>`__

Reads the **binding** of a served model: the ID of its artifact and settings at this moment. A bound call then runs only
if nothing changed. The read reserves nothing.

**Request:** query parameters:

.. container:: config

   ``model`` : string : ``active``
       ``active`` or the ID of a served artifact, 1 to 256 characters.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``model`` : string
       The model that you asked for. It is the ``{artifact_id}`` in the path of the bound call.

   ``artifact_id`` : string
       The artifact that it names now.

   ``binding_id`` : string
       The SHA-256 of the artifact's route and its settings, as 64 lowercase hex digits.

   ``contract_version`` : integer
       ``1``.

   ``protocol`` : string
       ``openai_chat_completions``.

   ``streaming`` : boolean
       ``false``: a bound call does not stream.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/inference/target \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"contract_version": 1, "model": "active", "artifact_id": "artifact:a1",
       "binding_id": "5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b",
       "protocol": "openai_chat_completions", "streaming": false}

**Errors:**

.. container:: errors

   400
       An empty ``model``, or one of more than 256 characters.
   404
       The scenario serves no such model.
   503
       Reef cannot read the serving state, or it changed during the read. Try again.

Run a bound chat call
---------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/v1/chat/completions/attempt``

   **Served by:** `inference <services.rst#inference>`__

Runs one non-streaming chat call on a binding, at most once, and stores its record. Use it when the call must reach
exactly the artifact and settings that you read.

**Request:**

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``artifact_id`` : path : required
       The ``model`` of the binding, such as ``active``.

   ``x-reef-binding-id`` : header : required
       The ``binding_id`` of `GET .../inference/target <#get-reef-scenarios-scenario-inference-target>`__.

   ``x-reef-attempt-id`` : header : required
       Your ID of the attempt: 1 to 128 letters, digits or ``._:-``. Reef returns it, and does not deduplicate on it.

   body : JSON object : required
       A Chat Completions body without a stream.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-artifact-id`` : header
       The artifact that answered.

   ``x-reef-binding-id``, ``x-reef-attempt-id`` : headers
       The values of the request.

   ``x-reef-agent-record-id`` : header
       The receipt.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i \
        http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts/active/v1/chat/completions/attempt \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-binding-id: 5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b" -H "x-reef-attempt-id: try-1" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-binding-id: 5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b
      x-reef-attempt-id: try-1
      x-reef-agent-record-id: 7d21

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:**

.. container:: errors

   400
       A missing or malformed header, or a stream. The binding headers on another model route also return 400.
   404
       The scenario serves no such model.
   409
       The binding changed: read the target again. Or the engine aborted the call.
   502
       The engine failed, or its answer cannot be used. The call may have run.
   503
       Reef cannot read the serving state, or the engine refused the binding (``Retry-After: 1``).
   504
       The engine did not answer in time. The call may have run.

After a timeout or a lost answer, do not send the call again: it may have run.

Run a bound evaluation call
---------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts/{artifact_id}/evaluation/v1/chat/completions/attempt``

   **Served by:** `inference <services.rst#inference>`__

Runs one non-streaming chat call on a binding, at most once, without a record.

**Request:** the evaluation token opens this route.

.. container:: config

   ``scenario`` : path : required
       The scenario.

   ``artifact_id`` : path : required
       The ``model`` of the binding, such as ``active``.

   ``x-reef-binding-id`` : header : required
       The ``binding_id`` of `GET .../inference/target <#get-reef-scenarios-scenario-inference-target>`__.

   ``x-reef-attempt-id`` : header : required
       Your ID of the attempt: 1 to 128 letters, digits or ``._:-``. Reef returns it, and does not deduplicate on it.

   body : JSON object : required
       A Chat Completions body without a stream.

**Response:** 200 with the engine's body and:

.. container:: config

   ``x-reef-artifact-id`` : header
       The artifact that answered.

   ``x-reef-binding-id``, ``x-reef-attempt-id`` : headers
       The values of the request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -i \
        http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts/active/evaluation/v1/chat/completions/attempt \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-binding-id: 5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b" -H "x-reef-attempt-id: try-1" \
        -H "Content-Type: application/json" \
        -d '{"model": "active", "messages": [{"role": "user", "content": "Say hello."}]}'

   .. code:: text

      HTTP/1.1 200 OK
      x-reef-artifact-id: artifact:a1
      x-reef-binding-id: 5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b5f6b
      x-reef-attempt-id: try-1

      {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
       "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}

**Errors:**

.. container:: errors

   400
       A missing or malformed header, or a stream. The binding headers on another model route also return 400.
   404
       The scenario serves no such model.
   409
       The binding changed: read the target again. Or the engine aborted the call.
   502
       The engine failed, or its answer cannot be used. The call may have run.
   503
       Reef cannot read the serving state, or the engine refused the binding (``Retry-After: 1``).
   504
       The engine did not answer in time. The call may have run.

After a timeout or a lost answer, do not send the call again: it may have run.

Read inference startup status
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/inference/status``

   **Served by:** `inference <services.rst#inference>`__

Reads whether a served artifact answers requests yet. Poll it after a change of what the scenario serves. The read
starts nothing.

**Request:** query parameters:

.. container:: config

   ``model`` : string : ``active``
       ``active``, or a served artifact ID or alias.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``artifact_id`` : string or null
       The artifact that the scenario asks inference to serve for ``model``; the same as ``requested_artifact_id``.

   ``requested_artifact_id`` : string or null
       The artifact that the scenario asks inference to serve for ``model``. Null for ``not_serving``.

   ``served_artifact_id`` : string or null
       The artifact that the published route of ``model`` serves now. While a new artifact starts, this is still the
       old one. Null when no route serves ``model``.

   ``generation`` : integer or null
       Grows each time the scenario asks for another serving: a new artifact, mapping, withdrawal or retry. Use it to
       tell a new request from the one that you saw. Null when the scenario has never asked.

   ``state`` : string
       ``pending``, ``starting``, ``ready``, ``failed`` or ``not_serving``. An artifact with a published route stays
       ``ready`` while others start. ``not_serving``: the scenario asked for no serving yet, or it serves nothing
       (``serves: false``, or an empty ``served`` mapping).

   ``error`` : string or null
       Why the start failed.

   ``engine`` : string or null
       For a ready artifact: ``warm``, ``starting`` or ``idle``. An idle engine starts on the next request. null when
       the runtime does not report it.

   ``engine_detail`` : string or null
       What a starting engine does now.

   ``engine_replicas`` : object or null
       ``serving``, ``starting`` and ``replicas``, a list. Each replica has ``id``, ``state``, ``started_at``,
       ``startup`` and, while it serves, ``load``: ``running_requests``, ``waiting_requests``,
       ``output_tokens_per_second`` and ``measured_at``.

   ``startup`` : object or null
       While the artifact or its engine starts: ``estimate_seconds``, the time that it may still take, or null, and
       ``steps``. Each step has ``phase`` (``prepare``, ``start`` or ``load``), ``started_at``, ``ended_at`` (null for
       the current step) and ``detail``. Times are Unix seconds.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/inference/status \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"artifact_id": "artifact:a1", "requested_artifact_id": "artifact:a1", "served_artifact_id": "artifact:a1",
       "generation": 1, "state": "ready", "error": null, "engine": null, "engine_detail": null,
       "engine_replicas": null, "startup": null}

**Errors:**

.. container:: errors

   404
       ``scenario_not_found``: an unknown scenario. ``not_found``: a model that the scenario does not serve.
   503
       Reef cannot read the startup state. Try again.

A failed start runs again after 60 seconds, and the wait doubles up to one hour. To retry at once, send the same
``served`` mapping again, restore a commit or redeploy.

Routed deployments
------------------

With ``reef.routing-manifest`` (`Scenario routing <configuration-routing.rst>`__), Reef sends
``POST /v1/chat/completions`` to external targets. Such a deployment trains nothing and has a service token. Its
scenarios run no recipe: they keep their records.

- When ``reef serve`` runs the router, Reef serves only that route, ``POST /reef/report`` and ``GET /healthz``; other
  routes return 404. A `managed deployment <configuration-routing.rst#managed-routing-lifecycle>`__ returns 503 to
  model requests until it opens admission.
- With the `external router lifecycle <configuration-routing.rst#external-router-lifecycle>`__, only that route with
  a manifest scenario is routed; the inference service adds ``GET /readyz``.

A routed request
~~~~~~~~~~~~~~~~

.. container:: config

   ``x-reef-scenario`` : header : required
       A scenario of the manifest.

   ``model`` : string : required
       The automatic model name, for which the router selects a target from the messages. Or a target ID of the
       scenario, which pins that target.

Reef changes only ``model`` in the body, and every attempt keeps the target. The answer is 200 with the target's body
and the header ``x-reef-agent-record-id``. A stream has the receipt as ``reef.agent_record_id`` in a chunk before
``data: [DONE]``, and not in the header, as for `an unrouted call <#create-a-chat-completion>`__. Neither has
``x-reef-artifact-id``.

Each attempt stores an inference record. Report on the receipt of the attempt that succeeded. The record's
``payload.metadata.routing`` holds:

.. container:: config

   ``target_id``, ``role``, ``provider_model`` : string
       The target that answered.

   ``model_revision``, ``identity_source`` : string
       The configured identity of the model, not a check of its weights.

   ``original_selector`` : string
       The ``model`` that the client sent.

   ``reason`` : string
       ``default``, ``rule`` or ``explicit_pin``.

   ``rule_name``, ``router_config_hash`` : string or null
       The rule and the router configuration; null for a pin.

   ``snapshot_version``, ``policy_id``, ``policy_version``, ``purpose`` : string
       The routing configuration that applied.

   ``request_id``, ``attempt_index``, ``prior_attempt_ids`` : string, integer, list
       The request, and the place of this attempt in it.

   ``execution_outcome`` : string
       ``completed``, ``aborted``, ``error``, ``timeout``, ``cancelled`` or ``unknown``.

   ``delivery_outcome``, ``client_visible`` : string, boolean
       ``not_started``, ``incomplete`` or ``unconfirmed``. Reef writes the record before it delivers the answer, so
       these fields do not confirm receipt.

   ``elapsed_seconds`` : number
       The time of the attempt.

Routing errors
~~~~~~~~~~~~~~

Reef answers these errors before a target runs. It does not retry them or try another target. The text starts with the
code.

.. container:: errors

   400
       No scenario or model, an unknown target, or the private entrypoint as ``model``. A repeated ``x-reef-*``,
       ``authorization``, ``x-api-key`` or ``content-type`` header. A client's ``x-reef-routing-*``,
       ``x-reef-sr-decision``, ``x-selected-model`` or nonempty ``x-reef-artifact-id``. A body with repeated keys or
       non-finite numbers, ``x-reef-rollout`` (``unsupported_rollout``), or messages that the router cannot classify.
   403
       A scenario that the manifest does not list (``unknown_scenario``), or another scenario's target
       (``target_not_allowed``).
   408
       A managed deployment's body that did not arrive within 30 seconds.
   413
       A router request over 10 MiB.
   429
       A full router. Try again later.
   502
       A malformed router reply, a selection that does not fit the manifest, or refused router credentials.
   503
       A disabled target, an unreachable router (``routing_unavailable``), or a router runtime that is not verified or
       changed (``routing_unpublished``, ``routing_runtime_changed``).
   504
       A router timeout.
