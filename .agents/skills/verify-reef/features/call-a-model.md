# Call a model

A client sends a model request through Reef, gets the provider's answer, and Reef records the call.

## Sub-features

- `chat`: an answer with its receipt, the header `x-reef-agent-record-id`
- `stream`: the same as server-sent events; the receipt comes in the last event before `[DONE]`
- `unknown`: a scenario that does not exist gets 404 and no call reaches the provider

## How to get to it (user POV)

`POST /v1/chat/completions`, `/v1/responses` or `/v1/messages` with the header `x-reef-scenario`, or the same routes below
`/reef/scenarios/{scenario}`.

## Driving it with instance.py

Preconditions: a new instance.

```bash
call create POST /reef/scenarios '{"name": "demo", "model": "smoke-model"}' --expect 201
call ready GET /reef/scenarios/demo/inference/status --contains '"state": "ready"'
receipt=$(call chat POST /v1/chat/completions '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' -H 'x-reef-scenario: demo' --contains READY | sed -n 's/.* receipt //p')
streamed=$(call stream POST /v1/chat/completions '{"model": "active", "stream": true, "messages": [{"role": "user", "content": "Hi"}]}' \
  -H 'x-reef-scenario: demo' --contains READY --contains '[DONE]' \
  | grep . | tail -2 | sed -n '1s/.*"agent_record_id": *"\([^"]*\)".*/\1/p')
responses=$(call responses POST /v1/responses '{"model": "active", "input": "Hi"}' -H 'x-reef-scenario: demo' | sed -n 's/.* receipt //p')
messages=$(call messages POST /v1/messages '{"model": "active", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]}' \
  -H 'x-reef-scenario: demo' | sed -n 's/.* receipt //p')
call unknown POST /v1/chat/completions '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' -H 'x-reef-scenario: missing' --expect 404
call record GET "/reef/scenarios/demo/records/${receipt:?}" --contains '"content": "Hi"' --contains READY
call record-stream GET "/reef/scenarios/demo/records/${streamed:?}" --contains '"content": "Hi"' --contains READY
call record-responses GET "/reef/scenarios/demo/records/${responses:?}" --contains '"input": "Hi"'
call record-messages GET "/reef/scenarios/demo/records/${messages:?}" --contains '"content": "Hi"'
test "$(wc -l < "$D/provider-calls.jsonl")" -eq 4
```

## Gotchas

- A call never creates a scenario, and it gets 503 until the status is `ready`.
- The stub answers every route in the shape of a chat completion. The journey shows that `/v1/responses` and
  `/v1/messages` forward and record, not that their answers are right.
