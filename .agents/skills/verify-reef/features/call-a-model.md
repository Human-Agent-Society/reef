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
call stream POST /v1/chat/completions '{"model": "active", "stream": true, "messages": [{"role": "user", "content": "Hi"}]}' \
  -H 'x-reef-scenario: demo' --contains READY --contains agent_record_id --contains '[DONE]'
call unknown POST /v1/chat/completions '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' -H 'x-reef-scenario: missing' --expect 404
call record GET "/reef/scenarios/demo/records/$receipt" --contains '"content": "Hi"' --contains READY
test "$(wc -l < "$D/provider-calls.jsonl")" -eq 2
```

## Gotchas

- A call never creates a scenario, and it gets 503 until the status is `ready`.
- The stub answers every route in the shape of a chat completion. It proves that `/v1/responses` and `/v1/messages`
  forward and record, not that their answers are right.
