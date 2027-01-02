# Report feedback

A client scores a call by its receipt. The report is what recipes learn from.

## Sub-features

- `report`: stores a score that refers to the call
- `bad-reference`: refuses a receipt that is no call of this scenario

## How to get to it (user POV)

`POST /reef/report` with the header `x-reef-scenario`, or `ReefClient` of `reef-client`.

## Driving it with instance.py

Preconditions: a new instance.

```bash
call create POST /reef/scenarios '{"name": "demo", "model": "smoke-model"}' --expect 201
call ready GET /reef/scenarios/demo/inference/status --contains '"state": "ready"'
receipt=$(call chat POST /v1/chat/completions '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' -H 'x-reef-scenario: demo' | sed -n 's/.* receipt //p')
call report POST /reef/report "{\"score\": 1.0, \"references\": [\"$receipt\"]}" -H 'x-reef-scenario: demo'
call bad-reference POST /reef/report '{"score": 1.0, "references": ["unknown"]}' -H 'x-reef-scenario: demo' \
  --expect 400 --contains unknown
call records GET /reef/scenarios/demo/records --contains "\"references\": [\"$receipt\"]" --contains '"score": 1.0'
```

## Gotchas

- The score is on the record of the report. The record of the call keeps `"score": null`.
