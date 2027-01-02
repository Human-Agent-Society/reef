# Manage scenarios

A scenario holds the model, records and versions of one agent. It survives a restart until it is deleted.

## Sub-features

- `create`: makes it and starts to serve it
- `restart`: records and settings are the same after Reef stops and starts
- `delete`: it leaves the list, and its name is not used again

## How to get to it (user POV)

`POST /reef/scenarios`, `GET /reef/scenarios` and `DELETE /reef/scenarios/{scenario}`. `reef recipe run` also creates one.

## Driving it with instance.py

Preconditions: a new instance.

```bash
call create POST /reef/scenarios '{"name": "demo", "model": "smoke-model"}' --expect 201
call ready GET /reef/scenarios/demo/inference/status --contains '"state": "ready"'
receipt=$(call chat POST /v1/chat/completions '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' -H 'x-reef-scenario: demo' | sed -n 's/.* receipt //p')
$verify stop "$D"
$verify start "$D"
call kept-record GET "/reef/scenarios/demo/records/$receipt" --contains READY
call kept-model GET /reef/scenarios/demo/settings --contains '"model": "smoke-model"'
call delete DELETE /reef/scenarios/demo
call list GET /reef/scenarios --contains '"scenarios": []'
call deleted GET /reef/scenarios/demo/records --expect 404
call reuse POST /reef/scenarios '{"name": "demo", "model": "smoke-model"}' --expect 409 --contains scenario_deleted
```

## Gotchas

- A restart gives Reef another port. `call` reads the new one; a client that you started yourself does not.
