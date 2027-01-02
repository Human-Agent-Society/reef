---
name: verify-reef
description: Drive a real Reef server as its users do and keep each exchange. Use it to prove a change to the HTTP API, serving, records, feedback, scenarios or stored data, beyond the unit tests.
---

# Verify Reef

Reef's surface is its HTTP API. [`instance.py`](instance.py) starts `reef serve` from this checkout in front of a stub
provider that answers `READY`. It needs no GPU, Docker or key. Run everything from the repository root in its `.venv`.

## Launch

```bash
set -o pipefail
verify=.agents/skills/verify-reef/instance.py
D=$(mktemp -d)/reef
$verify start "$D"
call() { $verify request "$D" "$@"; }
```

`start` takes a few seconds and returns when Reef answers. Ports are free ones and all state is below `$D`, so
instances run side by side. To set options of `reef serve`, add them after `--`.

## Doctor

`$verify doctor "$D"` changes nothing. Run it first when something looks off. After a commit or an edit it fails on
`it runs this checkout`: stop and start the instance, because Reef keeps the old code.

## Drive

`call NAME METHOD PATH [BODY] [-H 'name: value'] [--expect STATUS] [--contains TEXT]` sends one request with the token
and exits 1 when the answer differs. Take the journeys from the [feature map](features/README.md).

## Exchanges

- Each `call` keeps its request, status, headers, body and commit in `$D/exchanges/NAME.json`.
- `$D/provider-calls.jsonl` lists what reached the provider, and `$D/reef.log` is the server's log.
- Prove a change through the public routes, not through Reef's Python objects. Show the action and a second read of
  its effect. For stored state, also stop, start and read again.
- The stub isolates only the provider. Say so in the report, and name each mapped journey that you did not run.

## Cleanup

`$verify stop "$D"` stops only what `start` recorded, also after a failed run, and keeps `$D` with the exchanges.
It exits 1 when Reef ignores SIGTERM, which is a finding.
