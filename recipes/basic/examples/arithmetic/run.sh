#!/bin/bash
# Serve, run the task once, then run the recipe. Setup (once): see README. State and logs go to ./work.
set -e
cd "$(dirname "$0")"

mkdir -p work

# Start Reef from serve.yaml, with the local example's
# credential and state directory overriding the deployment defaults
# (`reef serve -c <stack> --<section.field> <value>`); stop it again when this
# script exits. REEF_UPSTREAM_API_KEY comes from your environment. The token is
# random: whoever has it can run a recipe, so code, on this machine.
[ -s work/token ] || (umask 077 && openssl rand -hex 16 > work/token)
REEF_TOKEN="$(cat work/token)"
export REEF_TOKEN
export REEF_URL=http://127.0.0.1:8900
export PYTHONPATH=../../../..

# The containers of the recipe's rounds reach Reef on the host. Docker Desktop names the host host.docker.internal, as
# serve.yaml does. On Linux the host has an address on Docker's bridge, usually this one.
recipe_api_url=http://host.docker.internal:8900
[ "$(uname)" != Linux ] || recipe_api_url="http://${DOCKER_BRIDGE:-172.17.0.1}:8900"

python3 -m reef serve -c "$PWD/serve.yaml" \
    --reef.recipe-sources '{"module": "reef.plugins.recipe_host:DirectorySources", "config": {"path": "work/recipe-sources"}}' \
    --reef.recipe-api-url "$recipe_api_url" \
    --storage.agent-record-dir work/agent-record \
    --storage.artifact-repository work/artifacts.git \
    --storage.artifact-work-dir work/artifact-work \
    --storage.artifact-cache-dir work/artifact-cache \
    > work/reef.log 2>&1 &
reef_pid=$!
trap 'kill "$reef_pid" 2>/dev/null || true; wait "$reef_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Reef enforces the YAML ready_timeout and exits if startup fails.
while kill -0 "$reef_pid" 2>/dev/null; do
    curl -sf --max-time 5 "$REEF_URL/healthz" > /dev/null && break
    sleep 1
done
if ! kill -0 "$reef_pid" 2>/dev/null; then
    echo "Reef failed to start. See $PWD/work/reef.log" >&2
    exit 1
fi

python3 run.py

# The recipe reads the reports of the scenario. The run ends by itself, and its reason holds the result.
python3 -m reef recipe run basic-arithmetic ../../recipe --url "$REEF_URL" > work/recipe-run.json
run_id="$(sed -n 's/^  "run_id": "\([^"]*\)".*/\1/p' work/recipe-run.json)"
echo "waiting for the recipe run $run_id (its first round builds the image)"
state=running
SECONDS=0
while [ "$state" = running ]; do
    if [ "$SECONDS" -gt 900 ]; then
        echo "The recipe run did not end in 15 minutes. See $PWD/work/reef.log" >&2
        exit 1
    fi
    sleep 1
    python3 -m reef recipe status basic-arithmetic "$run_id" --url "$REEF_URL" > work/recipe-status.json
    state="$(sed -n 's/^  "state": "\([^"]*\)".*/\1/p' work/recipe-status.json)"
done
grep -E '^  "(state|reason)"' work/recipe-status.json
[ "$state" = finished ]
