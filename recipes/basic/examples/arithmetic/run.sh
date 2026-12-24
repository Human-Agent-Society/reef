#!/bin/bash
# Serve, run the task once, then run the recipe. Setup (once): see README. State and logs go to ./work.
set -e
cd "$(dirname "$0")"

mkdir -p work

# Start Reef from serve.yaml, with the local example's
# credential and state directory overriding the deployment defaults
# (`reef serve -c <stack> --<section.field> <value>`); stop it again when this
# script exits. REEF_UPSTREAM_API_KEY comes from your environment.
export REEF_TOKEN=reef-local
export PYTHONPATH=../../../..
python3 -m reef serve -c "$PWD/serve.yaml" \
    --reef.recipe-sources '{"module": "reef.plugins.recipe_host:DirectorySources", "config": {"path": "work/recipe-sources"}}' \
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
    curl -sf --max-time 5 http://127.0.0.1:8900/healthz > /dev/null && break
    sleep 1
done
if ! kill -0 "$reef_pid" 2>/dev/null; then
    echo "Reef failed to start. See $PWD/work/reef.log" >&2
    exit 1
fi

python3 run.py

# The recipe reads the reports of the scenario. The run ends by itself, and its reason holds the result.
python3 -m reef recipe run basic-arithmetic ../../recipe
echo "waiting for the recipe run (its first round builds the image)"
until python3 -m reef recipe status basic-arithmetic > work/recipe-runs.json && ! grep -q '"state": "running"' work/recipe-runs.json; do
    kill -0 "$reef_pid" 2>/dev/null || exit 1
    sleep 1
done
grep -E '"(state|reason)"' work/recipe-runs.json
