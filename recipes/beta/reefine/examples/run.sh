#!/bin/bash
# Reefine on pi, end to end. Usage: ./run.sh bugfix | research | measure [--n N]
# Starts reef serve on configs/serve-demo.yaml, waits for /healthz, runs the
# recipe directory ../recipe on the demo's scenario, installs the served
# tree under work/harness, runs run.py <mode>, stops the service.
# State and logs go to ./work. Setup (once): see README.
set -e
cd "$(dirname "$0")"

MODE="${1:-}"
case "$MODE" in
    bugfix|research|measure) ;;
    *) echo "usage: ./run.sh bugfix | research | measure [--n N]" >&2; exit 2 ;;
esac
shift
mkdir -p work

# The model server and the model: ollama on this machine unless the environment says otherwise.
export REEF_UPSTREAM_URL="${REEF_UPSTREAM_URL:-http://127.0.0.1:11434}"
export REEFINE_MODEL="${REEFINE_MODEL:-gemma4:26b}"
export REEF_UPSTREAM_API_KEY="${REEF_UPSTREAM_API_KEY:-dummy}"
# The service token: a random one, unless the environment gives one.
if [ -z "${REEF_TOKEN:-}" ]; then
    [ -s work/token ] || (umask 077 && openssl rand -hex 32 > work/token)
    REEF_TOKEN="$(cat work/token)"
fi
export REEF_TOKEN
# A local 26B model answers a request in minutes; the method package's defaults are 600 s for a request and
# 120 s for its review.
export REEF_REEFINE_CALL_TIMEOUT_S="${REEF_REEFINE_CALL_TIMEOUT_S:-900}"
# A thinking model spends the reply budget on its reasoning first: 4096 tokens came back empty, which is why the
# method package's defaults are 65536 for a request and 16384 for its review now; pinned here so a run does not
# depend on those defaults.
export REEF_REEFINE_CALL_MAX_TOKENS="${REEF_REEFINE_CALL_MAX_TOKENS:-16384}"

TUTORIAL="$PWD"
REPO="$(cd ../../../.. && pwd)"
# reef serve and run.py run from this checkout.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# Each round of the recipe and each health task runs in a Docker container.
docker info > /dev/null 2>&1 || { echo "Docker is not running" >&2; exit 1; }

# serve-demo.yaml listens on 8901; a reef already there would answer for another deployment.
if curl -sf http://127.0.0.1:8901/healthz > /dev/null 2>&1; then
    echo "a reef already answers on 127.0.0.1:8901; stop it first" >&2
    exit 1
fi

# On Linux, a container reaches this machine at the address of Docker's bridge, and only a Reef that listens on every
# address: other machines may then reach it too.
FLAGS=()
if [ "$(uname)" = Linux ]; then
    BRIDGE="${REEFINE_BRIDGE:-172.17.0.1}"
    FLAGS=(--reef.host 0.0.0.0 --reef.recipe-api-url "http://$BRIDGE:8901" --evaluation.agent-host "$BRIDGE")
fi

# Start Reef from the repository root, where serve-demo.yaml's state directories are relative to,
# and stop it again when this script exits.
(cd "$REPO" && exec python3 -m reef serve -c "$TUTORIAL/configs/serve-demo.yaml" ${FLAGS[@]+"${FLAGS[@]}"}) > work/reef.log 2>&1 &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null' EXIT

# Wait until Reef answers; a dead orchestrator fails fast with its log.
while ! curl -sf http://127.0.0.1:8901/healthz > /dev/null; do
    kill -0 "$SERVE_PID" 2>/dev/null || { cat work/reef.log >&2; exit 1; }
    sleep 1
done

# The demo's scenario (run.py's SCENARIO) runs the recipe directory. A run of an earlier start of this script goes on.
if ! python3 -m reef recipe status reefine-demo --url http://127.0.0.1:8901 2> /dev/null \
    | grep -q '"state": "running"'; then
    # Only this script sends reports here, so configs/config-demo.json lets all but an extension serve by itself.
    python3 -m reef recipe run reefine-demo "$REPO/recipes/beta/reefine/recipe" --model "$REEFINE_MODEL" \
        --config "@configs/config-demo.json" --url http://127.0.0.1:8901
fi

# The served tree, rendered for pi with a binding at this Reef, and its snapshot file land under work/harness.
python3 run.py install
python3 run.py "$MODE" "$@"
