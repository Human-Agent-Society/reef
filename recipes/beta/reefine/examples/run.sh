#!/bin/bash
# Reefine on pi, end to end. Usage: ./run.sh bugfix | research | measure [--n N]
# Starts reef serve on configs/serve-demo.yaml, waits for /healthz, mounts
# configs/recipe-demo.yaml on the demo's scenario, installs the served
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
export REEF_TOKEN="${REEF_TOKEN:-reef-local}"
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

# serve-demo.yaml listens on 8901; a reef already there would answer for another deployment.
if curl -sf http://127.0.0.1:8901/healthz > /dev/null 2>&1; then
    echo "a reef already answers on 127.0.0.1:8901; stop it first" >&2
    exit 1
fi

# Start Reef from the repository root, where serve-demo.yaml's state directories are relative to,
# and stop it again when this script exits.
(cd "$REPO" && exec python3 -m reef serve -c "$TUTORIAL/configs/serve-demo.yaml") > work/reef.log 2>&1 &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null' EXIT

# Wait until Reef answers; a dead orchestrator fails fast with its log.
while ! curl -sf http://127.0.0.1:8901/healthz > /dev/null; do
    kill -0 "$SERVE_PID" 2>/dev/null || { cat work/reef.log >&2; exit 1; }
    sleep 1
done

# The demo's scenario (run.py's SCENARIO) runs the Reefine recipe; the token is serve-demo.yaml's.
python3 -m reef scenario mount reefine-demo "$TUTORIAL/configs/recipe-demo.yaml" \
    --url http://127.0.0.1:8901 --token reef-local

# The served tree, rendered for pi with a binding at this Reef, and its snapshot file land under work/harness.
python3 run.py install
python3 run.py "$MODE" "$@"
