#!/usr/bin/env bash
# SDPO on SciKnowEval Chemistry (recipes/sdpo/examples/sciknoweval) through
# reef-eval: run.py runs the Harbor task under this directory's harness while
# the Reef stack serves. Setup (once): see README. State goes to $SDPO_RUN_DIR.
#
#   ./run.sh                          the whole schedule
#   SDPO_STEPS=2 ./run.sh             two steps, to check the stack
#   SDPO_TRAINING_HOURS=5 ./run.sh    the paper's five-hour training budget
set -euo pipefail
cd "$(dirname "$0")"
export SDPO_RUN_DIR="${SDPO_RUN_DIR:-$PWD/work}"
export SDPO_MODEL_PATH="${SDPO_MODEL_PATH:-$HOME/models/Qwen3-8B}"
export REEF_PORT=28902  # serve.yaml's reef.port
export REEF_SCENARIO="${REEF_SCENARIO:-sdpo-chemistry}"

# Prerequisites
command -v uv >/dev/null || { echo "run.sh: uv not found (pip install uv)" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "run.sh: Docker is not running" >&2; exit 1; }
[ -d "$SDPO_MODEL_PATH" ] \
    || { echo "run.sh: $SDPO_MODEL_PATH not found (hf download Qwen/Qwen3-8B)" >&2; exit 1; }
REEF_TOKEN="$(
  set -e
  umask 077
  mkdir -p -m 700 -- "$SDPO_RUN_DIR"
  CDPATH= cd -- "$SDPO_RUN_DIR/."
  [[ -O . ]] || { echo "run.sh: run directory must be owned by the launcher user" >&2; exit 1; }
  chmod 00700 .

  if [[ ! -e token && ! -L token ]]; then
    # Publish only a complete token, without replacing one made by another launch.
    tmp_token="$(mktemp .token.XXXXXXXX)"
    trap 'rm -f -- "$tmp_token"' EXIT
    chmod 600 "$tmp_token"
    openssl rand -hex 16 > "$tmp_token"
    ln -T -- "$tmp_token" token 2>/dev/null || [[ -e token ]] \
      || { echo "run.sh: could not publish the service token" >&2; exit 1; }
  fi

  [[ ! -L token && -f token && -O token ]] \
    || { echo "run.sh: token must be a regular file owned by the launcher user" >&2; exit 1; }
  chmod 600 token
  token_value="$(cat token)"
  [[ -n "$token_value" ]] || { echo "run.sh: service token is empty" >&2; exit 1; }
  printf '%s' "$token_value"
)"
export REEF_TOKEN
# The address of this host in a round's container. Docker on Linux does not give the default name to it.
export SDPO_RECIPE_API_URL="${SDPO_RECIPE_API_URL:-http://host.docker.internal:$REEF_PORT}"
# The stage calls Reef from inside the task container, not from this host.
export REEF_SERVICE_URL="http://host.docker.internal:$REEF_PORT"

python -m reef serve -c "$PWD/serve.yaml" > "$SDPO_RUN_DIR/reef.log" 2>&1 &
reef_pid=$!
cleanup() {
  kill "$reef_pid" 2>/dev/null || true
  wait "$reef_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=0
for _ in $(seq 1 720); do
  if ! kill -0 "$reef_pid" 2>/dev/null; then
    tail -100 "$SDPO_RUN_DIR/reef.log"
    exit 1
  fi
  if curl --silent --fail --max-time 5 "http://127.0.0.1:$REEF_PORT/healthz" >/dev/null; then
    ready=1
    break
  fi
  sleep 5
done
[ "$ready" = 1 ] || { echo "run.sh: Reef did not become ready; see $SDPO_RUN_DIR/reef.log" >&2; exit 1; }

# The rollout's scenario runs the SDPO recipe directory. A run of an earlier start of this script continues.
reef_url="http://127.0.0.1:$REEF_PORT"
runs="$(python -m reef recipe status "$REEF_SCENARIO" --url "$reef_url" 2>/dev/null || true)"  # none on a first start
if [[ "$runs" != *'"state": "running"'* ]]; then
  python -m reef recipe run "$REEF_SCENARIO" "$PWD/../../recipe" --model "$SDPO_MODEL_PATH" \
      --config "@$PWD/config.json" --url "$reef_url"
fi

# The token of the task container: it opens the calls, reports and reads of this scenario only. The harness keeps the
# service token on this host. The stage runs for two days at most.
REEF_CLIENT_TOKEN="$(python -m reef token create "$REEF_SCENARIO" --expires-in 7d)"
export REEF_CLIENT_TOKEN

# The rollout, in an ephemeral uv environment: reef-eval with Harbor, the
# reef-client protocol, and this directory's harness package.
uv run --no-project --python 3.12 \
    --with "reef-eval[harbor]" --with reef-client --with-editable "$PWD" \
    run.py
