#!/usr/bin/env bash
# The OpenClawRL deployment (Reef on this host; the PRM and the student model in Compose), then the 72-session
# GSM8K stream through reef-eval. Setup (once): see README. State goes to $RUN_DIR.
#
# The stack is left running and a healthy one is reused, so a re-run continues
# where the lab left off. `kill "$(cat ~/reef-run/reef.pid)"` stops the Reef that this script started, and
# `docker compose down` stops the two models. A trained stack is bound to its scenario, so switching STREAM_NAME or RUN_DIR needs a
# restart.
set -euo pipefail
cd "$(dirname "$0")"

REEF_IMAGE="reef-openclawrl"       # its SGLang serves the PRM and the student model
MODEL_DIR="$HOME/models"
POLICY="$MODEL_DIR/Qwen3-4B-Thinking-2507"   # the model that the scenario serves and Slime trains
RUN_DIR="$HOME/reef-run"
STREAM_NAME="gsm8k"
TASKS="$PWD/harbor-tasks"          # all 72 sessions, in order
HOST_IP="$(hostname -I | awk '{print $1}')"
REEF_URL="http://${HOST_IP}:28900"

# Prerequisites
command -v reef >/dev/null \
    || { echo "run.sh: reef not found; run this in the environment with Reef and Slime (see README)" >&2; exit 1; }
command -v ps >/dev/null || { echo "run.sh: ps not found (install procps)" >&2; exit 1; }
command -v uvx >/dev/null || { echo "run.sh: uvx not found (pip install uv)" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "run.sh: Docker is not running" >&2; exit 1; }
docker image inspect "$REEF_IMAGE" >/dev/null 2>&1 \
    || { echo "run.sh: image $REEF_IMAGE not found (build docker/Dockerfile.reef)" >&2; exit 1; }
mkdir -p "$RUN_DIR"

# The judge service, one image shared by every task, tagged with user_sim/'s
# content hash. The tasks pin that tag, so a change here without a re-stamp
# would build an image no task can pull; ./restamp.sh fixes it.
USER_SIM_TAG="$(cat user_sim/{Dockerfile,personas.py,pyproject.toml,student_server.py} | sha256sum | cut -c1-12)"
grep -q "FROM openclawrl-user-sim:$USER_SIM_TAG" harbor-tasks/gsm8k-s000/environment/Dockerfile.judge \
    || { echo "run.sh: user_sim/ changed; re-stamp the 72 tasks with ./restamp.sh" >&2; exit 1; }
docker build -q -t "openclawrl-user-sim:$USER_SIM_TAG" user_sim >/dev/null
[ -f "$RUN_DIR/token" ] || (umask 077 && openssl rand -hex 16 > "$RUN_DIR/token")
REEF_TOKEN="$(cat "$RUN_DIR/token")"

# 1. The stack. Compose owns the startup and readiness of the PRM and the student model; then Reef starts.
echo "==> [1/2] the reef stack at $REEF_URL (a cold boot takes ~6 minutes on B200s)"
REEF_IMAGE="$REEF_IMAGE" MODEL_DIR="$MODEL_DIR" docker compose up -d --wait \
    || { echo "run.sh: the PRM or the student model never became healthy; docker compose logs" >&2; exit 1; }
# reef.pid names the Reef that this script started. A PID that is gone, or that another program has now, is stale.
reef_pid="$(cat "$RUN_DIR/reef.pid" 2>/dev/null || true)"
if [ -n "$reef_pid" ] && [[ "$(ps -o args= -p "$reef_pid" 2>/dev/null || true)" != *"reef serve"* ]]; then
    rm "$RUN_DIR/reef.pid"
    reef_pid=""
fi
healthy() { curl -sf --max-time 10 "$REEF_URL/healthz" >/dev/null; }
if healthy; then
    # Any server can answer the health check, and the next steps send it the token: use only a Reef that this script
    # started, or one that the operator vouches for.
    if [ -z "$reef_pid" ] && [ "${OPENCLAWRL_USE_RUNNING_REEF:-}" != 1 ]; then
        echo "run.sh: $REEF_URL answers already, but this script did not start it." >&2
        echo "run.sh: set OPENCLAWRL_USE_RUNNING_REEF=1 to use your own Reef there, or stop that server." >&2
        echo "run.sh: a version of this example that ran Reef in Compose left it in the container" \
            "reef-openclawrl: docker rm -f reef-openclawrl" >&2
        exit 1
    fi
else
    if [ -n "$reef_pid" ]; then
        echo "run.sh: Reef (process $reef_pid) runs but does not answer; see $RUN_DIR/reef.log." >&2
        echo "run.sh: wait for it, or stop it with: kill $reef_pid" >&2
        exit 1
    fi
    # A recipe that runs on this Reef can ask for each variable of Reef's environment by name (src.secrets). So Reef
    # gets no variable of this shell whose name is that of a credential, except the W&B key, which Reef itself uses.
    withheld=()
    while IFS= read -r name; do
        case "$name" in
            WANDB_API_KEY) ;;
            *KEY | *KEY_ID | *TOKEN | *SECRET* | *PASSWORD* | *PASSWD* | *CREDENTIAL*) withheld+=(-u "$name") ;;
        esac
    done < <(compgen -e)
    # Slime alone uses this pool: four actor GPUs and one rollout GPU. setsid keeps Reef running after this script.
    env ${withheld[@]+"${withheld[@]}"} CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,5,6,7}" \
        OPENCLAWRL_RUN_DIR="$RUN_DIR" OPENCLAWRL_HOST_IP="$HOST_IP" REEF_TOKEN="$REEF_TOKEN" \
        setsid reef serve -c "$PWD/serve.yaml" > "$RUN_DIR/reef.log" 2>&1 < /dev/null &
    reef_pid=$!
    echo "$reef_pid" > "$RUN_DIR/reef.pid"
    ready_deadline=$((SECONDS + 3600))
    while ! healthy; do
        if ! kill -0 "$reef_pid" 2>/dev/null || (( SECONDS >= ready_deadline )); then
            tail -n 100 "$RUN_DIR/reef.log" >&2
            echo "run.sh: Reef did not become ready" >&2
            exit 1
        fi
        sleep 5
    done
fi

# 2. The stream, through reef-eval in an ephemeral uvx environment

# Per-session accept/style metrics, when a key is present: learning_curve.py tails
# the lab, because the judge's verdict lands there rather than in reef.
if [ -n "${WANDB_API_KEY:-}" ]; then
    uv run --no-project --with wandb "$PWD/results/learning_curve.py" \
        --lab "$RUN_DIR/lab" --reef-url "$REEF_URL" --reef-token "$REEF_TOKEN" \
        --wandb-dir "$RUN_DIR/lab" > "$RUN_DIR/learning_curve.log" 2>&1 &
    trap 'kill $! 2>/dev/null' EXIT
fi

echo "==> [2/2] streaming $TASKS as '$STREAM_NAME' (agent: harness:HermesStreamAgent)"
REEF_TOKEN="$REEF_TOKEN" uvx \
    --from "reef-eval[harbor]" \
    --with-editable "$PWD" \
    --with reef-client \
    reef-eval stream "$TASKS" --name "$STREAM_NAME" \
        --agent harness:HermesStreamAgent \
        --agent-arg kwargs="{\"reef_url\": \"$REEF_URL\", \"prm_url\": \"http://$HOST_IP:23001\", \"model\": \"$POLICY\"}" \
        --agent-arg extra_allowed_hosts="[\"$HOST_IP\"]" \
        --lab "$RUN_DIR/lab" \
        "$@"

echo "==> done; reef-eval lab at $RUN_DIR/lab (stack still serving at $REEF_URL)"
echo "    sessions-to-adaptation = reef_eval.metrics.learning_curve over the stream's rewards"
