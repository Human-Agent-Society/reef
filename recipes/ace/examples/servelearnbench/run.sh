#!/usr/bin/env bash
# Run from a checkout with its .venv and the example requirements installed.
set -euo pipefail

example_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$(cd "$example_dir/../../../.." && pwd)"
cd "$repo_dir"
export PATH="$repo_dir/.venv/bin:$PATH"
: "${REEF_UPSTREAM_URL:?Set the OpenAI-compatible provider URL}"
: "${REEF_MODEL:?Set the exact provider model identifier}"
export REEF_WORK="${REEF_WORK:-$repo_dir/.reef/ace-servelearnbench}"
mkdir -p "$REEF_WORK"
if curl -sf --max-time 2 http://127.0.0.1:8900/healthz > /dev/null; then
    echo "Port 8900 already serves an application; use run.py for an existing Reef service." >&2
    exit 1
fi

"$repo_dir/.venv/bin/python" -m reef serve -c "$example_dir/serve.yaml" > "$REEF_WORK/reef.log" 2>&1 &
reef_pid=$!
trap 'kill "$reef_pid" 2>/dev/null || true; wait "$reef_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=false
for ((attempt = 0; attempt < 120; attempt++)); do
    if ! kill -0 "$reef_pid" 2>/dev/null; then
        break
    fi
    if curl -sf --max-time 2 http://127.0.0.1:8900/healthz > /dev/null; then
        ready=true
        break
    fi
    sleep 1
done
if [[ "$ready" != true ]]; then
    echo "Reef did not start. See $REEF_WORK/reef.log" >&2
    exit 1
fi

"$repo_dir/.venv/bin/python" "$example_dir/run.py" --model "$REEF_MODEL" "$@"
