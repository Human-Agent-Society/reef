#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "$0")" && pwd)"
repo_dir="$(cd "$example_dir/../../../.." && pwd)"
cd "$repo_dir"
export VLLM_PYTHON="$(command -v python3)"
export REEF_CAMPAIGN_OUTPUT="${VOLT_ARTIFACTS:-/volt/artifacts}/reef-slb"
mkdir "$REEF_CAMPAIGN_OUTPUT"
cp source.json SHA256SUMS "$REEF_CAMPAIGN_OUTPUT/"
printf 'installing\n' > "$REEF_CAMPAIGN_OUTPUT/stage.txt"
trap 'code=$?; printf "{\"state\":\"bootstrap_failed\",\"exit_code\":%s}\n" "$code" > "$REEF_CAMPAIGN_OUTPUT/status.json"; exit "$code"' EXIT

# Keep the image's CUDA environment intact; Reef and all of its children use .venv.
sha256sum --check SHA256SUMS > "$REEF_CAMPAIGN_OUTPUT/source-check.log"
apt-get update -qq > "$REEF_CAMPAIGN_OUTPUT/install.log" 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends curl git git-lfs \
  >> "$REEF_CAMPAIGN_OUTPUT/install.log" 2>&1
"$VLLM_PYTHON" -m pip install --no-deps uv==0.13.8 >> "$REEF_CAMPAIGN_OUTPUT/install.log" 2>&1
"$VLLM_PYTHON" -m uv venv --python "$VLLM_PYTHON" .venv >> "$REEF_CAMPAIGN_OUTPUT/install.log" 2>&1
"$VLLM_PYTHON" -m uv pip install --python .venv/bin/python -c constraints.txt wheels/*.whl \
  >> "$REEF_CAMPAIGN_OUTPUT/install.log" 2>&1
"$VLLM_PYTHON" -m uv pip freeze --python .venv/bin/python > "$REEF_CAMPAIGN_OUTPUT/packages.txt"
export PATH="$repo_dir/.venv/bin:$PATH"
exec python "$example_dir/campaign.py" --out "$REEF_CAMPAIGN_OUTPUT"
