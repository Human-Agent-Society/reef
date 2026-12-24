#!/usr/bin/env bash
# Serve the OPD math example's deployment with the tiny Qwen3 models, and write the recipe's config of a
# four-sample batch, with which the driver of run.sh runs the OPD recipe on the native scenario.
set -euo pipefail
usage="Usage: $0 [--config-only] (set OPD_MODEL_PATH, OPD_TEACHER_PATH, OPD_RUN_DIR and REEF_TOKEN)"
if [[ ${1:-} == --help ]]; then echo "$usage"; exit 0; fi
[[ $# == 0 || ($# == 1 && $1 == --config-only) ]] || { echo "$usage" >&2; exit 2; }
: "${OPD_MODEL_PATH:?Set the absolute path to your Qwen3-0.6B checkpoint}"
: "${OPD_TEACHER_PATH:?Set the absolute path to your Qwen3-1.7B checkpoint}"
: "${OPD_RUN_DIR:?Choose an absolute, new directory for this native OPD run}"
: "${REEF_TOKEN:?Set a private token for the native Reef endpoint}"
for path in "$OPD_MODEL_PATH" "$OPD_TEACHER_PATH"; do
    [[ $path == /* && -f $path/config.json ]] || { echo "Expected a model directory with config.json: $path" >&2; exit 2; }
done
[[ $OPD_RUN_DIR == /* ]] || { echo "OPD_RUN_DIR must be absolute." >&2; exit 2; }
umask 077
mkdir -m 700 -- "$OPD_RUN_DIR"
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo"
python=${REEF_PYTHON:-python3}
"$python" - "$OPD_RUN_DIR/serve.yaml" "$OPD_RUN_DIR/config.json" <<'PY'
import json
import os
import sys
from pathlib import Path

import yaml

example = Path("recipes/opd/examples/math")


def override(section: dict, values: dict) -> None:
    """Change only keys that the example's config sets, so a renamed key fails here, not in a training job."""
    missing = sorted(set(values) - set(section))
    if missing:
        raise SystemExit(f"{example}/config.json no longer sets {', '.join(missing)}")
    section.update(values)


# The deployment: the example's serve.yaml with smaller engines and checkpoints. It holds no recipe.
config = yaml.safe_load((example / "serve.yaml").read_text())
config["reef"]["host"] = os.environ.get("OPD_BIND_HOST", config["reef"]["host"])
inference = config["inference"]
inference["options"].update({"context-length": 2048, "attention-backend": "triton"})
inference["handler-config"]["sampling_defaults"]["max_new_tokens"] = 256
config["teacher"]["options"].update({"context-length": 2048, "attention-backend": "flashinfer", "max-running-requests": 4})
training = config["training"]
training["ray-address"] = os.environ.get("OPD_RAY_ADDRESS", training["ray-address"])
training["config"]["global_batch_size"] = 4
training["config"]["checkpoint_retention"].update({"max_storage": "16GB", "min_free_space": "10GB"})
training["options"].update({"seq-length": 2048, "max-tokens-per-gpu": 2048, "log-probs-chunk-size": "512"})
config["storage"]["task-file-dir"] = "${OPD_RUN_DIR:?}/task-files"
with open(sys.argv[1], "x") as output:
    yaml.safe_dump(config, output, sort_keys=False)

# The config of the recipe's run on the native scenario: the example's, with one optimizer step of four 256-token
# samples.
recipe = json.loads((example / "config.json").read_text())
override(recipe, {"job_samples": 4, "max_teacher_tokens": 2048})
override(
    recipe["job_parameters"]["options"],
    {"rollout-batch-size": 4, "global-batch-size": 4,
     "rollout-max-response-len": 256, "rollout-max-context-len": 2048},
)
with open(sys.argv[2], "x") as output:
    json.dump(recipe, output, indent=2)
PY
echo "Native OPD deployment: $OPD_RUN_DIR/serve.yaml; the recipe's config: $OPD_RUN_DIR/config.json"
if [[ ${1:-} == --config-only ]]; then exit 0; fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
# The address of this host in a round's container. Docker on Linux does not give the default name to it.
export OPD_RECIPE_API_URL="${OPD_RECIPE_API_URL:-http://host.docker.internal:8900}"
exec "$python" -m reef serve -c "$OPD_RUN_DIR/serve.yaml"
