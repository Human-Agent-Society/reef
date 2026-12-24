#!/bin/bash
# Serve + run. Setup (once): see README. State and logs go to ./work.
set -e
cd "$(dirname "$0")"

# Limit the locally managed Ray cluster to this training stack's GPU pool.
# On an external cluster, its node configuration determines GPU visibility.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
mkdir -p work

# The deployment file, and beside it the config of the recipe run: config-30b.json for serve-30b.yaml.
SAO_SERVE_YAML="${SAO_SERVE_YAML:-serve.yaml}"
config="${SAO_SERVE_YAML#serve}"
SAO_CONFIG_JSON="${SAO_CONFIG_JSON:-config${config%.yaml}.json}"
# The model that the scenario serves and Slime trains.
case "$SAO_SERVE_YAML" in
    serve-30b*) model=Qwen3-30B-A3B-Thinking-2507 ;;
    *) model=Qwen2.5-1.5B-Instruct ;;
esac
SAO_MODEL_PATH="${SAO_MODEL_PATH:-$HOME/models/$model}"

# Reef listens on every address, for the rounds' containers, so its token is random.
[ -f work/token ] || (umask 077 && openssl rand -hex 32 > work/token)
export REEF_TOKEN="$(cat work/token)"
# The reef commands below use this Reef, and not one that the environment names.
export REEF_URL=http://127.0.0.1:8900
# The address of this host in a round's container: the bridge of Docker on Linux.
export SAO_RECIPE_API_URL="${SAO_RECIPE_API_URL:-http://172.17.0.1:8900}"

# Start the Reef training stack, stop it again when this script exits.
python3 -m reef serve -c "$PWD/$SAO_SERVE_YAML" > work/reef.log 2>&1 &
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

# The config of the recipe run, with SAO_BATCH rollouts in each optimizer step when it is set. The drivers read the
# batch from SAO_BATCH.
SAO_BATCH="$(python3 run_config.py "$SAO_CONFIG_JSON" work/new-config.json)"
# The drivers' scenario runs the SAO recipe directory. A run of an earlier start of this script goes on, when it has the
# same config and the same recipe: the drivers count the steps by the rules of this checkout's recipe. work/recipe is
# the directory that the run was started with.
if python3 -m reef recipe status sao-smoke 2> /dev/null | grep '"state": "running"' > /dev/null; then
    if [ ! -f work/config.json ]; then
        echo "sao-smoke runs a recipe, but the start that began it stopped before it wrote $PWD/work/config.json, so its" \
            "config is not known. To start anew, move ./work away and set another SAO_CKPT_DIR" >&2
        exit 1
    fi
    if ! cmp -s work/new-config.json work/config.json; then
        echo "sao-smoke runs the recipe with another config, $PWD/work/config.json. To start anew, move ./work away" \
            "and set another SAO_CKPT_DIR" >&2
        exit 1
    fi
    if ! diff -r -x __pycache__ -x '.*_cache' -x .DS_Store ../../recipe work/recipe > /dev/null 2>&1; then
        echo "sao-smoke runs another version of the recipe than $PWD/../../recipe. To start anew, move ./work away" \
            "and set another SAO_CKPT_DIR" >&2
        exit 1
    fi
else
    # The copies in work/ change only once Reef started the run. Reef refuses a second one, for the status above also
    # fails when Reef does not answer it.
    python3 -m reef recipe run sao-smoke "$PWD/../../recipe" --model "$SAO_MODEL_PATH" \
        --config "@$PWD/work/new-config.json"
    mv work/new-config.json work/config.json
    rm -rf work/recipe
    cp -R ../../recipe work/recipe
fi
export SAO_BATCH

# run.py is the Harbor smoke loop; stream.py is the paper-shaped streaming driver.
python3 "${SAO_DRIVER:-run.py}"
