#!/usr/bin/env bash
# The hinter of OPSD on terminal tasks: one SGLang engine of the hint model on each GPU of OPSD_HINTER_GPUS.
# Engine N uses GPU N and listens on OPSD_HINTER_PORT + N. hint_tasks.py beside this file asks the engines for the
# hints of the tasks, before any training. Reef does not run in this stage.
#   OPSD_HINTER_MODEL=~/models/Qwen3.6-27B OPSD_HINTER_GPUS=2 ./serve_hinter.sh
#   python hint_tasks.py --hinter-url http://127.0.0.1:30100 http://127.0.0.1:30101 ...
# Stop it (Ctrl-C) before reef serve -c serve.yaml starts: the two stages use the same GPUs.
set -euo pipefail

model="${OPSD_HINTER_MODEL:?}"
gpus="${OPSD_HINTER_GPUS:?}"
port="${OPSD_HINTER_PORT:-30100}"
python="${REEF_PYTHON:-python}"

trap 'kill 0' EXIT
for ((index = 0; index < gpus; index++)); do
  # The hinter attempts each task as the student does, with 65536 tokens of context, and answers tool calls.
  CUDA_VISIBLE_DEVICES="$index" "$python" -m sglang.launch_server \
    --model-path "$model" --host 127.0.0.1 --port "$((port + index))" \
    --context-length 65536 --mem-fraction-static 0.85 \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder &
done
# Stop every engine when one of them ends.
wait -n
