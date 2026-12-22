#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=600 HF_HUB_ETAG_TIMEOUT=600
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0

"${VLLM_PYTHON:?}" - <<'PY'
import platform
import torch
import vllm

if platform.machine() != "aarch64" or torch.cuda.device_count() != 2:
    raise RuntimeError("This deployment requires ARM64 and exactly two visible GPUs")
print("runtime", platform.machine(), torch.__version__, torch.version.cuda, vllm.__version__)
for index in range(torch.cuda.device_count()):
    properties = torch.cuda.get_device_properties(index)
    if properties.total_memory < 80_000_000_000:
        raise RuntimeError("Each GPU must have at least 80 GB of memory")
    print("gpu", index, properties.name, properties.total_memory)
PY
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

exec "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-32B \
  --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --tokenizer-revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --served-model-name qwen3-32b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.90 \
  --max-model-len 131072 \
  --rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}' \
  --max-num-seqs 16 --max-num-batched-tokens 8192 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --generation-config vllm \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0}' \
  --download-dir /tmp/reef-models --disable-log-requests
