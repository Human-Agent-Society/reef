#!/bin/bash
# Follows docker/Dockerfile.reef (no OpenCode, no cvxpy). setup.sh BRANCH
set -ex
ulimit -n 65536
(which git-lfs || (apt-get update -qq && apt-get install -y -qq git-lfs)); git lfs install
(for m in Qwen/Qwen2.5-1.5B-Instruct; do python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], local_dir='/root/models/'+sys.argv[1].split('/')[1])" $m; done) > /root/model.log 2>&1 &
mkdir -p /workspace; cd /workspace
git clone -q --depth 1 -b $1 https://github.com/Human-Agent-Society/reef Reef; cd Reef
pip uninstall -q -y flashinfer-cubin flashinfer-jit-cache flashinfer-python
PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps flashinfer-python==0.7.2.post1
PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps --index-url https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.2.post1+cu130
SG=$(python -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('sglang').origin).parents[2])")
git -C "$SG" apply "$PWD/docker/patch/sglang_transformers_5_19.patch"
sed -i '/^\(transformers\|tokenizers\)==/d' "$PIP_CONSTRAINT"
printf 'transformers==5.19.0\ntokenizers==0.23.2\n' >> "$PIP_CONSTRAINT"
pip install -q --no-cache-dir transformers tokenizers "huggingface-hub<2"
pip uninstall -q -y slime
PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps --group runtime
OTEL=$(pip list --format=freeze | awk -F'==' '/^opentelemetry-.*==/{print $1}')
pip install -q --no-cache-dir --upgrade -e . $OTEL
pip install -q --no-cache-dir --no-deps megatron-bridge==0.6.2
pip install -q --no-cache-dir pytest hypothesis aiohttp
SITE=$(python -c "from importlib.metadata import distribution; print(distribution('slime').locate_file(''))")
for p in active_token_count mismatch_metrics opsm_clip_fraction rollout_limits reinforce_plus_plus_masks; do git -C "$SITE" apply "$PWD/docker/patch/slime_$p.patch"; done
python /root/exp/patch_pod.py; wait; ls /root/models/*; echo SETUP_OK
