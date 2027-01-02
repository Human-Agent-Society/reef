#!/bin/bash
# Follows docker/Dockerfile.reef; its transformers step runs after the captures with the base's versions.
S=$(cd "$(dirname "$0")" && pwd); O=/root/out; mkdir -p $O /root/models /root/runs; cp -r $S/check $S/exp /root/
mark(){ echo "[$(date +%T)] $*" | tee -a $O/progress; }
cd "$S/.."
M=/root/models
(python - <<'P'
from huggingface_hub import snapshot_download as d
for a,b in (("Qwen/Qwen2.5-0.5B-Instruct","q25"),("Qwen/Qwen3-0.6B","q3"),("Qwen/Qwen3.5-0.8B","q35")): d(a,local_dir="/root/models/"+b)
P
) > $O/models.log 2>&1 &
DL=$!
set -ex
pip check > $O/pipcheck_base.txt 2>&1 || true; pip freeze > $O/freeze_base.txt; cat $PIP_CONSTRAINT > $O/constraints_base.txt
(pip uninstall -q -y flashinfer-cubin flashinfer-jit-cache flashinfer-python
PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps flashinfer-python==0.7.2.post1
PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps --index-url https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.2.post1+cu130)
pip uninstall -q -y slime; PIP_CONSTRAINT= pip install -q --no-cache-dir --no-deps --group runtime
OTEL=$(pip list --format=freeze | awk -F'==' '/^opentelemetry-.*==/{print $1}')
pip install -q --no-cache-dir --upgrade -e . $OTEL
pip install -q --no-cache-dir --no-deps megatron-bridge==0.6.2; pip install -q --no-cache-dir pytest pytest-xdist hypothesis
SITE=$(python -c "from importlib.metadata import distribution; print(distribution('slime').locate_file(''))")
for p in active_token_count mismatch_metrics opsm_clip_fraction rollout_limits reinforce_plus_plus_masks; do git -C "$SITE" apply "$PWD/docker/patch/slime_$p.patch"; done
V="$SITE/slime_plugins/models"; cp docker/patch/slime_qwen3_5_vision_numerics.py $V/qwen3_5_vision_numerics.py
git -C $V apply -p3 $PWD/docker/patch/slime_qwen3_5_vl_vision_numerics.patch; git -C $V apply -p3 $PWD/docker/patch/slime_thd_cp1_indices.patch
set +e
wait $DL; ln -sfn $M/q3 $M/Qwen3-0.6B; ln -sfn $M/q25 $M/m; mark SETUP_DONE
serve(){ (CUDA_VISIBLE_DEVICES=0 python $S/serve.py $M/q3 $O/srv_q3_$1.json 31000; CUDA_VISIBLE_DEVICES=0 python $S/serve.py $M/q25 $O/srv_q25_$1.json 31000) > $O/serve0_$1.log 2>&1 &
  (CUDA_VISIBLE_DEVICES=1 python $S/serve.py $M/q35 $O/srv_q35_$1.json 32000) > $O/serve1_$1.log 2>&1 & }
tokens(){ for m in q25 q3 q35; do CUDA_VISIBLE_DEVICES= python $S/tokens.py $M/$m $O/tok_${m}_$1.json $PWD > $O/tok_${m}_$1.log 2>&1 & done; }
train(){ cd /root/check; python run_train.py $1 split 1 6144 1 > $O/train_$1.log 2>&1; mark "train $1 exit $?"; ray stop --force > /dev/null 2>&1; cd "$S/.."; }
serve old; tokens old; wait; mark OLD_CAPTURED
serve old2; wait; mark OLD2
ln -sfn "$(python -c 'import slime,pathlib;print(pathlib.Path(slime.__file__).parents[1])')/train.py" /root/check/train.py; ls -L /root/check/train.py || cp $(find / -path /proc -prune -o -name train.py -path '*slime/train.py' -print | head -1) /root/check/train.py
(cd /root/check && PYTHONPATH=/root/check python build_samples.py $M/Qwen3-0.6B data > $O/samples.log 2>&1); mark "samples $?"
train one; train one_repeat
# The Dockerfile step, word for word.
python - > /tmp/step.sh <<'P'
import re
s=open("docker/Dockerfile.reef").read()
for a in re.findall(r"^ARG (T\w+=\S+)$",s,re.M): print("export",a)
i=s.index("RUN SGLANG_ROOT="); print(s[i+4:s.index("\n\n",i)])
P
bash -ex /tmp/step.sh > $O/step.log 2>&1; mark "dockerfile step exit $?"
pip install --no-cache-dir -e . > $O/reinstall.log 2>&1; pip check > $O/pipcheck_new.txt 2>&1; pip freeze > $O/freeze_new.txt
python -c "from sglang.srt.server_args import ServerArgs; import transformers, tokenizers, ray.dashboard.agent, megatron.bridge.peft.lora; print(transformers.__version__, tokenizers.__version__)" > $O/imports.log 2>&1; mark "imports $?"
serve new; tokens new; wait; mark NEW_CAPTURED
train one_new
python -m pytest -q -p no:cacheprovider -n 2 tests/slime_backend/test_qwen3_5_vision_numerics.py tests/core/test_prompt_encoding.py tests/slime_backend/test_megatron_lora.py > $O/tests.log 2>&1; mark "tests $?"
python $S/cmp.py > $O/cmp.txt 2>&1; mark COMPARED
cp reef/execution/sandbox/docker_trial.py /tmp/dt.py; cp /root/exp/docker_trial.py reef/execution/sandbox/docker_trial.py
mkdir -p /root/runs; ln -sfn "$PWD" /workspace/Reef 2>/dev/null
PYTHONPATH=/root/exp:/root/Megatron-LM ray start --head --num-gpus 2 --disable-usage-stats --port 6379 > $O/ray.log 2>&1
PYTHONPATH=/root/exp timeout 900 python /root/exp/run.py live async > $O/live.log 2>&1; mark "live $?"
mark ALL_DONE
