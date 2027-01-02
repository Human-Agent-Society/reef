set -ex
cd /root; git clone -q --depth 1 -b claude/record-sampled-tokens https://github.com/Human-Agent-Society/reef
python - <<'P'
import tomllib; d=tomllib.load(open('/root/reef/pyproject.toml','rb'))['project']['dependencies']; print('\n'.join(d)); open('/root/deps.txt','w').write('\n'.join(x for x in d if not x.startswith(('torch','transformers','tokenizers'))))
P
pip freeze | grep -iE "^(sglang|transformers|tokenizers|torch)" 
python -m venv --system-site-packages /root/v; /root/v/bin/pip install -q -e /root/reef
for m in Qwen/Qwen3-4B Qwen/Qwen3.5-4B; do /root/v/bin/hf download $m --local-dir /root/models/$(basename $m) -q || hf download $m --local-dir /root/models/$(basename $m); done
echo SETUP_OK
