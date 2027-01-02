"""One process: HF -> Megatron through Bridge, Reef's LoRA, 3 Adam steps, merged and adapter export. argv: model out"""
import hashlib, json, os, sys
from argparse import Namespace
import torch, transformers, tokenizers
M, out = sys.argv[1:]
for k, v in dict(RANK=0, WORLD_SIZE=1, LOCAL_RANK=0, MASTER_ADDR="127.0.0.1", MASTER_PORT=29611).items(): os.environ[k] = str(v)
torch.use_deterministic_algorithms(True, warn_only=True)
from megatron.bridge import AutoBridge
from reef.train.slime_backend.reef_adapters.megatron.lora import apply_megatron_lora
args = Namespace(megatron_lora_rank=8, megatron_lora_alpha=8, megatron_lora_dropout=0.0,
                 megatron_lora_target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"])
bridge = AutoBridge.from_hf_pretrained(M)
p = bridge.to_megatron_provider(load_weights=False)
p.tensor_model_parallel_size = p.pipeline_model_parallel_size = 1
p.fp16, p.bf16, p.params_dtype = False, True, torch.bfloat16
p.finalize(); p.initialize_model_parallel(seed=0)
hook = lambda ms: [apply_megatron_lora(m, args) for m in ms]
base = p.provide_distributed_model(wrap_with_ddp=False)
bridge.load_hf_weights(base)
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ids = torch.randint(0, 100000, (2, 256), device="cuda"); pos = torch.arange(256, device="cuda").expand(2, -1)
H = lambda t: hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]
r = {"v": [transformers.__version__, tokenizers.__version__]}
with torch.no_grad(): r["base_logits"] = H(base[0](ids, pos, None))
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).cuda()
with torch.no_grad(): r["hf_logits"] = H(hf(ids).logits)
del hf
model = hook(base); params = [(n, q) for n, q in model[0].named_parameters() if q.requires_grad]
r["trainable"] = len(params); opt = torch.optim.Adam([q for _, q in params], lr=1e-3); r["loss"] = []
for _ in range(3):
    loss = torch.nn.functional.cross_entropy(model[0](ids, pos, None)[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten())
    opt.zero_grad(); loss.backward(); r["loss"].append(loss.item()); opt.step()
def dig(it):
    h = hashlib.sha256(); n = 0
    for k, t in sorted(it, key=lambda x: x[0]): h.update(k.encode()); h.update(H(t).encode()); n += 1
    return [n, h.hexdigest()[:16]]
r["adapter_params"] = dig(params)
r["merged_export"] = dig((k, v) for k, v in bridge.export_hf_weights(model, show_progress=False))
r["adapter_export"] = dig((k, v) for k, v in bridge.export_adapter_weights(model, show_progress=False))
json.dump(r, open(out, "w")); print(json.dumps(r))
