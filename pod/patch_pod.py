"""Pod only. Add TIMING lines to Slime and Reef, and replace flash attention, which fails on this GPU, with PyTorch's.
The files are edited in place: --custom-megatron-init-path would keep the component from reusing its workers."""
import importlib.util, pathlib
def add(module, text):
    path = pathlib.Path(importlib.util.find_spec(module).origin)
    if text not in path.read_text(): path.write_text(path.read_text() + "\n# POD\n" + text)
TIMED = '''
import functools as _f, time as _t
def _timed(owner, name, label=None):
    original = getattr(owner, name) if not isinstance(owner, dict) else owner[name]
    @_f.wraps(original)
    def run(*a, **k):
        began = _t.time()
        try: return original(*a, **k)
        finally: print(f"TIMING {began:.3f} {_t.time() - began:.3f} {label or name}", flush=True)
    owner.__setitem__(name, run) if isinstance(owner, dict) else setattr(owner, name, run)
'''
add("slime.backends.megatron_utils.model", TIMED + '_timed(globals(), "save_checkpoint", "megatron_save")\n')
add("slime.backends.megatron_utils.hf_checkpoint_saver", TIMED + '_timed(globals(), "save_hf_model_to_path", "hf_export")\n')
add("reef.train.slime_backend.training_loop", TIMED + "".join(f'_timed(SlimeJobRunner, "{n}")\n' for n in ("run", "train_and_save", "save_rollout")))
add("reef.train.slime_backend.training_loop", """
# One server compares both orders, and kills its driver in the middle of a Megatron save.
import signal as _s, threading as _th
_first = SlimeJobRunner.reports_export_first
SlimeJobRunner.reports_export_first = property(lambda self: _first.fget(self) and not os.path.exists("/tmp/oldorder"))
_save = SlimeTrainGroup.save_training_state
def _killed(self, rollout_id):
    if os.path.exists("/tmp/killsave"):
        os.remove("/tmp/killsave"); _th.Timer(3, lambda: os.kill(os.getpid(), _s.SIGKILL)).start(); print("TIMING killing the driver in 3 s", flush=True)
    return _save(self, rollout_id)
SlimeTrainGroup.save_training_state = _killed
_timed(SlimeTrainGroup, "export_version"); _timed(SlimeTrainGroup, "save_training_state")
""")
add("reef.train.slime_backend.runner", TIMED + '_timed(SlimeWorkers, "start", "start_workers")\n')
add("transformer_engine.pytorch.attention.dot_product_attention.backends", '''
def _sdpa(q, k, v, *, cu_seqlens_q, cu_seqlens_k, softmax_scale=None, causal=True, **_):
    import torch as _torch
    if not causal: raise ValueError("only causal attention is replaced")
    groups = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    ends, out = cu_seqlens_q.tolist(), []
    for a, b in zip(ends, ends[1:]):
        x = _torch.nn.functional.scaled_dot_product_attention(*(t[a:b].transpose(0, 1)[None] for t in (q, k, v)), is_causal=True, scale=softmax_scale)
        out.append(x[0].transpose(0, 1))
    return _torch.cat(out).contiguous()
flash_attn_varlen_func_v4 = _sdpa
''')
print("patched")
