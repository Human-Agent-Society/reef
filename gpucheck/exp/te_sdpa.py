"""Slime flag: --custom-megatron-init-path te_sdpa.install (put this file's folder on PYTHONPATH)."""
import torch

def sdpa(q, k, v, *, cu_seqlens_q, cu_seqlens_k, softmax_scale=None, causal=True, **_):
    if not causal:
        raise ValueError("only causal attention is replaced")
    groups = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    ends, out = cu_seqlens_q.tolist(), []
    for a, b in zip(ends, ends[1:]):
        x = torch.nn.functional.scaled_dot_product_attention(
            *(t[a:b].transpose(0, 1)[None] for t in (q, k, v)), is_causal=True, scale=softmax_scale)
        out.append(x[0].transpose(0, 1))
    return torch.cat(out).contiguous()

def install(args):
    from transformer_engine.pytorch.attention.dot_product_attention import backends
    backends.flash_attn_varlen_func_v4 = sdpa
