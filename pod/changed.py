"""Share of bf16 values that differ between consecutive exports: changed.py RUN_DIR"""
import pathlib, sys, torch
from safetensors import safe_open
def load(d): return {k: f.get_tensor(k) for p in sorted(d.glob("*.safetensors")) for f in [safe_open(p, "pt")] for k in f.keys()}
dirs = sorted(pathlib.Path(sys.argv[1]).glob("export-*"), key=lambda p: int(p.name.split("-")[1]))
before = load(dirs[0])
for old, new in zip(dirs, dirs[1:]):
    after = load(new); total = changed = blocks = touched = 0; shares = {}
    for k, v in after.items():
        a, b = before[k].cuda().view(torch.uint16).int().flatten(), v.cuda().view(torch.uint16).int().flatten()
        d = a != b; c = int(d.sum()); total += d.numel(); changed += c; shares[k] = c / d.numel()
        pad = torch.nn.functional.pad(d, (0, -d.numel() % 2048)).view(-1, 2048).any(1); blocks += pad.numel(); touched += int(pad.sum())
    top = sorted(shares.items(), key=lambda x: x[1])
    print(f"{old.name} to {new.name}: {changed} of {total} changed = {changed / total:.4%}; 4 KiB blocks touched {touched / blocks:.1%}; least {top[0]}, median {top[len(top) // 2][1]:.4%}, most {top[-1]}", flush=True)
    before = after
