import json, torch
R = "/root/check/"; man = json.load(open(R + "data/manifest.json"))
def steps(run, rank=0): return [json.loads(l) for l in open(f"{R}out/{run}/steps-{rank}.jsonl")]
def flat(run, s): g = torch.load(f"{R}out/{run}/grads-{s}.pt"); return g
def compare(a, b):
    for s in range(3):
        x, y = flat(a, s), flat(b, s); assert x.keys() == y.keys()
        d = sum(((x[k] - y[k]).double() ** 2).sum() for k in x) ** .5; n = sum((x[k].double() ** 2).sum() for k in x) ** .5; ny = sum((y[k].double() ** 2).sum() for k in y) ** .5
        dot = sum((x[k].double() * y[k].double()).sum() for k in x)
        worst = max(((x[k] - y[k]).norm() / x[k].norm()).item() for k in x)
        la, lb = steps(a)[s], steps(b)[s]
        print(f"{a} vs {b} step {s}: grad rel L2 {d/n:.3e} 1-cos {1-dot/(n*ny):.3e} worst param {worst:.3e} norms {n:.6f} {ny:.6f} reported {la['grad_norm']:.6f} {lb['grad_norm']:.6f} loss {la['losses'].get('loss')} {lb['losses'].get('loss')}")
compare("one", "one_repacked"); compare("one", "two")
x, y = flat("one", 0), flat("one", 1)
print("scale: one step 0 vs one step 1 rel L2", (sum(((x[k]-y[k]).double()**2).sum() for k in x)**.5 / sum((x[k].double()**2).sum() for k in x)**.5).item())
for run, ranks in (("one", 1), ("two", 2)):
    where = {}; count = 0
    for r in range(ranks):
        for st in steps(run, r):
            if st["rollout"] == 0:
                for row in st["rows"]: where.setdefault(man["owner"][row], []).append((st["step"], r)); count += 1
    print(run, "rows seen", count, "of", man["rows"], "rollouts", len(where), "in several steps", sum(len({s for s, _ in v}) > 1 for v in where.values()), "on both ranks", sum(len({r for _, r in v}) > 1 for v in where.values()))
def secs(run):
    t = {}
    for r in (0, 1):
        for st in steps(run, r):
            if st["rollout"] >= 1: t.setdefault((st["rollout"], st["step"]), []).append(st["seconds"])
    per = {}
    for (ro, s), v in t.items(): per[ro] = per.get(ro, 0) + max(v)
    return sorted(per.values())
a, b = secs("two"), secs("merged_two"); ma, mb = a[len(a)//2], b[len(b)//2]
print("train seconds per rollout", a, b, "share of repeated prompts", 1 - mb / ma)
for kind, tasks in (("no-think", [0]), ("thinking", [1,2,3,4]), ("compacted", [5]), ("all", range(6))):
    q = [m for m in man["rollouts"] if m["task"] in tasks]; rt, mt = sum(m["row_tokens"] for m in q), sum(m["merged_tokens"] for m in q)
    print(kind, "rollouts", len(q), "rows", sum(m["rows"] for m in q), "sampled", sum(m["sampled"] for m in q), "row tokens", rt, "without repeats", mt, "repeated share", round(1 - mt / rt, 4))
print("peak GB", {r: max(s["peak_gb"] for s in steps(r)) for r in ("one", "two", "merged_two")})
