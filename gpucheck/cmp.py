"""Compare the old and new captures."""
import json, torch
O="/root/out/"
for m in ("q25","q3","q35"):
    try:
        a,b=[json.load(open(f"{O}tok_{m}_{t}.json")) for t in("old","new")]
        print("TOKENS",m,a["v"],b["v"],"tokens",a["tokens"],"differ:",[k for k in a["h"] if a["h"][k]!=b["h"][k]],"reef",a["h"]["reef_encoder_equals_full"],b["h"]["reef_encoder_equals_full"],"errors",b["h"]["template_errors"])
    except Exception as e: print("TOKENS",m,repr(e))
def d(x,y):
    return max([abs(p[0]-q[0]) for p,q in zip(x,y) if p[0] is not None and q[0] is not None] or [0])
for m in ("q25","q3","q35"):
    for s,t in (("old","old2"),("old","new")):
        try:
            a,b=[json.load(open(f"{O}srv_{m}_{x}.json")) for x in(s,t)]
            print("SERVE",m,s,t,"prompt ids equal",all([p[1] for p in x["in"]]==[p[1] for p in y["in"]] for x,y in zip(a,b)),"output equal",[x["text"]==y["text"] for x,y in zip(a,b)],"chat equal",[x["chat"]==y["chat"] for x,y in zip(a,b)],"usage",[x["usage"] for x in a]==[x["usage"] for x in b],"max logprob diff in",max(d(x["in"],y["in"]) for x,y in zip(a,b)),"out",max(d(x["out"],y["out"]) for x,y in zip(a,b)))
        except Exception as e: print("SERVE",m,s,t,repr(e))
R="/root/check/out/"
def g(r,s): return torch.load(f"{R}{r}/grads-{s}.pt")
def L(r): return [json.loads(l) for l in open(f"{R}{r}/steps-0.jsonl")]
for a,b in (("one","one_repeat"),("one","one_new")):
    try:
        for s in range(3):
            x,y=g(a,s),g(b,s); assert x.keys()==y.keys()
            n=sum((v.double()**2).sum() for v in x.values())**.5
            print("TRAIN",a,b,"step",s,"grad rel L2",float(sum(((x[k]-y[k]).double()**2).sum() for k in x)**.5/n),"norm",L(a)[s]["grad_norm"],L(b)[s]["grad_norm"],"loss",L(a)[s]["losses"].get("loss"),L(b)[s]["losses"].get("loss"),"rows equal",L(a)[s]["rows"]==L(b)[s]["rows"])
    except Exception as e: print("TRAIN",a,b,repr(e))
