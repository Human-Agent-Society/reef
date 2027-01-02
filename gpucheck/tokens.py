"""Hash the token output of one model directory. argv: model_dir out.json corpus_dir"""
import json,hashlib,random,pathlib,sys,time,logging
logging.disable(50)
import tokenizers,transformers
from sglang.srt.utils.hf_transformers_utils import get_tokenizer
from transformers import AutoTokenizer
from reef.core.prompt_encoding import prompt_encoder
hf=AutoTokenizer.from_pretrained(sys.argv[1]); sg=get_tokenizer(sys.argv[1]); enc=prompt_encoder(AutoTokenizer.from_pretrained(sys.argv[1]))
r=random.Random(7); docs=[]
for p in sorted(p for p in pathlib.Path(sys.argv[3]).rglob("*") if p.suffix in {".md",".rst",".py",".json"} and p.is_file())[:1500]: docs.append(p.read_text(errors="replace")[:20000])
sp=list(hf.get_added_vocab()); uni=[chr(c) for c in (*range(0,0x3000),*range(0x4e00,0x4e80),*range(0xac00,0xac80),*range(0x1f300,0x1f700))]
n_ids=max(hf.get_vocab().values())+1
def fuzz():
    return "".join(r.choice([lambda:r.choice(sp),lambda:"".join(r.choices(uni,k=r.randint(1,8))),lambda:r.choice([" ","  ","\n","\r\n\r\n","\t"," \n "]),lambda:r.choice(["e\u0301","don't","'RE","123456","\u212b","<|im_","</think"]),lambda:(lambda d:(lambda i:d[i:i+r.randint(1,80)])(r.randrange(max(1,len(d)))))(r.choice(docs))])() for _ in range(r.randint(1,14)))
texts=docs+[fuzz() for _ in range(20000)]
h={}
def rec(n,it):
    m=hashlib.sha256(); c=0
    for x in it: m.update(json.dumps(x).encode()); c+=1
    h[n]=[c,m.hexdigest()[:20]]
ids=[hf(t,add_special_tokens=False)["input_ids"] for t in texts]; rec("hf_encode",ids)
rec("hf_default",(hf.encode(t) for t in texts)); rec("sglang_encode",(sg.encode(t) for t in texts)); rec("decode",(hf.decode(i) for i in ids)); rec("decode_skip",(sg.decode(i,skip_special_tokens=True) for i in ids))
rand=[[r.randrange(n_ids) for _ in range(40)] for _ in range(5000)]; rec("decode_random_ids",(hf.decode(i) for i in rand)); rec("batch_decode",sg.batch_decode(rand))
def msgs():
    o=[]
    for _ in range(r.randint(1,6)):
        o+=[dict(role="user",content=r.choice(texts)[:3000]),dict(role="assistant",content=r.choice(texts)[:3000],tool_calls=[dict(type="function",function=dict(name="f",arguments=dict(é="<b>&",n=1.5)))] if r.random()<.3 else None)]
    return o
ch=[(msgs(),r.random()<.5,r.random()<.3) for _ in range(1500)]
tool=[dict(type="function",function=dict(name="f",description="d'é <x>",parameters=dict(type="object")))]
def kw(t,w): return dict(add_generation_prompt=True,enable_thinking=t,tools=tool if w else None)
def tryit(f):
    try: return f()
    except Exception as e: return type(e).__name__
text=[tryit(lambda: sg.apply_chat_template(m,tokenize=False,**kw(t,w))) for m,t,w in ch]; h["template_errors"]=sum(x.endswith("Error") and len(x)<30 for x in text); rec("chat_text",text)
full=[sg.encode(x,add_special_tokens=False) for x in text]; ids2=[tryit(lambda: list(sg.apply_chat_template(m,tokenize=True,return_dict=False,**kw(t,w)))) for m,t,w in ch]; rec("chat_ids_direct",ids2); rec("chat_ids",full)
got=[enc.encode(x) for x in text] if enc else None; h["reef_encoder_equals_full"]=[enc is not None,got==full]
h["vocab"]=hashlib.sha256(json.dumps(sorted(hf.get_vocab().items())).encode()).hexdigest()[:20]; h["len"]=[len(hf),hf.eos_token_id,hf.pad_token_id,hf.vocab_size]
open(sys.argv[2],"w").write(json.dumps(dict(v=[transformers.__version__,tokenizers.__version__,type(hf).__name__,type(sg).__name__],tokens=sum(map(len,ids)),h=h),indent=0))
