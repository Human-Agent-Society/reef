"""Real multi-turn Qwen3 rollouts -> Reef rows -> Slime samples. argv: model out_dir"""
import json, random, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from reef.protocol.samples.generator import RolloutTurn, TaskRollout
from reef.train.slime_backend.rollout_state import apply_rollout, assembled_fields
from reef.train.task_rollouts import HarborSettings, rollout_assembly, rollout_rows
from slime.utils.types import Sample

model_path, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
PER_TASK, TURNS, NEW = 4, 4, 640
TASKS = ["What is 17 * 23?", "Name three prime numbers above 50.", "Write a Python one-liner that reverses a string.",
         "Which is larger, 9.11 or 9.9?", "How many minutes are in a week?", "Solve 3x + 7 = 31."]
NEXT = ["Check that answer another way.", "Explain it to a child in two sentences.", "Now state only the final answer."]
NO_THINK, COMPACT = 0, 5
torch.manual_seed(0); rng = random.Random(0)
tok = AutoTokenizer.from_pretrained(model_path); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).cuda().eval()
stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

def render(messages, task):
    return list(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=task != NO_THINK))

@torch.no_grad()
def generate(prompts):
    width = max(map(len, prompts))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts]).cuda()
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts]).cuda()
    full = model.generate(ids, attention_mask=mask, max_new_tokens=NEW, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                          eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id)[:, width:].tolist()
    outs = []
    for row in full:
        end = next((i + 1 for i, t in enumerate(row) if t in stops), len(row))
        outs.append(row[:end])
    return outs

@torch.no_grad()
def log_probs(prompt, output):
    logits = model(torch.tensor([prompt + output]).cuda()).logits[0, len(prompt) - 1 : -1].float()
    picked = torch.log_softmax(logits, -1).gather(1, torch.tensor(output).cuda()[:, None])[:, 0].tolist()
    # Slightly off-policy, so that the loss is not zero by symmetry.
    return [min(0.0, value + rng.gauss(0, 0.2)) for value in picked]

jobs = [{"task": t, "messages": [{"role": "user", "content": q}], "turns": [], "calls": []} for t, q in enumerate(TASKS) for _ in range(PER_TASK)]
for turn in range(TURNS):
    prompts = [render(j["messages"], j["task"]) for j in jobs]
    for job, prompt, output in zip(jobs, prompts, generate(prompts), strict=True):
        text = tok.decode(output, skip_special_tokens=True)
        fresh = len(prompt) if turn == 0 or (job["task"] == COMPACT and turn == 2) else len(render(job["messages"][-1:], job["task"]))
        lp = log_probs(prompt, output)
        training = {"tokens": prompt + output, "loss_mask": [1] * len(output), "rollout_log_probs": lp, "weight_version": "0",
                    "finish_reason": "stop" if output[-1] in stops else "length", "response_message": {"role": "assistant", "content": text}}
        job["turns"].append(RolloutTurn({"messages": list(job["messages"])}, {"training": training}))
        job["calls"].append((prompt, output, lp, fresh))
        if turn + 1 < TURNS:
            if job["task"] == COMPACT and turn == 1:
                job["messages"] = [{"role": "user", "content": f"Summary of the work so far: the question was {TASKS[COMPACT]!r} and it is solved. {NEXT[turn]}"}]
            else:
                job["messages"] += [{"role": "assistant", "content": text}, {"role": "user", "content": NEXT[turn]}]

assembly = rollout_assembly(HarborSettings())
split, merged, manifest = [], [], []
for index, job in enumerate(jobs):
    reward = rng.choice([0.0, 0.5, 1.0]) if index % PER_TASK else 1.0
    if index % PER_TASK == 1: reward = 0.0
    rollout = TaskRollout(task_path=Path("t"), name=f"t{job['task']}", rollout_id=str(index), reward=reward, rewards={"reward": reward}, error="",
                          receipts=(), failed_calls=0, report_agent_record_ids=(), trial_uri=None, turns=tuple(job["turns"]))
    rows = assembled_fields(rollout, rollout_rows(rollout, rollout.name, assembly, "a0"), 0, context_refused=False)
    made = apply_rollout(Sample(group_index=job["task"], index=index, metadata={}), rows)
    sampled = sum(len(o) for _, o, _, _ in job["calls"])
    if sum(sum(s.loss_mask) for s in made) != sampled:
        raise SystemExit(f"rollout {index} does not train each sampled token once")
    split += made
    one = Sample(group_index=job["task"], index=index, metadata={}); one.rollout_id = index
    tokens, mask, lps = [], [], []
    for prompt, output, lp, fresh in job["calls"]:
        context = prompt[len(prompt) - fresh :]
        tokens += context + output; mask += [0] * fresh + [1] * len(output); lps += [0.0] * fresh + lp
    first = job["calls"][0][3]
    one.tokens, one.loss_mask, one.rollout_log_probs, one.response_length = tokens, mask[first:], lps[first:], len(tokens) - first
    one.reward, one.status = reward, Sample.Status.COMPLETED
    merged.append(one)
    manifest.append({"task": job["task"], "rows": len(made), "sampled": sampled, "row_tokens": sum(len(s.tokens) for s in made), "merged_tokens": len(tokens), "reward": reward})
for name, samples in (("split", split), ("merged", merged)):
    torch.save({"rollout_id": 0, "samples": [s.to_dict() for s in samples]}, out / f"{name}.pt")
(out / "manifest.json").write_text(json.dumps({"rollouts": manifest, "owner": {f"{sum(s.tokens)}-{len(s.tokens)}-{s.response_length}": s.rollout_id for s in split}, "rows": len(split)}))
print(json.dumps(manifest))
