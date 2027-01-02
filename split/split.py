"""How many training segments do real agent conversations give, from text and from recorded token IDs?

A real SGLang server answers Reef's own SGLang handler. An agent with a shell tool works on small tasks. Reef's own code
then makes each conversation's trajectory and its training segments, once from text and once from the recorded IDs.
split.py MODEL PARSER API KEEP_REASONING NAME"""
import asyncio, json, random, subprocess, sys, tempfile
from transformers import AutoTokenizer
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TokenizerChatTemplate, trajectory_segments
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.connections import ProviderConnections
from reef.inference.training_capture import with_recorded_tokens, provider_response
from reef.inference.types import InferenceArtifact
from reef.protocol.records import AgentRecord, RequestType
MODEL, PARSER, API, KEEP, NAME = sys.argv[1:6]
KEEP = KEEP == "1"; TURNS = 14; CONVERSATIONS = int(sys.argv[6]) if len(sys.argv) > 6 else 48
TASKS = ["Write a Python script fizz.py that prints FizzBuzz to 30, run it, and check the output.",
 "Create a CSV file with 10 rows of made-up sales, then compute the total per product with awk and with Python, and compare.",
 "Find the five largest files under /usr/lib/python3 and explain what the biggest one is.",
 "Write a bash function that reverses each line of a file, save it in rev.sh, and test it on a file that you create with UTF-8 text such as 'naïve café 日本語'.",
 "Write a Python module calc.py with add, sub, mul and div, a test file test_calc.py with asserts, and run the tests. Fix what fails.",
 "Make a small JSON config with nested objects and quotes, parse it with python, change one value and print the diff.",
 "Count how often each word occurs in /etc/passwd and /etc/group and show the top 10.",
 "Write a C program that prints the first 20 primes, compile it with gcc and run it. If gcc is missing, use Python."]
PARAMS = {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run"}, "timeout": {"type": "integer"}}, "required": ["command"]}
WRITE = {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}
SYSTEM = "You are a coding agent. Use the tools to do the task step by step, one or two tool calls at a time. Check your work, then say that you are done."
def tool(name, args, cwd):
    try:
        if name == "write_file":
            path = str(args["path"]).lstrip("/"); import os
            os.makedirs(os.path.dirname(f"{cwd}/{path}") or cwd, exist_ok=True); open(f"{cwd}/{path}", "w").write(str(args["content"])); return f"wrote {path}"
        done = subprocess.run(["bash", "-c", str(args["command"])], cwd=cwd, capture_output=True, text=True, timeout=15, errors="replace")
        return ((done.stdout + done.stderr)[:2500] or "(no output)") + f"\n[exit {done.returncode}]"
    except Exception as exc: return f"error: {type(exc).__name__}: {exc}"
async def conversation(handler, index):
    rng = random.Random(index); cwd = tempfile.mkdtemp(); task = TASKS[index % len(TASKS)]; records = []
    openai = API == "openai"
    messages = ([{"role": "system", "content": SYSTEM}] if openai else []) + [{"role": "user", "content": task}]
    for turn in range(TURNS):
        if openai:
            body = {"model": MODEL, "messages": list(messages), "max_tokens": 1500, "temperature": 0.7, "top_p": 0.95, "tools": [
                {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": PARAMS}},
                {"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": WRITE}}]}
            path = "/v1/chat/completions"
        else:
            body = {"model": MODEL, "system": SYSTEM, "messages": list(messages), "max_tokens": 1500, "temperature": 0.7, "top_p": 0.95, "tools": [
                {"name": "bash", "description": "Run a shell command", "input_schema": PARAMS}, {"name": "write_file", "description": "Write a file", "input_schema": WRITE}]}
            path = "/v1/messages"
        try: answer = await handler.inference(InferenceArtifact("a-1"), path, body)
        except Exception as exc: print("call failed", type(exc).__name__, str(exc)[:200], flush=True); break
        records.append(AgentRecord.create(scenario="s", request_type=RequestType.INFERENCE, artifact_id="a-1",
            payload={**body, "artifact_id": "a-1", "response": with_recorded_tokens(answer)}))
        answer = provider_response(answer)
        if openai:
            message = dict(answer["choices"][0]["message"])
            if answer["choices"][0]["finish_reason"] == "length": break
            if not KEEP: message.pop("reasoning_content", None)
            messages.append(message); calls = [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []]
            if not calls: break
            for call_id, name, arguments in calls:
                try: args = json.loads(arguments)
                except ValueError: args = {}
                messages.append({"role": "tool", "tool_call_id": call_id, "content": await asyncio.to_thread(tool, name, args, cwd)})
        else:
            if answer["stop_reason"] == "max_tokens": break
            content = [b for b in answer["content"] if KEEP or b["type"] != "thinking"]
            messages.append({"role": "assistant", "content": content}); calls = [b for b in content if b["type"] == "tool_use"]
            if not calls: break
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": await asyncio.to_thread(tool, b["name"], b["input"], cwd)} for b in calls]})
    return records
def ids(record):
    r = record.payload["response"]; return r["prompt_token_ids"], (r["choices"][0]["token_ids"] if "choices" in r else r["token_ids"])
async def main():
    handler = SGLangInferenceHandler("http://127.0.0.1:30000", model_path=MODEL, tool_call_parser=PARSER, timeout_s=300)
    connections = None
    gate = asyncio.Semaphore(16)
    async def one(i):
        async with gate: return await conversation(handler, i)
    found = await asyncio.gather(*(one(i) for i in range(CONVERSATIONS)))
    tokenizer = AutoTokenizer.from_pretrained(MODEL); template = TokenizerChatTemplate(tokenizer, {})
    out = {"name": NAME, "conversations": 0, "calls": 0, "follow": 0, "extends": 0, "text": [0, 0], "ids": [0, 0], "text_left_out": 0, "ids_left_out": 0, "text_not_sampled": 0}
    causes, samples = {}, []
    for records in found:
        if not records: continue
        out["conversations"] += 1; out["calls"] += len(records)
        for before, after in zip(records, records[1:]):
            p, c = ids(before); q, _ = ids(after); out["follow"] += 1; whole = [*p, *c]
            if q[:len(whole)] == whole: out["extends"] += 1; continue
            at = next((i for i, (a, b) in enumerate(zip(whole, q)) if a != b), min(len(whole), len(q)))
            sampled, sent = tokenizer.decode(whole[max(at - 6, 0):at + 12]), tokenizer.decode(q[max(at - 6, 0):at + 12])
            same_text = tokenizer.decode(whole) == tokenizer.decode(q)[:len(tokenizer.decode(whole))]
            where = "in the prompt" if at < len(p) else "in the reply"
            key = f"{where}, {'same text, other tokens' if same_text else 'other text'}"; causes[key] = causes.get(key, 0) + 1
            samples.append({"cause": key, "sampled": sampled, "sent": sent})
        trajectory = make_trajectory(records).trajectory
        for kind, use in (("text", False), ("ids", True)):
            try: parts = trajectory_segments(template, trajectory, use_recorded_ids=use)
            except ValueError as exc: out[f"{kind}_left_out"] += 1; samples.append({"cause": kind, "error": str(exc)[:200]}); continue
            out[kind][0] += len(parts); out[kind][1] += sum(len(p.tokens) for p in parts)
    print("RESULT", json.dumps({**out, "causes": causes}), flush=True)
    random.Random(1).shuffle(samples)
    for sample in samples[:14]: print("SAMPLE", json.dumps(sample, ensure_ascii=False), flush=True)
    with open(f"/root/{NAME}.json", "w") as f: json.dump([[r.payload for r in records] for records in found], f)
asyncio.run(main())
