"""Start SGLang on one GPU and save greedy output and log-probs. argv: model_dir out.json port"""
import json, subprocess, sys, time, urllib.request
model, out, port = sys.argv[1:]
U = f"http://127.0.0.1:{port}"
def post(path, body):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))
p = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--port", port, "--mem-fraction-static", "0.6",
                      "--random-seed", "1", "--trust-remote-code"], stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(150):
        time.sleep(2)
        if p.poll() is not None: sys.exit("server exited, see " + out + ".log")
        try: urllib.request.urlopen(U + "/health_generate", timeout=20); break
        except Exception: pass
    prompts = ["What is 17 * 23?", "Écris une phrase sur la mer.", "写一首关于秋天的短诗。", "def reverse(s):", "Name three primes above 50.", "Explain DNS briefly."]
    rows = []
    for text in prompts:
        r = post("/generate", {"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": 128}, "return_logprob": True, "logprob_start_len": 0})
        m = r["meta_info"]
        rows.append({"text": r["text"], "ids": r.get("output_ids"), "in": [x[:2] for x in m["input_token_logprobs"]], "out": [x[:2] for x in m["output_token_logprobs"]]})
        c = post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64})
        rows[-1]["chat"] = c["choices"][0]["message"]; rows[-1]["usage"] = c["usage"]["prompt_tokens"]
    json.dump(rows, open(out, "w")); print("saved", out)
finally:
    p.terminate(); p.wait(60)
