"""One-step SFT jobs on GSM8K through reef serve: e2e.py NAME MODEL PLAN. PLAN: comma list of new|old|kill, each with @LR. Keeps each export in exports/."""
import json, os, pathlib, signal, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request
import yaml
name, model, jobs, *extra = sys.argv[1:]
root = pathlib.Path(os.environ.get("RUNS", "/root/runs")) / name; root.mkdir(parents=True)
repo = "/workspace/Reef"; token = "t"; os.environ.update(REEF_TOKEN=token, REEF_MINIMAL_STATE_DIR=str(root), SGLANG_DISABLE_CUDNN_CHECK="1")
config = yaml.safe_load(open(f"{repo}/recipes/minimal/examples/slime/serve.yaml"))
config["reef"].pop("recipe-sources"); config["reef"].pop("recipe-api-url")
config["training"]["options"].update({k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in extra)})
(root / "serve.yaml").write_text(yaml.safe_dump(config))
import glob, shutil, pandas
from huggingface_hub import hf_hub_download
ROWS = pandas.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")).to_dict("records")
OPTIONS = json.load(open(f"{repo}/recipes/minimal/examples/slime/config.json"))["job_parameters"]["options"]
U = "http://127.0.0.1:8900"
def call(method, path, body=None, scenario="demo", raw=None, timeout=300):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(U + path, data, {"Authorization": "Bearer t", "Content-Type": "application/x-ndjson" if raw else "application/json", "x-reef-scenario": scenario}, method=method)
    try: return json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e: raise RuntimeError(f"{method} {path}: {e.code} {e.read()[:800]}") from None
began = time.time(); say = lambda *a: print(f"{time.time():.3f} {time.time() - began:7.1f}s", *a, flush=True)
server = subprocess.Popen(["reef", "serve", "-c", str(root / "serve.yaml")], cwd=repo, stdout=open(root / "reef.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
stop = threading.Event(); slow = []
def probe():
    while not stop.wait(0.5):
        t = time.time()
        try: call("POST", "/v1/chat/completions", {"model": "active", "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]})
        except Exception as e: slow.append((t, time.time() - t, str(e)[:100])); continue
        slow.append((t, time.time() - t, ""))
def wait(check, what, limit=1500):
    end = time.time() + limit
    while time.time() < end:
        if server.poll() is not None: raise SystemExit(f"reef ended: {what}")
        try: got = check()
        except (OSError, RuntimeError) as e: got = None; last = e
        if got: return got
        time.sleep(0.25)
    raise SystemExit(f"timeout: {what}")
try:
    wait(lambda: call("GET", "/healthz"), "healthz"); say("healthy")
    call("POST", "/reef/scenarios", {"name": "demo", "model": model})
    status = lambda: call("GET", "/reef/scenarios/demo/inference/status")
    current = wait(lambda: (s := status())["state"] == "ready" and s["artifact_id"], "ready"); say("serving", current)
    for n in range(len(jobs.split(","))):
        docs = "\n".join(json.dumps({"schema_version": "ATIF-v1.7", "session_id": f"s{n}-{i}", "agent": {"name": "a", "version": "1"}, "steps": [
            {"step_id": 1, "source": "user", "message": r["question"]}, {"step_id": 2, "source": "agent", "message": r["answer"]}]}) for i, r in enumerate(ROWS[16 * n:16 * n + 16]))
        call("POST", "/reef/namespaces/demo/data/trajectories?metadata=" + urllib.parse.quote(json.dumps({"kind": "trajectory", "trajectory_sets": [f"s{n}"], "scenarios": {"demo": "train"}})), raw=docs.encode())
    threading.Thread(target=probe, daemon=True).start()
    for n, step in enumerate(jobs.split(",")):
        mode, _, lr = step.partition("@")
        for flag, on in (("/tmp/oldorder", mode == "old"), ("/tmp/killsave", mode == "kill")):
            pathlib.Path(flag).unlink(missing_ok=True); on and pathlib.Path(flag).touch()
        asked = time.time()
        call("POST", "/reef/train", {"agent_record_id": f"r{n}", "text": "train", "session": "", "artifact_id": "", "sets": [{"name": f"s{n}"}], "parameters": {"objective": "sft", "options": {**OPTIONS, "rollout-batch-size": 16, "global-batch-size": 16, "lr": float(lr or 1e-5)}}})
        failed = len([x for x in call("GET", "/reef/scenarios/demo/jobs")["jobs"] if x["state"] in ("failed", "cancelled")])
        def moved():
            s = status()
            if s["state"] == "ready" and s["artifact_id"] != current: return s["artifact_id"]
            j = [x for x in call("GET", "/reef/scenarios/demo/jobs")["jobs"] if x["state"] in ("failed", "cancelled")]
            if len(j) > failed: print(j[-1]); raise SystemExit("job failed")
        current = wait(moved, "new version")
        part = [d for t, d, e in slow if t >= asked]; say(f"job {n} {step}: request to served {time.time() - asked:.1f}s, longest call {max(part, default=0):.2f}s, errors {sum(bool(e) for t, d, e in slow if t >= asked)}")
        newest = max(glob.glob(f"{root}/checkpoints/**/hf/*", recursive=True), key=lambda p: int(p.rsplit("/", 1)[1]) if p.rsplit("/", 1)[1].isdigit() else -1)
        subprocess.run(["cp", "-rl", newest, str(root / f"export-{n}")]); say("kept", newest)
        if n == 0: say("files", [(f.name, f.stat().st_size, round(f.stat().st_mtime, 2)) for f in sorted(pathlib.Path(newest).iterdir())])
        time.sleep(float(os.environ.get("GAP", "25")))
        say("jobs", [(x["state"], str(x.get("error"))[:200], [(c.get("step"), {k: v for k, v in (c.get("metrics") or {}).items() if "restart" in k or k.endswith(("loss", "lr"))}) for c in x.get("checkpoints", [])]) for x in call("GET", "/reef/scenarios/demo/jobs")["jobs"]][:1])
finally:
    stop.set(); os.killpg(server.pid, signal.SIGTERM)
    try: server.wait(120)
    except subprocess.TimeoutExpired: os.killpg(server.pid, signal.SIGKILL)
    subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL)
    for log in sorted(root.rglob("driver.log"), key=lambda p: p.stat().st_mtime): print("==", log.parent.name); [print(l[l.index("TIMING"):].rstrip()) for l in log.open(errors="replace") if "TIMING" in l]
    say("du", subprocess.run(["du", "-sh", *map(str, root.glob("checkpoints/*/*")), *map(str, root.glob("checkpoints/reef-scenarios/*/*"))], capture_output=True, text=True).stdout)
