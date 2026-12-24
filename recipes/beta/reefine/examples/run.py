"""Reefine on pi, end to end: ask, wait, activate, install, show.

One demo (``./run.sh bugfix`` or ``./run.sh research``):

    ask     - the request goes to ``POST /reef/report`` as the feedback of a
              report, which the running recipe takes as its next request
    wait    - the rounds of the recipe file a training job for it, whose
              method designs the change, writes it and reviews it, and run
              the health task on the harness that the job made. The reason
              of a round says how the request ended
    activate - a harness that changes an extension waits for a person; the
              page of the request says what it changed, and the demo
              activates it through the route (a person reads the page first)
    install - the active selection's source tree
              (``GET /reef/harness?form=source``) renders for pi with a model
              binding at this Reef into work/harness; when the snapshot names
              ``requires``, the demo checks each item on this machine first,
              and an unmet one stops it
    show    - one ``pi -p`` session on the installed tree, with the session's
              tool calls in order and its final answer

The measurement (``./run.sh measure``) posts a fixed list of requests one
after another, each once the one before it ended, and prints one row per
request and the counts: filed, answered (the job made a harness), served, and
waiting for a person.

Start this through ./run.sh: it starts the Reef these constants point at
from configs/serve-demo.yaml, runs the recipe directory on the scenario,
installs the active selection, and runs a mode.
The demo is the client here: it pulls, renders and runs the snapshot itself.
Every mode writes work/<mode>-<timestamp>.json with the raw rows it read.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlencode

from reef_client import ReefClient, ReefClientError

from reef.execution.sandbox.process import LocalExecutor, ProgramTimeoutError
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.trajectory import final_assistant_text
from reef.harness.runs.vendor_install import AdapterProgram
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.methods.reefine.agent import launch_pi, tool_calls

SERVICE_URL = "http://127.0.0.1:8901"  # serve-demo.yaml's port
SCENARIO = "reefine-demo"  # this workload's isolated lane
TOKEN = os.environ.get("REEF_TOKEN", "")  # run.sh exports the token of the deployment
MODEL = os.environ.get("REEFINE_MODEL", "gemma4:26b")  # run.sh exports the same default
# A local model writes the change and reviews it, and one pi run in a container checks the harness. The first request
# also builds the images of the round and of the health task.
REQUEST_TIMEOUT_S = 3600.0
POLL_S = 5.0

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
# The install writes the rendered tree and the snapshot metadata file here.
INSTALL_ROOT = WORK / "harness"
DEMOS = HERE / "demos"
SNAPSHOT_FILE = ".reef-harness-release"
#: pi's provider file: the model binding writes provider reef there, and pi sends that provider's headers.
PI_MODELS = "pi-agent/models.json"
SHOW_TIMEOUT_S = 600.0
CHECK_TIMEOUT_S = 30.0

SHOW_PROMPTS = {
    "bugfix": "fix the bug in adder.py",
    "research": "what is the best known lower bound for sorting by comparisons, with a source",
}

#: The measurement's requests: short harness changes a skill or the rules answer, no extension.
MEASURE_REQUESTS = (
    "answer in one sentence when the question is arithmetic",
    "always show the command you ran before you show its output",
    "when you edit a file, print the diff after the edit",
    "prefer python over shell for anything longer than one line",
    "when a task names a file that does not exist, say so before you create it",
    "end every answer to a counting question with the number alone on the last line",
    "run the project's tests before you say a change is done",
    "when a command fails, show its exit code and the last ten lines of its output",
    "keep replies under a hundred words unless the user asks for detail",
    "add a skill that explains how to read a csv file with the standard library",
    "add a skill named plan-first that tells you to list the steps before you edit any file",
    "when you finish a task, name the files you changed",
)


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def request_text(demo):
    """The request of demos/<demo>.md: the text of its first fenced block, as one line."""
    inside, block = False, []
    for line in (DEMOS / f"{demo}.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            if inside:
                break
            inside = True
            continue
        if inside:
            block.append(line.strip())
    text = " ".join(part for part in block if part)
    if not text:
        raise SystemExit(f"demos/{demo}.md carries no fenced request")
    return text


# -- the service ----------------------------------------------------------------------------------------------


def service_client():
    # The first call loads the model on a local server, minutes beside a model already resident.
    return ReefClient(SERVICE_URL, token=TOKEN, timeout_s=300.0)


def scenario_headers():
    return {"x-reef-scenario": SCENARIO}


def fetch_text(path):
    """One raw read of a route that answers text, not JSON: a request's page."""
    request = urllib.request.Request(
        f"{SERVICE_URL}{path}", headers={"Authorization": f"Bearer {TOKEN}", **scenario_headers()}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def catalog_rows(client):
    """The catalog oldest first, as GET /reef/harness/artifacts lists it; empty before the scenario exists."""
    try:
        return client.get("/reef/harness/artifacts", extra_headers=scenario_headers())["artifacts"]
    except ReefClientError as exc:
        if exc.status != 404:
            raise
        return []


def request_row(rows, request_id):
    """The catalog row of the job that answered the training request ``request_id``, or None."""
    for row in rows:
        if ((row.get("metrics") or {}).get("training_request") or {}).get("id") == request_id:
            return row
    return None


def recipe_run(client):
    """The recipe run that runs on the scenario, with its newest rounds. No request is answered without one."""
    path = f"/reef/scenarios/{SCENARIO}/recipe-runs"
    runs = client.get(path)["runs"]
    running = [run["run_id"] for run in runs if run["state"] == "running"]
    if not running:
        ended = f"the last one is {runs[-1]['state']}: {runs[-1]['reason']}" if runs else "it has no run"
        raise SystemExit(f"no recipe runs on {SCENARIO} ({ended}); start it with run.sh")
    return client.get(f"{path}/{running[-1]}")


def harness_manifest(client, artifact_id=None):
    """The source tree of ``artifact_id``, by default of the harness that serves. The first tree of a scenario is
    empty: this form gives it with no files, where the rendered form answers 404."""
    query = urlencode({"form": "source", **({"artifact_id": artifact_id} if artifact_id else {})})
    return client.get(f"/reef/harness?{query}", extra_headers=scenario_headers())


def changes_of(metrics):
    """The job's patch as ``write path`` and ``remove path`` lines, in path order."""
    patch = metrics.get("patch") or {}
    return [f"{'remove' if text is None else 'write'} {path}" for path, text in sorted(patch.items())]


def parts_of(metrics):
    """The parts of the tree the job's patch touches."""
    parts = metrics.get("patch_parts") or {}
    return sorted({parts.get(path, "?") for path in metrics.get("patch") or {}})


def requires_of(items):
    return ", ".join(f"{item.get('name')} ({item.get('kind', '?')})" for item in items) or "nothing"


# -- the client: ask, install --------------------------------------------------------------------------------


def installed_artifact():
    """The ID of the installed artifact, or None when nothing is installed. Install again to replace an older install."""
    try:
        metadata = json.loads((INSTALL_ROOT / SNAPSHOT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return metadata.get("artifact_id")


def unmet(items):
    """The requires items this machine does not meet: an env item whose variable is unset, a binary not on PATH,
    an item whose check does not exit 0. The demo runs each check unasked; a person would read it first."""
    missing = []
    for item in items:
        check = item.get("check")
        if item.get("kind") == "env":
            met = bool(os.environ.get(check or item.get("name", "")))
        elif item.get("kind") == "binary" and not check:
            met = shutil.which(str(item.get("name"))) is not None
        else:
            try:
                met = (
                    subprocess.run(
                        ["bash", "-lc", str(check)], capture_output=True, timeout=CHECK_TIMEOUT_S
                    ).returncode
                    == 0
                )
            except subprocess.TimeoutExpired:
                met = False
        if not met:
            missing.append(item)
    return missing


def install(artifact_id=None):
    """Render the active selection (or ``artifact_id``) for pi with a model binding at this Reef, into work/harness.

    Return the artifact ID, or None when the artifact requires something this machine lacks.
    """
    manifest = harness_manifest(service_client(), artifact_id)
    requires = manifest.get("requires") or []
    say(f"requires: {requires_of(requires)}")
    missing = unmet(requires)
    if missing:
        for item in missing:
            say(f"unmet: {item.get('name')} ({item.get('kind')}): {item.get('prompt') or 'no prompt given'}")
        return None
    descriptor = get_adapter("pi")
    binding = ModelBinding(base_url=SERVICE_URL, model=MODEL, api_key=TOKEN)
    files = render_tree(HarnessTree(manifest["files"]), descriptor, binding.config_overlays(descriptor))
    # Reef answers a model call only with the scenario header. The render refuses a tree that sets provider
    # headers, so the client adds its own to its binding after the render; pi sends them on every call.
    models = json.loads(files[PI_MODELS])
    models["providers"]["reef"]["headers"] = scenario_headers()
    files[PI_MODELS] = json.dumps(models, indent=2, sort_keys=True) + "\n"
    shutil.rmtree(INSTALL_ROOT, ignore_errors=True)
    for relative, content in files.items():
        target = INSTALL_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    record = {"artifact_id": manifest["artifact_id"], "files": sorted(files)}
    (INSTALL_ROOT / SNAPSHOT_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    say(f"installed artifact {manifest['artifact_id']} at {INSTALL_ROOT}")
    return manifest["artifact_id"]


def ask(text):
    """Send ``text`` as the feedback of a report, a request to the recipe; return the ID of the report.

    A refusal is a stop, with the service's answer saying why."""
    say(f"ask: POST /reef/report {text!r}")
    try:
        answer, _ = service_client().post("/reef/report", SCENARIO, {"feedback": text})
    except ReefClientError as exc:
        raise SystemExit(f"the request was not accepted: {exc}") from exc
    say(f"accepted: report {answer['agent_record_id']}")
    return answer["agent_record_id"]


def end_of(rounds, report):
    """How the request of ``report`` ended, or None while it is under way: ``result``, ``reason`` and ``request_id``.

    ``result`` is ``served``, ``waits`` (a person must activate the harness), ``unhealthy`` (the health task failed),
    ``no version`` (the job failed or changed nothing) or ``refused`` (Reef refused the request, which has no
    ``request_id``). The reason of a round starts with the training request, whose ID ends with the ID of the report.
    """
    for entry in rounds:
        decision = entry.get("decision") or {}
        reason = decision.get("reason") or ""
        if reason.startswith(f"report {report}: "):
            return {"result": "refused", "reason": reason, "request_id": None}
        named = re.match(rf"request (\S+-{re.escape(report)}): ", reason)
        if named is None:
            continue
        if decision.get("outcome") == "served":
            if entry.get("activation_commit") is None:
                return None  # The round chose the harness, and it does not serve yet.
            result = "served"
        elif "waits for a person" in reason:
            result = "waits"
        elif "the health task failed" in reason:
            result = "unhealthy"
        else:
            result = "no version"
        return {"result": result, "reason": reason, "request_id": named[1]}
    return None


def newest_round(client):
    """The number of the newest decided round, or -1."""
    return max((entry["round"] for entry in recipe_run(client)["rounds"] if entry.get("decision")), default=-1)


def wait_for_end(client, report, shown, deadline):
    """The end of the request of ``report`` (``end_of``), or None at the deadline. The reason of each round after the
    round ``shown`` is printed as it lands. The rounds answer the requests oldest first, so an earlier request may end
    before this one."""
    while time.monotonic() < deadline:
        try:
            rounds = recipe_run(client)["rounds"]
        except (TimeoutError, OSError):
            # A busy service answers late; one that is gone does not answer /healthz.
            try:
                client.get("/healthz")
            except (ReefClientError, TimeoutError, OSError) as exc:
                raise SystemExit("the service stopped answering; check work/reef.log") from exc
            time.sleep(POLL_S)
            continue
        for entry in rounds:
            if entry.get("decision") and entry["round"] > shown:
                shown = entry["round"]
                say(f"round {shown}: {entry['decision']['reason']}")
        end = end_of(rounds, report)
        if end is not None:
            return end
        time.sleep(POLL_S)
    return None


def activate(client, request_id, artifact_id, run_dir):
    """Save the page of the request beside the run, print its URL, and make ``artifact_id`` the harness that the
    scenario serves."""
    page = f"/reef/harness/requests/{quote(request_id, safe='')}/page"
    saved = run_dir / "request.html"
    saved.write_text(fetch_text(page), encoding="utf-8")
    say(f"it waits: the page says what changed: {SERVICE_URL}{page} (saved as {saved.relative_to(HERE)})")
    say("activate: the demo is scripted; a person reads the page first")
    body = {"served": {artifact_id: 100}}
    answer, _ = client.post(f"/reef/scenarios/{SCENARIO}/update", SCENARIO, body)
    if answer.get("served") != body["served"]:
        raise SystemExit(f"reef answered the update without artifact {artifact_id}: {answer}")
    say(f"activated: artifact {artifact_id} is active")


# -- the show session -----------------------------------------------------------------------------------------


def show(mode, run_dir):
    """One pi session on the installed tree in the mode's workspace; the tool calls in order and the final answer.

    The session runs headless, as a run does, over a copy of the installed
    files; pi's own session log is the record this driver reads."""
    root = run_dir / "session"
    workspace = root / "workspace"
    if mode == "bugfix":
        # A copy: the session edits adder.py, and the committed fixture must fail again next time.
        shutil.copytree(DEMOS / "workspace", workspace)
    prompt = SHOW_PROMPTS[mode]
    say(f"show: pi -p {prompt!r} in {workspace.relative_to(HERE)}")
    descriptor = get_adapter("pi")
    executor, binary = LocalExecutor().for_program(AdapterProgram(descriptor))
    files = {
        path.relative_to(INSTALL_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(INSTALL_ROOT.rglob("*"))
        if path.is_file() and path.name != SNAPSHOT_FILE
    }
    try:
        outcome, trajectory = launch_pi(
            descriptor, binary, executor, files, prompt, {}, root=root, timeout=SHOW_TIMEOUT_S
        )
        exit_code = outcome.exit_code
    except ProgramTimeoutError:
        exit_code, trajectory = None, []
    calls = [f"{call['tool']}({call.get('arguments', call.get('error', ''))[:60]})" for call in tool_calls(trajectory)]
    answer = (final_assistant_text(trajectory) or "").strip()
    say(f"show: tool calls in order: {' -> '.join(calls) or 'none'}")
    say(f"show: final answer: {answer.splitlines()[-1][:160] if answer else '(none)'}")
    return {"prompt": prompt, "exit": exit_code, "tool_calls": calls, "answer": answer}


# -- the modes ------------------------------------------------------------------------------------------------


def write_record(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    say(f"record: {path.relative_to(HERE)}")


def print_table(headers, rows):
    """A markdown table, so a row can go into the README as it is."""
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in rows:
        print("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")


def totals_of(results):
    """The measurement's counts: filed, answered (the job made a harness), served, and waiting for a person."""
    return {
        "filed": sum(1 for r in results if r["filed"]),
        "answered": sum(1 for r in results if r["result"] in ("served", "waits", "unhealthy")),
        "served": sum(1 for r in results if r["result"] == "served"),
        "waiting": sum(1 for r in results if r["result"] == "waits"),
    }


def demo(mode):
    text = request_text(mode)
    client = service_client()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = WORK / f"{mode}-{stamp}"
    run_dir.mkdir(parents=True)
    record_path = WORK / f"{mode}-{stamp}.json"
    record = {"mode": mode, "model": MODEL, "scenario": SCENARIO, "request": text, "started_at": time.time()}
    installed_before = installed_artifact()
    say(f"installed before the ask: artifact {installed_before}")
    started = time.monotonic()
    before = newest_round(client)
    report = record["report"] = ask(text)
    end = wait_for_end(client, report, before, started + REQUEST_TIMEOUT_S)
    rows = record["rows"] = catalog_rows(client)
    if end is None:
        write_record(record_path, record)
        raise SystemExit(f"the request did not end within {REQUEST_TIMEOUT_S:.0f} s; check work/reef.log")
    record["request_id"] = end["request_id"]
    row = (request_row(rows, end["request_id"]) if end["request_id"] else None) or {}
    metrics = row.get("metrics") or {}
    say(f"result: {end['result']}; model calls {metrics.get('model_seconds', '-')} s")
    say(f"changes: {'; '.join(changes_of(metrics)) or 'none'}")
    activated = None
    if end["result"] == "waits":
        activated = row["artifact_id"]
        activate(client, end["request_id"], activated, run_dir)
    requires = harness_manifest(client).get("requires") or []
    result = {
        "request": text,
        "result": end["result"],
        "reason": end["reason"],
        "parts": ", ".join(parts_of(metrics)) or "-",
        "activated": activated or "-",
        "requires": requires_of(requires),
        "model_seconds": metrics.get("model_seconds", "-"),
    }
    if end["result"] == "served" or activated:
        installed = install()
        if installed is None:
            record["result"] = {**result, "installed": "-", "setup": "unmet requires"}
            write_record(record_path, record)
            raise SystemExit(2)
    else:
        say(f"the active selection did not change: artifact {installed_before} stays installed")
        installed = installed_before
    # From the request to the end of the install, or to the result when nothing new installed.
    seconds = round(time.monotonic() - started, 1)
    shown = show(mode, run_dir)
    result.update(
        {
            "installed": installed,
            "show_tool_calls": " -> ".join(shown["tool_calls"]) or "none",
            "ask_to_install_s": seconds,
        }
    )
    record["result"] = result
    record["show"] = shown
    write_record(record_path, record)
    print()
    print_table(("Field", "Value"), list(result.items()))


def measure(n):
    texts = MEASURE_REQUESTS[: max(n, 0)]
    if n > len(MEASURE_REQUESTS):
        say(f"the fixed list holds {len(MEASURE_REQUESTS)} requests; sending them all")
    client = service_client()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    record_path = WORK / f"measure-{stamp}.json"
    record = {"mode": "measure", "model": MODEL, "scenario": SCENARIO, "started_at": time.time(), "results": []}
    results = record["results"]
    for index, text in enumerate(texts, start=1):
        say(f"request {index} of {len(texts)}: {text!r}")
        started = time.monotonic()
        before = newest_round(client)
        try:
            report = ask(text)
        except SystemExit as exc:
            results.append({"request": text, "filed": False, "result": "refused", "reason": str(exc)})
            continue
        end = wait_for_end(client, report, before, started + REQUEST_TIMEOUT_S)
        seconds = round(time.monotonic() - started, 1)
        end = end or {"result": "no end", "reason": "the time is over", "request_id": None}
        row = request_row(catalog_rows(client), end["request_id"]) if end["request_id"] else None
        results.append(
            {
                "request": text,
                "report": report,
                "filed": True,
                "parts": ", ".join(parts_of((row or {}).get("metrics") or {})) or "-",
                "seconds": seconds,
                "row": row,
                **end,
            }
        )
        say(f"result: {end['result']}; {seconds} s")
        # The record after every request, so a run stopped midway still leaves its rows.
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    totals = totals_of(results)
    record["totals"] = totals
    write_record(record_path, record)
    print()
    print_table(
        ("Request", "Parts proposed", "Result", "Seconds"),
        [(r["request"], r.get("parts", "-"), r["result"], r.get("seconds", "-")) for r in results],
    )
    print()
    print_table(("Filed", "Answered", "Served", "Waiting"), [tuple(totals.values())])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Reefine on pi: the two demos and the measurement; start it through ./run.sh",
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("install", help="install the active selection into work/harness (run.sh does this first)")
    modes.add_parser("bugfix", help="the bug fix flow demo: demos/bugfix.md")
    modes.add_parser("research", help="the research loop demo: demos/research.md")
    measured = modes.add_parser("measure", help="send the fixed request list and count how each one ended")
    measured.add_argument("--n", type=int, default=10, help="how many of the fixed requests to send (default 10)")
    args = parser.parse_args(argv)
    if args.mode == "install":
        if install() is None:
            raise SystemExit(2)
    elif args.mode == "measure":
        measure(args.n)
    else:
        demo(args.mode)


if __name__ == "__main__":
    main()
