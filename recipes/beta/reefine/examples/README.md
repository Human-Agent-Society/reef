# Reefine example: refine a pi harness from plain-language requests

This example asks [Reefine](../README.md), a beta recipe, for a harness change over HTTP. You follow the request on
its page, activate the new snapshot, and pull the result. Scripted demos then run the same path end to end and run a
pi session on the new tree.

- **You will:** turn one plain-language request into a reviewed, served pi harness change.
- **You need:**
  - the repository environment of the [development guide](../../../../docs/contributing/development.rst). The
    `python3` on your PATH must import `reef` and `reef_client`;
  - Node.js, npm, `rg` and `fd` for pi;
  - a model endpoint that supports tool calls, and port `8901` free.
- **Time:** several minutes per request on a local model.

## 1. Start Reef

Reefine is not part of the `reef-infra` wheel. Set `PYTHONPATH` to the checkout, as `run.sh` does, so that the
service imports Reef and the recipe from this checkout. In a terminal at the repository root:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
reef serve -c recipes/beta/reefine/examples/configs/serve.yaml \
  --inference.upstream-url http://127.0.0.1:11434 \
  --inference.upstream-api-key dummy
```

This uses a local Ollama endpoint; change the endpoint and key for your provider.
[configs/recipe.yaml](configs/recipe.yaml) names the model, `gemma4:26b` (its `model` key); change it there. Leave the
service running throughout the example.

- It listens on `127.0.0.1:8901` and stores state under `~/.reef/reefine/`, outside the checkout.
- At the first request it installs the pinned pi under `~/.local/share/reef-harness/pi`.
- It requires no token unless `REEF_TOKEN` is set. If you use a token, export it in both terminals and add
  `-H "Authorization: Bearer $REEF_TOKEN"` to each `curl` command below.

## 2. Create a scenario

Open another terminal at the repository root. Create a scenario with the recipe's settings,
[configs/recipe.yaml](configs/recipe.yaml). It keeps this harness's snapshots and requests together. Then read its first
snapshot:

```bash
reef scenario mount reefine-example recipes/beta/reefine/examples/configs/recipe.yaml \
  --url http://127.0.0.1:8901

curl -fsS -H 'x-reef-scenario: reefine-example' \
  http://127.0.0.1:8901/reef/harness
```

The first snapshot is the recipe's seed, one starter skill, rendered for pi. Note its `artifact_id`.

## 3. Ask for a change

Send the request, with the artifact ID from the previous step:

```bash
curl -fsS -H 'x-reef-scenario: reefine-example' -H 'Content-Type: application/json' \
  -d '{"text": "When I ask you to fix a bug, reproduce it with a failing test before editing the code.", "session": "example", "artifact_id": "<artifact_id>"}' \
  http://127.0.0.1:8901/reef/train
```

The answer carries the request's `agent_record_id` and its `page_path`. Open `http://127.0.0.1:8901` followed by the
`page_path` in a browser. While the step runs, the page names its state (queued, proposing, evaluating), lists what
the method does, and reloads every five seconds. Local models can take several minutes per request.

For a client without a browser, `GET /reef/harness/requests/<agent_record_id>/progress` gives the same state as JSON.

Other requests work the same way, for example a research workflow. These are example requests, not built-in Reefine
modes:

```text
When I ask a research question, search for relevant papers, download and read them, then answer with citations.
```

## 4. Review and activate the result

When the step settles, the page shows the result, the files the change wrote, the review, the design and its How to
use section, and the next action.

The default evaluation checks only that the harness can run `echo reef-ok` and return its output. Passing this health
task does not prove that your requested behavior works: read the design and the review. Rejected or skipped requests
leave the active selection unchanged.

A snapshot that changes an extension stays inactive, because an extension runs in pi's process with your privileges.
Inspect its files and declared requirements on the page before you serve it. Then activate it: set `served` to the
artifact id the page names, with weight 100:

```bash
curl -fsS -H 'Content-Type: application/json' \
  -d '{"served": {"<the artifact id the page names>": 100}}' \
  http://127.0.0.1:8901/reef/scenarios/reefine-example/update
```

## 5. Pull the result

```bash
curl -fsS -H 'x-reef-scenario: reefine-example' \
  http://127.0.0.1:8901/reef/harness
```

The answer holds:

- `files`: each path of the snapshot's pi package (`plugin/skills/<name>/SKILL.md` for a skill, `plugin/rules.md` for
  the rules, and so on) with its text;
- `requires`: what the snapshot needs on your machine, each item with a `prompt` that says what to provide.

The files carry no endpoint, key or model. A client writes them where pi reads them and binds pi's model to this Reef,
as [Use a published tree](../../../../docs/user-guide/connect-an-agent.rst#a-coding-agent) describes. Reef ships no
packaged pi client; the scripted demos below include one.

## Run the scripted demos

`run.sh` runs the whole path end to end. It starts a separate deployment, renders the served tree for pi, runs a fixed
request, saves results, and stops the service. Stop the manually started service first: both use port `8901`.

```bash
# From the repository root, with .venv activated:
cd recipes/beta/reefine/examples
uv pip install -e .
export REEF_UPSTREAM_URL=http://127.0.0.1:11434  # No /v1 suffix.
export REEFINE_MODEL=gemma4:26b
export REEF_UPSTREAM_API_KEY=dummy
export REEF_TOKEN=reef-local                  # Matches configs/serve-demo.yaml.

./run.sh bugfix
./run.sh research
./run.sh measure --n 10
```

The modes:

- `bugfix` asks for the test-and-fix flow with a second agent's review.
- `research` asks for the paper-reading workflow.
- `measure` submits up to 12 fixed skill and rule requests, one at a time. It reports accepted requests, proposed
  changes, evaluated candidates, health passes, published snapshots and inactive artifacts. It does not install those
  updates or run a session after each request.

The exact demo requests are in [demos/bugfix.md](demos/bugfix.md) and [demos/research.md](demos/research.md). A demo
runs these steps in `run.py`:

1. Ask: it sends the request to `POST /reef/train` and prints the request's page link.
2. Wait: it prints each new catalog row until the step for its request settles.
3. Activate: it saves an inactive artifact's step page beside the run, then activates the snapshot.
4. Install: it pulls the active selection's source tree (`GET /reef/harness?form=source`), checks each `requires` item
   on this machine, and renders the tree for pi with a model binding at this Reef into `work/harness`.
5. Show: it runs one headless `pi -p` session on the installed tree and prints the session's tool calls in order and
   its final answer.

> **Note:** The demos activate inactive extensions and run each requirement check without asking. They do not pause
> for the review of step 4 above.

An unset variable, a missing binary, or a check that does not exit 0 stops a demo with exit code `2`. If no change is
selected, the show session runs the previously installed tree.

In the bug-fix show session, check the tool calls: the agent should run a failing test before editing `adder.py`, then
fix the code and run the test again. A published snapshot alone does not establish that the request was followed. If
the behavior is incomplete, submit a more specific request.

### Demo files and output

- [configs/serve-demo.yaml](configs/serve-demo.yaml), the demo's deployment file, answers requests in text, with no
  agent, and stores state under `work/`. `run.sh` creates the demo's scenario with
  [configs/recipe-demo.yaml](configs/recipe-demo.yaml).
- [configs/serve.yaml](configs/serve.yaml), the deployment file of steps 1-5, runs the agent where the host can
  isolate it.
- Both scenarios use manual training and a health evaluation. The script sets model call limits of 900 seconds and
  16,384 tokens by default.
- Each run saves `work/<mode>-<timestamp>.json`. A demo's session and saved step pages are under
  `work/<mode>-<timestamp>/`; service logs are in `work/reef.log`.
- Runs reuse `work/deployment/`. Move `work/` aside before a run to start fresh.

## Historical results

Recorded runs from September 6–8, 2026 used `gemma4:26b` on a Mac mini M4
with 32 GB of memory. They used three arithmetic tasks and `selection: always`,
which published changes regardless of evaluation results.
They do not validate the current health task.

- Bug-fix sessions reproduced, fixed, and tested the bug, but did not obtain a second agent's review.
- Research sessions answered from memory or used a local search tool, but downloaded and read no paper.
- No recorded run produced an extension.

Four measurement runs on the code from PR #315 reported:

| Run | Filed | Answered | Evaluated | Won | Published | Median request time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 2 | 2 | 0 | 2 | — |
| 2 | 10 | 3 | 3 | 1 | 3 | 248.0 |
| 3 | 10 | 8 | 8 | 1 | 8 | 379.8 |
| 4 | 10 | 10 | 10 | 0 | 10 | 427.2 |

Here, `Won` means more arithmetic-task wins than losses. Run 1 stopped after
a driver error; its counts came from catalog rows, and its median was unavailable.
Parser and request-handling code changed between runs. Runs were not repeated,
so the table does not establish a success rate or a performance comparison.
