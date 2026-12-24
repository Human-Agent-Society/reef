# Reefine example: refine a pi harness from plain-language requests

This example asks [Reefine](../README.md), a beta recipe, for a harness change over HTTP. You follow the request on
its page, read and activate the new snapshot, and pull the result. Scripted demos then run the same path
end to end and run a pi session on the new tree.

- **You will:** turn one plain-language request into a reviewed, served pi harness change.
- **You need:**
  - the repository environment of the [development guide](../../../../docs/contributing/development.rst). The
    `python3` on your PATH must import `reef` and `reef_client`;
  - Docker, for the rounds of the recipe and the health task;
  - Node.js, npm, `rg` and `fd` for pi;
  - a model endpoint that supports tool calls, and port `8901` free.
- **Time:** several minutes per request on a local model.

## 1. Start Reef

In a terminal at the repository root:

```bash
source .venv/bin/activate
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
reef serve -c recipes/beta/reefine/examples/configs/serve.yaml \
  --inference.upstream-url http://127.0.0.1:11434 \
  --inference.upstream-api-key dummy
```

This uses a local Ollama endpoint; change the endpoint and key for your provider. On Linux, add the flags of
[Run the example](../README.md#run-the-example). Leave the service running throughout the example.

- It listens on `127.0.0.1:8901` and stores state under `~/.reef/reefine/`, outside the checkout.
- At the first request it installs the pinned pi under `~/.local/share/reef-harness/pi`.

## 2. Start the recipe

Open another terminal at the repository root. Run the recipe directory on a scenario, which keeps this harness's
snapshots and requests together. `--model` names the model that the new scenario serves:

```bash
source .venv/bin/activate
export REEF_TOKEN=$(cat ~/.reef-token) REEF_URL=http://127.0.0.1:8901
reef recipe run reefine-example recipes/beta/reefine/recipe --model gemma4:26b
```

The command prints the run. Note its `run_id`. The first harness tree of a new scenario is empty, and
`GET /reef/harness` answers 404 until a change serves.

## 3. Ask for a change

Send the request as a report:

```bash
curl -fsS -H "Authorization: Bearer $REEF_TOKEN" \
  -H 'x-reef-scenario: reefine-example' -H 'Content-Type: application/json' \
  -d '{"feedback": "When I ask you to fix a bug, reproduce it with a failing test before editing the code."}' \
  "$REEF_URL/reef/report"
```

Note the `agent_record_id` of the answer. The next round files a training job for the request. The job's ID is
`recipe:round:<run_id>:request-<agent_record_id>`, and in a path each `:` is `%3A`:

```bash
curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'x-reef-scenario: reefine-example' \
  "$REEF_URL/reef/harness/requests/recipe%3Around%3A<run_id>%3Arequest-<agent_record_id>/progress"
```

The answer names the state of the job (queued, proposing, running) and lists what the method does. It is 404 until the
round filed the job: the first round also builds its image. Local models can take several minutes per request.

Other requests work the same way, for example a research workflow. These are example requests, not built-in Reefine
modes:

```text
When I ask a research question, search for relevant papers, download and read them, then answer with citations.
```

## 4. Review and activate the result

When the job ended, a round runs the health task with the new snapshot. Then the `decision.reason` of a round says how
the request ended:

```bash
reef recipe status reefine-example "<run_id>"
```

Save the page of the request, and open it in a browser. It shows the files that the change wrote, the review, the
design and its How to use section:

```bash
curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'x-reef-scenario: reefine-example' -o request.html \
  "$REEF_URL/reef/harness/requests/recipe%3Around%3A<run_id>%3Arequest-<agent_record_id>/page"
```

The health task checks only that the harness can run `echo reef-ok` and write its output. Passing it does not prove
that your requested behavior works: read the design and the review. A request without a new snapshot, or with one that
fails the health task, leaves the active selection unchanged.

Every new snapshot waits for you. Whoever can send a report to the scenario can ask for a change, and the snapshot that
serves reaches all its clients. Inspect the files and the declared requirements on the page before you serve it, above
all an extension, which runs in pi's process with your privileges. Then activate it: set `served` to the artifact ID that
the reason names, with weight 100. This needs the service token:

```bash
curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
  -d '{"served": {"<artifact_id>": 100}}' \
  "$REEF_URL/reef/scenarios/reefine-example/update"
```

When you trust everyone who can send a report to the scenario, `--config '{"review_parts": ["extension"]}'` of
`reef recipe run` lets a snapshot that changes no extension serve by itself
([Who can change the harness](../README.md#who-can-change-the-harness)).

Put no credential in a request: Reef refuses to train on it, but its report stays stored
([The request](../README.md#the-request)).

## 5. Pull the result

```bash
curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'x-reef-scenario: reefine-example' "$REEF_URL/reef/harness"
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

./run.sh bugfix
./run.sh research
./run.sh measure --n 10
```

The modes:

- `bugfix` asks for the test-and-fix flow with a second agent's review.
- `research` asks for the paper-reading workflow.
- `measure` sends up to 12 fixed skill and rule requests, one at a time. It counts the requests that Reef accepted, that
  made a new harness, that serve, and that wait for a person. It does not install those updates or run a session after
  each request.

The exact demo requests are in [demos/bugfix.md](demos/bugfix.md) and [demos/research.md](demos/research.md). A demo
runs these steps in `run.py`:

1. Ask: it sends the request to `POST /reef/report` and prints the ID of the report.
2. Wait: it prints the reason of each new round until its request ended.
3. Activate: when the snapshot waits for a person, it saves the page of the request beside the run, then activates the
   snapshot.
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
  agent, and stores state under `work/`.
- [configs/config-demo.json](configs/config-demo.json) narrows `review_parts` to `extension` for the demos, because only
  the script sends reports there. So the bug-fix change serves by itself, and a change of an extension waits.
- [configs/serve.yaml](configs/serve.yaml), the deployment file of steps 1-5, runs the agent where the host can
  isolate it.
- `run.sh` starts the [recipe directory](../recipe/) on the demo's scenario, or goes on with the run of an earlier
  start. It makes a random service token in `work/token` unless `REEF_TOKEN` is set. On Linux it lets Reef listen on
  every address, so that the containers reach it. `REEFINE_BRIDGE` replaces the address of Docker's bridge,
  `172.17.0.1`.
- The script sets model call limits of 900 seconds and 16,384 tokens by default.
- Each run saves `work/<mode>-<timestamp>.json`. A demo's session and saved request page are under
  `work/<mode>-<timestamp>/`; service logs are in `work/reef.log`.
- Runs reuse `work/deployment/`. Move `work/` aside before a run to start fresh, for example with another model or a
  changed recipe directory.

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
