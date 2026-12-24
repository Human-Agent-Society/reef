# Reefine

Reefine changes a coding harness from plain-language requests, such as "reproduce a bug with a failing test first".
Each request becomes a new harness tree with a design and a review that a person can read. No tree serves until a
person activates it, unless the deployment [trusts every reporter](#who-can-change-the-harness).

The recipe is beta: it stays in `recipes/beta/` until it has complete, reproducible results ([RFC
#938](https://github.com/Human-Agent-Society/reef/issues/938)). It is a recipe directory, [`recipe/`](recipe/), whose
script runs in rounds. The jobs that it files run Reef's built-in harness method `reefine`.

- **You will:** send a request over HTTP, read its result on the request's page, and use the new tree.
- **You need:**
  - a Reef checkout: `recipes/` is not in the `reef-infra` wheel, the method is;
  - Docker on the host of Reef, for the rounds and the health task;
  - Node.js, npm, `rg` and `fd` for pi. Reef installs its pinned pi at the first job when `harness.binary` is unset;
  - a model endpoint with tool calls: Chat Completions, Responses or Anthropic. No GPU;
  - to isolate the agent: `bwrap` and `pasta` (the `passt` package) for a non-root service with user namespaces, or
    Seatbelt on macOS, or a cloud sandbox (`reef-infra[e2b]` with `E2B_API_KEY`, or `reef-infra[modal]` with Modal's
    credentials). Without one, the served model answers in text;
  - optional: an OpenRouter key in `REEF_MULTIMODAL_API_KEY`, for image, speech, embedding and decision models.
- **Time:** several minutes per request on a local model.

## Run the example

From the repository root, start Reef with a token:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
reef serve -c recipes/beta/reefine/examples/configs/serve.yaml \
  --inference.upstream-url http://127.0.0.1:11434 --inference.upstream-api-key dummy \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8901 --evaluation.agent-host 172.17.0.1
```

The last line is for Linux ([Run the example](../../minimal/README.md#run-the-example) of `minimal`): with Docker
Desktop, leave it out. With it, other machines may reach Reef, so the first lines make a random token, in a file that
only you can read.

In another terminal, run the recipe directory on a scenario, here `my-harness`, and send a request:

```bash
export REEF_TOKEN=$(cat ~/.reef-token) REEF_URL=http://127.0.0.1:8901
reef recipe run my-harness recipes/beta/reefine/recipe --model gemma4:26b
curl -sS -H "Authorization: Bearer $REEF_TOKEN" \
  -H "x-reef-scenario: my-harness" -H "Content-Type: application/json" \
  -d '{"feedback": "when I ask you to fix a bug, reproduce it with a failing test first"}' \
  "$REEF_URL/reef/report"
```

`reef recipe run` prints the `run_id`, and the answer of the request has its `agent_record_id`.
`reef recipe status my-harness RUN_ID` shows how each request went. [Read the result](#read-the-result) explains it,
the [example](examples/README.md) walks through each step, and its `run.sh` runs scripted demos.

## What it trains

The harness: skills, rules, agent commands and, on pi, extensions. The rounds answer one request after another, oldest
first. For each request:

1. A round files a training job of the method `reefine` with the text of the request. The job starts from the tree
   that serves.
   - **On pi, where the host can isolate it:** a pi coding agent edits the job's tree, checks it, runs the changed
     harness in trials, and stops.
   - **Otherwise:** the served model writes a design and the files, and a second call reviews them against the request,
     up to three answers.
2. When the job ended, a round runs the [health task](recipe/src/health/) with the new tree in a container. It checks that
   the harness still works, not that the change does what was asked: the design and the review say that.
3. When the health task passed, the new tree [waits for a person](#a-tree-that-waits-for-a-person), who reads it and
   serves it. With a narrower `review_parts`, a tree that changes no part of it serves by itself.

A job that fails, a job that changes nothing and a tree that fails the health task leave the version that serves as it
is, and the run goes on with the next request.

### The request

A request is a report: `POST /reef/report`, with the header `x-reef-scenario`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `feedback` | string | yes | What the harness should do differently, 1 to 4000 characters |
| `references` | list of strings | no | The receipts of model calls that show the problem. The method reads their conversations |

```json
{"feedback": "Run the tests before you say that a change is done.", "references": ["<receipt>"]}
```

While the recipe runs, each report of the scenario is a request, and Reef refuses a report without `feedback`.
[Report feedback](../../../docs/reference/http-api-records.rst#report-feedback) gives the whole route.

**Put no credential in a request.** Reef stores the text as a report before the recipe reads it. When the text holds
something that looks like a key, Reef refuses the training request, and the round's reason says so without the text. But
the report stays, and whoever can read the records of the scenario can read it. Then replace the key at its provider.

### Who can change the harness

A report needs less authority than a change of the harness. Whoever holds a client token of the scenario can send
one, and a new harness reaches every client of the scenario. So by default (`review_parts: all`) no request changes what
serves: a person with the service token reads the tree and activates it. A client token cannot do that.

When you trust everyone who can send a report to the scenario, name only the parts that a person must still read. Then
the other changes serve by themselves:

```bash
reef recipe run my-harness recipes/beta/reefine/recipe --model gemma4:26b --config '{"review_parts": ["extension"]}'
```

Each request also uses the deployment before a person reads its tree. It spends model calls, and it can lead the model
to write code that then runs:

- **The health task** runs the tree in a container of its own. The container holds no key of Reef or of the model. It
  reaches the model through a proxy, and it also reaches the internet and the services that the Docker host offers to
  containers.
- **The coding agent** and its trials run in the sandbox of `sandbox.harness-agent`, without a key, and reach the
  network. Do not set its provider to `none` when you do not trust every reporter: the code then runs as the user of
  Reef.

### Read the result

`reef recipe status my-harness RUN_ID` prints the newest 20 rounds. The `decision.reason` of a round says how a request
ended:

| The reason says | Meaning |
|---|---|
| `ARTIFACT waits for a person` | [Read it and activate it](#a-tree-that-waits-for-a-person), or leave it |
| `ARTIFACT passed the health task` | The tree changes no part of `review_parts`, and serves. When the reason goes on with `does not serve`, a person activated another tree meanwhile, and the request starts again |
| `a person serves ARTIFACT` | A person activated the tree before the request ended |
| `ARTIFACT does not serve, the health task failed` | The tree is kept, but do not activate it |
| `the job failed`, `no new version` | The job made no tree |
| `Reef refused the request` | The text did not pass a check, such as a text of more than 4000 characters |

The reason starts with the ID of the training request, `recipe:round:RUN_ID:request-REPORT_ID`. `REPORT_ID` is the
`agent_record_id` of your request, so you know the ID before the request ends. For a report that you gave an ID with
more than 90 characters, or with other characters than letters, digits, `.`, `_` and `-`, `sequence-N` with the
report's `sequence` replaces `request-REPORT_ID`. The `decision.feedback` of the same round gives a program the end as fields: `report`, `result`
(`waits`, `served`, `unhealthy`, `no version` or `refused`), `request_id` and `artifact`. A `served` tree serves when
the round's `decision.outcome` is `served` too.
`GET /reef/scenarios/my-harness/requests` lists these requests with their texts.

The page of a training request shows its state, then the design, the files, the review and how to use the change. In a
path, write each `:` of the ID as `%3A`:

```bash
curl -sS -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: my-harness" -o request.html \
  "$REEF_URL/reef/harness/requests/recipe%3Around%3A<run_id>%3Arequest-<agent_record_id>/page"
```

For a browser, the `page_path` of the job's row in `GET /reef/harness/artifacts` opens the page of the ended job without
a header. `/progress` in place of `/page` gives the state as JSON. Both answer 404 until a round filed the job. The page calls a
tree that failed the health task `inactive`, as one that waits for a person, so read the reason of the round too.

### A tree that waits for a person

A tree that adds, changes or removes a file of a part in `review_parts` does not serve by itself, and by default that is
every tree. Read the page of the request: a rule or a skill steers the agent of every client, and an extension runs in
the process of the harness with the client's privileges. Then set the artifact that the reason names as served, with the
service token:

```bash
curl -sS -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
  -d '{"served": {"<artifact_id>": 100}}' "$REEF_URL/reef/scenarios/my-harness/update"
```

A waiting tree does not stop the next requests, and they do not contain its change: each job starts from the tree that
serves. So activate a tree before you send the next request. When you activate it later, it replaces the changes that
served since. Then send those requests again.

When you activate a tree while a request is under way, the request starts again from that tree. Its request ID then
has `again-2-` before `request-`.

## When to use it

- To turn a person's instructions into harness changes that the person can review.
- On pi for extensions; on claude, codex, opencode, hermes and dsh for rules, skills, commands and config.

To improve a harness on fixed tasks with a scorer, use [GEPA](../../gepa/README.md) or
[Meta-Harness](../../meta_harness/README.md). To learn from sessions without requests, use
[ACE](../../ace/README.md) or [ReasoningBank](../../reasoning_bank/README.md).

## Configuration

`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by key:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `trial_timeout_s` | number | 300 | The seconds of each trial of the agent |
| `review_parts` | `all` or list of strings | `all` | A person activates each tree that changes a file of these parts of the adapter. `all` is every part. Name fewer only when you [trust every reporter](#who-can-change-the-harness). The parts that Reef always reviews need no entry. `[]` lets a tree with a new extension serve by itself |
| `first_request_age_s` | number | 300 | The first round of a run leaves out older requests, so that a new run does not answer the requests of an earlier one again |

Deployment file ([`configs/serve.yaml`](examples/configs/serve.yaml),
[the deployment file](../../../docs/reference/configuration.rst)):

- `reef.recipe-sources` and `reef.recipe-api-url` run recipe directories, and need a token in `reef.tokens`.
- `harness.adapter`: `pi` in the example. Serve `claude` with `--inference.upstream-api anthropic` and `codex` with
  `responses`. The health task needs an adapter that runs in a task's container: `native` and `terminus` do not.
  [`harness_facts/`](../../../reef/train/harness_backend/methods/reefine/harness_facts/) holds what the prompts say
  about each adapter other than pi.
- `harness.agent`: the `timeout_s` (1800 s) of the agent, as
  [`agent_settings`](../../../reef/train/harness_backend/agent/settings.py) reads it. `null` answers in text, as
  [`configs/serve-demo.yaml`](examples/configs/serve-demo.yaml) does.
- `harness.multimodal`: the gateway for images, speech, embeddings and decisions that the agent's trials reach. The
  operator sets it once for the deployment, and
  [the multimodal gateway](../../../docs/reference/configuration-harness.rst#the-multimodal-gateway) describes its
  keys. The example names OpenRouter with the key of `REEF_MULTIMODAL_API_KEY`.
- `sandbox.harness-agent.provider`: where the agent runs. Unset, it runs in the host's sandbox where the host has one.
- `harness.state_dir`: with `sandbox.harness-agent.provider: none`, keep it outside every directory with an `AGENTS.md`
  or `CLAUDE.md` above it, because pi reads them.

Two environment variables of `reef serve` set the time and the reply tokens of each model call that the method makes
itself: `REEF_REEFINE_CALL_TIMEOUT_S` and `REEF_REEFINE_CALL_MAX_TOKENS`.

## Results

No measured results. The example's [historical runs](examples/README.md#historical-results) used an older evaluation.

## Files

```text
beta/reefine/
  recipe/                the recipe directory that reef recipe run uploads
    recipe.yml           the manifest: the scripts, the config and what the scripts may do
    report.schema.json   the fields of a request
    environment/         the image of each round
    src/run.py           the script of each round
    src/health/          the health task, a Harbor task directory
    tests/run.py         serves what src/run.py proposed, and keeps its reason
  examples/              the example: deployment files, scripted demos, run.sh and run.py
```

The method is in [`reef/train/harness_backend/methods/reefine/`](../../../reef/train/harness_backend/methods/reefine/):

```text
reefine/
  __init__.py          exports ReefineMethod
  algorithm.py         ReefineMethod answers a request, or learns one skill from the job's traces
  answer.py            the text answer: the design, the files, the review and the retries
  prompts/             the text answer's and the agent's prompt templates, and their words per harness
  agent.py             the agent answer: pi edits, checks and tries the job's tree
  agent_gateway.py     the loopback gateway through which the agent and its trials reach models
  agent_rules.md       the agent's instructions
  agent_tools.ts       the agent's tools: harness_check, harness_trial and harness_progress
  trial.py             the check of a scripted trial
  trial_driver.mjs     the scripted trial runner on the pi SDK
  pi_extension_api.md  the summary of pi's extension API that the agent reads
  harness_facts/       the facts of each adapter other than pi (<adapter>.yaml)
```

The method's tests are in
[`tests/train/harness_backend/methods/reefine/`](../../../tests/train/harness_backend/methods/reefine/), and the
recipe's and the example's in [`tests/recipes/reefine/`](../../../tests/recipes/reefine/).
