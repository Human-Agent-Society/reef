# Reefine

Reefine changes a coding harness from plain-language requests, such as "reproduce a bug with a failing test first".
Each request becomes a new harness tree with a design and a review that a person reads, and a person activates each
tree that changes an extension.

The recipe is beta: it stays in `recipes/beta/` until it has complete, reproducible results ([RFC
#938](https://github.com/Human-Agent-Society/reef/issues/938)). The method is Reef's built-in harness method
`reefine`; this directory holds the recipe, which is Reefine's control, and the example.

- **You will:** send a request over HTTP, read its result on the request's page, and serve the new tree.
- **You need:**
  - a Reef checkout, with `PYTHONPATH` set to it: the recipe is not in the `reef-infra` wheel, the method is;
  - Node.js, npm, `rg` and `fd` for pi. Reef installs its pinned pi at the first job when `harness.binary` is unset;
  - a model endpoint with tool calls: Chat Completions, Responses or Anthropic. No GPU;
  - to isolate the agent: `bwrap` and `pasta` (the `passt` package) for a non-root service with user namespaces, or
    Seatbelt on macOS, or a cloud sandbox (`reef-infra[e2b]` with `E2B_API_KEY`, or `reef-infra[modal]` with Modal's
    credentials). Without one, the served model answers in text;
  - optional: an OpenRouter key in `REEF_MULTIMODAL_API_KEY`, for image, speech, embedding and decision models.
- **Time:** several minutes per request on a local model.

## Run the example

From the repository root, start Reef:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
reef serve -c recipes/beta/reefine/examples/configs/serve.yaml \
  --inference.upstream-url http://127.0.0.1:11434 \
  --inference.upstream-api-key dummy
```

In another terminal, mount the recipe file on a new scenario and send a request:

```bash
reef scenario mount my-harness recipes/beta/reefine/examples/configs/recipe.yaml --url http://127.0.0.1:8901
curl -sS -H "x-reef-scenario: my-harness" -H "Content-Type: application/json" \
  -d '{"text": "when I ask you to fix a bug, reproduce it with a failing test first", "session": "me", "artifact_id": ""}' \
  http://127.0.0.1:8901/reef/train
```

The body holds what a person asks for ([the request](#the-request)). The reply's `page_path` is the request's page.
It shows the job's state, then the result with the design, how to use the change, and the review. A tree that changes an extension stays inactive until you set it as `served` with
`POST /reef/scenarios/my-harness/update`. The [example](examples/README.md) walks through these steps, and its
`run.sh` runs scripted demos.

## What it trains

The harness: skills, rules, agent commands and, on pi, extensions. Each request (`POST /reef/train`) starts one job.

- **On pi, where the host can isolate it:** a pi coding agent edits the job's tree, checks it, runs the changed
  harness in trials, and stops.
- **Otherwise:** the served model writes a design and the files, and a second call reviews them against the request,
  up to three answers.
- **A job without a request** learns one skill from its reports. The method reads each report as a failure.

### The request

`POST /reef/train`, with the header `x-reef-scenario`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `text` | string | yes | What the person asks for, 1 to 4000 characters |
| `session` | string | yes | Where the request comes from; it can be empty |
| `artifact_id` | string | yes | The version that the person used; it can be empty. The job starts from the current state in any case |

A request needs no report. The [route](../../../docs/reference/http-api-training.rst) has more fields.

### The evaluation

The evaluation runs a health task: it checks that the tree still works, not that the change does what was asked. The
job page shows the design and the review.

[`recipe.py`](recipe.py) names the class of each Reef service, and
[`algorithm.py`](../../../reef/train/harness_backend/methods/reefine/algorithm.py),
[`agent.py`](../../../reef/train/harness_backend/methods/reefine/agent.py) and [`answer.py`](../../../reef/train/harness_backend/methods/reefine/answer.py) describe the job.

## When to use it

- To turn a person's instructions into harness changes that the person reviews.
- On pi for extensions; on claude, codex, opencode, hermes, dsh and terminus for rules, skills, commands and config.

To improve a harness on fixed tasks with a scorer, use [GEPA](../../gepa/README.md) or
[Meta-Harness](../../meta_harness/README.md). To learn from sessions without requests, use
[ACE](../../ace/README.md) or [ReasoningBank](../../reasoning_bank/README.md).

## Configuration

The [settings reference](../../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`configs/recipe.yaml`](examples/configs/recipe.yaml),
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `recipe.implementation` | string | required | `recipes.beta.reefine.recipe:ReefineRecipe`, whose classes and defaults are in [`recipe.py`](recipe.py) |
| `recipe.config.training-mode` | string | `manual` | `manual` runs one job per request. `auto` also runs one job per report, which learns one skill from it. The method reads every report as a failure, so report failures only |
| `recipe.config.evolution.method.config.trial_timeout_s` | number | 300 | The seconds of each trial of the agent |
| `recipe.config.evolution.evaluation.tasks` | list of strings | required | The tasks of the evaluation; the example names the health task |
| `recipe.config.evolution.evaluation.policy` | string | `floor` | With your own `tasks` and a `scorer`, set `compare` to require a better score |
| `recipe.config.evolution.evaluation.scorer` | string | the health task's | The class that scores a task |
| `recipe.config.evolution.max_model_calls_per_step` | integer | 0 | The most model calls of one request; the agent makes one per turn. 0 sets no limit |
| `activation` | object | review of `extension` | By default, a person activates each tree that changes an `extension` file |

`reef.plugins.recipe_host:HarnessEvolutionRecipe` with `evolution.method: reefine` runs the method without the recipe's
classes and defaults.

Deployment file ([`configs/serve.yaml`](examples/configs/serve.yaml),
[the deployment file](../../../docs/reference/configuration.rst)):

- `harness.adapter`: `pi` in the example. Serve `claude` with `--inference.upstream-api anthropic` and `codex` with
  `responses`. `terminus` needs `pip install -e recipes/meta_harness/terminus`.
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

Two environment variables set the time and the reply tokens of each model call that the method makes itself:
`REEF_REEFINE_CALL_TIMEOUT_S` and `REEF_REEFINE_CALL_MAX_TOKENS`.

## Results

No measured results. The example's [historical runs](examples/README.md#historical-results) used an older evaluation.

## Files

```text
beta/reefine/
  __init__.py          exports ReefineRecipe and AnswerScorer
  recipe.py            ReefineRecipe: the class of each Reef service, and the defaults of the evolution section
  scorer.py            evaluation: AnswerScorer, the health task's scorer
  seed/                the first tree of a new scenario: one starter skill
  health/              the health task as a Harbor task directory, for terminus
  examples/            the example: configs, scripted demos, run.sh and run.py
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
