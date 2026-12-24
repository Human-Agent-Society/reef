# ReasoningBank

ReasoningBank builds a memory of strategies and lessons that the agent distills from its own runs, without ground
truth. Each memory item is an Agent Skill, and the agent opens the skills whose description fits its task. The method
follows [ReasoningBank](https://arxiv.org/abs/2509.25140) (Ouyang et al.). It is a recipe directory, `recipe/`, whose
script runs the method in rounds. Reef's earlier built-in method `reasoning_bank` is gone
([Move from the built-in method](#move-from-the-built-in-method)).

- **You will:** serve pi clients whose published harness gains a `skills/rb-*` skill for each lesson that Reef learns
  from their runs.
- **You need:**
  - a Reef checkout (`recipes/` is not in the wheel), an OpenAI-compatible model endpoint, and Docker on the host of
    Reef for the rounds, no GPU;
  - the pi harness on each client's host. The recipe runs no task, so Reef installs no pi.

## Run the example

The deployment file, [`serve.yaml`](examples/serve.yaml), puts a pi harness in front of the model endpoint
`http://127.0.0.1:8000` (`inference.upstream-url`). Its `reef.recipe-sources` and `reef.recipe-api-url` run recipe
directories. From the repository root:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
reef serve -c recipes/reasoning_bank/examples/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

The two flags are for Linux ([Run the example](../minimal/README.md#run-the-example) of `minimal`): with Docker
Desktop, leave them out. With them, other machines may reach Reef, so the first lines make a random token, in a file
that only you can read.

In another terminal, start the recipe directory on the scenario of the clients, which mounts no recipe file:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run reasoning-bank recipes/reasoning_bank/recipe --model qwen3-8b
```

Connect pi clients to the scenario as [Connect an agent](../../docs/user-guide/connect-an-agent.rst#a-coding-agent) describes.
With the default config, they send no report. Each round:

1. Reads the records after the last ones that it read, until `job_samples` finished runs wait. With fewer, the next
   round opens when more records came.
2. Labels each run a success or a failure, by its score or with the judge, and writes memory items from it with the
   extractor. The model that the scenario serves does both, and Reef keeps no record of these calls.
3. Leaves out an item with a credential or an instruction override, and adds the others to the bank.
4. Imports the serving harness with the bank as its `skills/rb-*` skills, and proposes it. The recipe has no tests, so
   the proposal serves. It replaces only the harness that served when the round's attempt opened: any other harness that
   is active at the end stays. A proposal that is active at the end already, since a person activated it, counts as
   served.

`reef recipe status reasoning-bank` shows the runs, and `reef recipe stop reasoning-bank RUN_ID` stops one.

## What it trains

The harness: one Agent Skill `skills/rb-<slug>/SKILL.md` for each memory item. The bank of items is in the state of the
run.

1. The script reads the recorded model calls. A call that ends with a final reply is a run; a call that ends with a tool
   call is the middle of a run.
2. A round learns from `job_samples` runs, one by default.
3. A run's score sets its outcome, success or failure. A judge model labels a run without a score.
4. An extractor model writes memory items from the run: strategies from a success, lessons from a failure.

Retrieval is no Reef code. The harness lists each skill's description, and the agent opens the skills that fit its
task, so the description is the retrieval key.

### The report

With `runs: finished`, the default, the recipe reads no report. With `runs: reported`, it learns only from the runs that
a client reports with `POST /reef/report` and the header `x-reef-scenario`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `references` | list of strings | yes | The receipt of the last model call of each conversation of the run. A run with a call of an earlier run teaches nothing |
| `score` | number | yes | At least `success_score` is a success, a lower score a failure |
| `feedback` | string or object | no | What a person or a check says about the run. The extractor reads it |

```json
{"references": ["<receipt>"], "score": 1.0}
```

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole route.

## When to use it

- To learn from live agent sessions, scored or not, on any adapter whose tree has skills: every built-in adapter
  except python.
- When the lessons are many and each fits a situation that the agent can recognise from a description.

To keep the lessons in one file that every session reads, with helpful and harmful counts, use
[ACE](../ace/README.md). To improve harness text on fixed tasks with a scorer, use [GEPA](../gepa/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` merges into it):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `runs` | string | `finished` | `finished`: each recorded call that ends a run, without a score. `reported`: each run that a client [reported](#the-report) with a score |
| `job_samples` | integer | 1 | The runs of one round, 1 to 1000 |
| `max_traces_per_step` | integer | 0 | The most runs that one round learns from; 0 sets no limit |
| `judge_model` | string | `active` | The model that labels a run without a score: `active`, the model that the scenario serves, or a [name of `inference.models`](#a-model-outside-reef) |
| `extract_model` | string | `active` | The model that writes the memory items: `active`, or a name of `inference.models` |
| `model_timeout_s` | number | 600 | The seconds of one call, at most 750, so that the two calls of a run end before Reef stops the round. The `timeout-s` of an entry of `inference.models`, 600 by default, also ends a call |
| `success_score` | number | 1.0 | A run with at least this score is a success, and one with a lower score a failure |
| `max_items_per_trace` | integer | 3 | The most items that one run adds, at least 1 |
| `max_items` | integer | 50 | The most items that the bank keeps; the oldest leave first. 0 sets no limit |

- **`job_samples` and the rounds.** Each round starts a container, so a larger number learns from more runs in each round.
  With `reported`, a round opens once enough reports came. With `finished`, Reef counts each model call, also one in the
  middle of a run: a round opens once as many calls came as runs are missing, and it may find no run that ended.
- **The size of the bank.** The bank also holds at most 500 KB of items as JSON: the oldest items past that leave, and the
  notes name them.

Deployment file ([`serve.yaml`](examples/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):
`harness.adapter`, and `reef.recipe-sources` and `reef.recipe-api-url`, which run recipe directories.
`inference.models` names models outside Reef.

### A model outside Reef

To use a model outside Reef, give it a name under `inference.models` in the
[deployment file](../../docs/reference/configuration.rst). Its `api` is `openai`
(the default), `responses` or `anthropic`. The recipe always sends Chat Completions to Reef, which converts the call.
A name starts with a letter or a digit, has only
letters, digits, `_` and `-`, and is not `active` or `served`. A deployment with `reef.routing-manifest` serves none of
these models. For example:

```yaml
inference:
  models:
    strong:
      url: https://api.example.com   # without /v1
      model: big
      api-key-env: STRONG_API_KEY
```

Set the key's variable in the environment of `reef serve`. Reef adds the address and the key to each call, so the recipe
directory needs no change. The rounds of every scenario of the deployment can call the model. An `http://` address sends
the key and the prompts unencrypted: use one only in a network that you trust. Then name the model, for
example with `--config`:

```json
{"extract_model": "strong"}
```

## Results

No measured results.

## Differences from the paper

- Retrieval: the paper puts the most similar items, by embedding, into the system prompt. Here the agent chooses from
  the skill list.
- Labels: only a run without a score goes to the judge.
- Consolidation: an item whose title gives the slug of a bank item replaces it, and the bank keeps at most
  `max_items`.
- Screening: an item with a credential or an instruction override stays out of the bank.
- The prompts are Reef's own, ask for JSON, and set no sampling temperature.
- Memory-aware test-time scaling (MaTTS) is not part of the method.

## How a run goes on

- **The bank belongs to the harness that serves it.** When a person goes back to an earlier harness, or a new run
  starts, the next round goes on from the skills of the harness that serves then.
- When the round that ends a job keeps a person's harness, the items of the job do not enter the bank. A job that is not
  finished keeps its items, and goes on from the bank of the harness that serves then.
- A new run also learns again from the runs that the scenario still keeps.
- A model that is busy or starts delays the round by five minutes, and the next round goes on with the runs that it did
  not learn from. After 12 rounds in a row without an answer, the job goes on without the run, and the round's notes say
  so.
- A run is left out at once when a model refuses it, or when a reply is empty or not the asked JSON.
- A model that Reef does not know by its name, or a key that is refused, fails the round, with the reason.
- Each round takes as long as its calls, up to `model_timeout_s` (600 seconds) for each. A job that takes longer than
  half an hour goes on in the next round.
- When a change of a skill waits for a person's review (`review_kinds: [skill]`), Reef refuses each proposal, since a
  round cannot ask for a review.

## Move from the built-in method

Reef's built-in harness method `reasoning_bank` is gone. A scenario whose recipe file names it does not load after
the upgrade: each request to the scenario returns 400 with `unknown evolution.method 'reasoning_bank'`. The other
scenarios of the deployment are not affected. A training request with the objective `reasoning_bank`, and a job of the
method that waited for the upgrade, fail with the same error.

1. Unmount the recipe from each such scenario, before or after the upgrade. The scenario keeps its records and its
   artifacts, and serves the same harness:

   ```bash
   export REEF_URL=http://127.0.0.1:8900    # the address of the deployment
   export REEF_TOKEN=reef-local             # its token
   curl -sS -f -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": null}' "$REEF_URL/reef/scenarios/SCENARIO/update"
   ```

2. Give the deployment file a token, `reef.recipe-sources` and `reef.recipe-api-url`, as in
   [`serve.yaml`](examples/serve.yaml), and Docker on the host of Reef. Keep its `harness` section.
3. Move the settings to `config` of the recipe directory, and start it on the same scenario:

   | Recipe file and deployment file | Recipe directory |
   |---|---|
   | `evolution.method.config.success_score`, `max_items_per_trace`, `max_items`, `max_traces_per_step` | the same names, with the same defaults |
   | `evolution.method.config.judge_model`, `extract_model`, and their `harness.models` entries | `judge_model`, `extract_model`, the same entries under `inference.models` of the deployment file, with names that are valid there, and `model_timeout_s` |
   | `recipe.jobs.job-samples` | `job_samples` |
   | `pipeline.samples.module: reef.plugins.samples:FinishedRunSamples` | `runs: finished`, the default |
   | the default samples class, `ReportSamples` | `runs: reported` |
   | `evolution.evaluation` with the policy `compare` or `floor` | no setting: each new bank serves |
   | `evolution.max_model_calls_per_step` | no setting: a round makes at most two calls for each run |

The first round takes the `skills/rb-*` skills of the served harness as its bank, in the order of their names. An item
that the built-in method kept in its state, but did not serve, is lost. The run reads the records that the scenario still
keeps, so it learns again from the runs that the built-in method learned from.

## Files

```text
reasoning_bank/
  README.md              this page
  recipe/recipe.yml      the manifest of the recipe directory, with its config
  recipe/environment/    the image of the rounds
  recipe/src/run.py      one round: read runs, learn from them, import the harness and propose it
  recipe/src/runs.py     which records are runs, and what the models read of one
  recipe/src/algorithm.py  label, extract, screen and consolidate
  recipe/src/bank.py     the memory item and its skill
  recipe/src/models.py   the calls to the models
  recipe/src/prompts/    the judge's and the extractor's prompts
  examples/serve.yaml    an online deployment on pi, without ground truth
```

The tests are in [`tests/recipes/reasoning_bank/`](../../tests/recipes/reasoning_bank/).
