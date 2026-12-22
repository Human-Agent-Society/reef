# ReasoningBank

ReasoningBank builds a memory of strategies and lessons that the agent distills from its own runs, without ground
truth. Each memory item is an Agent Skill, and the agent opens the skills whose description fits its task. The method
follows [ReasoningBank](https://arxiv.org/abs/2509.25140) (Ouyang et al.). The recipe
is a recipe directory, `recipe/`, whose rounds run the whole method. The same method is also Reef's built-in harness
method `reasoning_bank`, which the example mounts.

- **You will:** serve pi clients whose published harness gains a `skills/rb-*` skill for each lesson that Reef learns
  from their runs.
- **You need:**
  - a Reef checkout for the example's files (`recipes/` is not in the wheel) and an OpenAI-compatible model
    endpoint, no GPU;
  - the pi harness on each client's host. The example runs no task, so Reef installs no pi: it installs its pinned pi
    only for the task runs of a recipe that sets `evolution.evaluation.scorer`.

## Run the recipe directory

The deployment is the example's [`serve.yaml`](examples/serve.yaml), a pi harness in front of a model endpoint, with
the two keys that run recipe directories. It needs Docker on the host of Reef for the rounds:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: .reef/reasoning-bank/recipe-sources
  # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
  recipe-api-url: http://host.docker.internal:8900
```

A round's container calls Reef with a token of its round, so the deployment needs a service token (`REEF_TOKEN`). Start
the recipe directory on the scenario of the clients, which mounts no recipe file:

```bash
reef recipe run reasoning-bank recipes/reasoning_bank/recipe --model qwen3-8b
```

Connect pi clients to the scenario as [Evolve your harness](../../docs/user-guide/connect-an-agent.rst#a-coding-agent)
describes. Each round:

1. Reads the records after the last ones that it read, until `job_samples` finished runs wait. With fewer, the next
   round opens when more records came.
2. Labels each run a success or a failure, by its score or with the judge, and writes memory items from it with the
   extractor. The model that the scenario serves does both, and Reef keeps no record of these calls.
3. Leaves out an item with a credential or an instruction override, and adds the others to the bank.
4. Imports the serving harness with the bank as its `skills/rb-*` skills, and proposes it. The recipe has no tests, so
   the proposal serves. It replaces only the harness that served when the round's attempt opened: any other harness that
   is active at the end stays. A proposal that is active at the end already, since a person activated it, counts as
   served.

The bank belongs to the harness that serves it. When a person goes back to an earlier harness, or a new run starts, the
next round goes on from the skills of the harness that serves then. When the round that ends a job keeps the person's
harness, the items of the job do not enter the bank. A job that is not finished keeps its items, and goes on from the
bank of the harness that serves then. A new run also learns again from the runs that the scenario still keeps. A model
that is busy or starts delays the round by five minutes, and the next round goes on with the runs that it did not learn
from. After 12 rounds in a row without an answer, the job goes on without the run, and the round's notes say so. Each
round takes as long as its calls, up to `timeout_s` (600 seconds) for each. A run is left out at once when a model refuses
it, or when a reply is empty or not the asked JSON. A job that takes longer than half an hour goes on in the next round.
When a change of a skill waits for a person's review (`review_kinds: [skill]`), Reef refuses each proposal, since a round
cannot ask for a review.

On Linux, Docker does not know the name `host.docker.internal`: [Minimal recipe](../minimal/README.md#run-the-example)
says what to set.

`reef recipe status reasoning-bank` shows the runs, and `reef recipe stop reasoning-bank RUN_ID` stops one.

## Run the example

The example mounts the built-in method with a recipe file. It serves `qwen3-8b` (the recipe file's `model`) from
`http://127.0.0.1:8000` (the deployment file's `inference.upstream-url`); edit both for another model. From the
repository root:

```bash
reef serve -c recipes/reasoning_bank/examples/serve.yaml
```

In another terminal, mount the recipe file on the scenario of the clients, here `reasoning-bank`:

```bash
reef scenario mount reasoning-bank recipes/reasoning_bank/examples/recipe.yaml
```

Connect pi clients to that scenario as [Evolve your harness](../../docs/user-guide/connect-an-agent.rst#a-coding-agent)
describes. Reef records every model call, and each call that ends a run starts one job, so no client reports a score.
Each published snapshot carries the bank as `skills/rb-*`.

## What it trains

The harness: one Agent Skill `skills/rb-<slug>/SKILL.md` for each memory item. The bank of items is the method's
state.

1. The samples stage, `FinishedRunSamples`, reads the recorded model calls. A call that ends with a final reply is a
   run; a call that ends with a tool call is the middle of a run.
2. Each run is one sample, and each sample starts one job.
3. A run's score sets its outcome, success or failure. A judge model labels a run without a score.
4. An extractor model writes memory items from the run: strategies from a success, lessons from a failure.

Retrieval is no Reef code. The harness lists each skill's description, and the agent opens the skills that fit its
task, so the description is the retrieval key.

These are the services of the built-in method; a round of the recipe directory does the same work in one script. The
example's [`recipe.yaml`](examples/recipe.yaml) names the class that each Reef service runs,
[`algorithm.py`](../../reef/train/harness_backend/methods/reasoning_bank/algorithm.py) describes the job, and [`memory.py`](../../reef/train/harness_backend/methods/reasoning_bank/memory.py) the item format.

## When to use it

- To learn from live agent sessions, scored or not, on any adapter whose tree has skills: every built-in adapter
  except python.
- When the lessons are many and each fits a situation that the agent can recognise from a description.

To keep the lessons in one file that every session reads, with helpful and harmful counts, use
[ACE](../ace/README.md). To improve harness text on fixed tasks with a scorer, use [GEPA](../gepa/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `runs`: `finished`, each recorded call that ends a run, without a score, or `reported`, each run that a client reported
  with a score (`POST /reef/report`).
- `job_samples`: the runs of one round, 1 to 1000 (1). A larger number learns from more runs in each round. Each round
  starts a container. With `reported`, a round opens once enough reports came. With `finished`, Reef counts each model
  call, also one in the middle of a run: a round opens once as many calls came as runs are missing, and it may find no
  run that ended.
- `judge_model` and `extract_model`: `served`, or a name of `models`. `served_api` is the API of the served model:
  `openai`, `responses` or `anthropic`.
- `models`: models outside Reef, such as
  `{"strong": {"url": "https://api.example.com", "model": "big", "api_key_env": "STRONG_API_KEY"}}`. Copy the directory
  and add the host to `src.egress` and the key's name to `src.secrets` of its `recipe.yml`. `timeout_s` is the seconds of
  one call. Those of the judge and the extractor are at most 1500 together, so that both calls of a run end before Reef
  stops the round. An `http://` address sends the key and the prompts unencrypted: use one only in a network that you
  trust.
- `success_score`, `max_items_per_trace`, `max_items` and `max_traces_per_step`: as for the built-in method. The bank also
  holds at most 500 KB of items as JSON: the oldest items past that leave, and the notes name them.

The example mounts a recipe file. The [settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/recipe.yaml),
[mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.implementation`: `reef.plugins.recipe_host:HarnessEvolutionRecipe`, Reef's harness recipe.
- `recipe.config.evolution.method.module`: `reasoning_bank`, the built-in method.
- `recipe.config.evolution.method.config`: the fields of `ReasoningBankSettings` in
  [`algorithm.py`](../../reef/train/harness_backend/methods/reasoning_bank/algorithm.py):
  `judge_model`, `extract_model`, `success_score`, `max_items_per_trace`, `max_items` and `max_traces_per_step`.
- `recipe.config.evolution.max_model_calls_per_step`: unset in the example, which sets no limit. A job makes at most
  two calls for each run: one to the judge for a run without a score, and one to the extractor. A job past the limit
  fails.
- `recipe.config.evolution.evaluation.policy`: `none` in the example: every valid tree is kept. With `compare` or `floor`, the bank
  keeps every item that it learned, also from a rejected job, and each job proposes the whole bank again.
- `recipe.jobs.job-samples`: the runs of one job. The default is 1.
- `pipeline.samples.module`: `reef.plugins.samples:FinishedRunSamples` in the example: one sample of each recorded model
  call that ends a run. Set it to `reef.plugins.samples:ReportSamples` when clients report a score for each run
  (`POST /reef/report`); the score then sets the outcome of the run.

Deployment file ([`serve.yaml`](examples/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):

- `harness.models`: a stronger judge or extractor, named in `judge_model` or `extract_model`. The default is the
  served model, as in the paper.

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
  recipe/src/models.py   the served model, or one outside Reef
  recipe/src/prompts/    the judge's and the extractor's prompts, the same as the built-in method's
  examples/serve.yaml    an online deployment on pi, without ground truth
  examples/recipe.yaml   its recipe file, which the clients' scenario mounts: the method, the samples, the policy
```

The built-in method is in [`reef/train/harness_backend/methods/reasoning_bank/`](../../reef/train/harness_backend/methods/reasoning_bank/), and its samples class,
`FinishedRunSamples`, in [`reef/samples/traces.py`](../../reef/samples/traces.py):

```text
reasoning_bank/
  __init__.py            exports ReasoningBank and ReasoningBankSettings
  algorithm.py           ReasoningBank, the job step by step, and its settings
  memory.py              the memory item, the bank's file, and the skill of an item
  prompts/judge.md       the judge's prompt
  prompts/extract.md     the extractor's prompt
  prompts/success.md     what the extractor looks for in a success
  prompts/failure.md     what the extractor looks for in a failure
```

The method's tests are in
[`tests/train/harness_backend/methods/reasoning_bank/`](../../tests/train/harness_backend/methods/reasoning_bank/),
and those of the recipe directory and of the example in [`tests/recipes/reasoning_bank/`](../../tests/recipes/reasoning_bank/).
