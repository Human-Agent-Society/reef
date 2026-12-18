# ReasoningBank

ReasoningBank builds a memory of strategies and lessons that the agent distills from its own runs, without ground
truth. Each memory item is an Agent Skill, and the agent opens the skills whose description fits its task. The method
follows [ReasoningBank](https://arxiv.org/abs/2509.25140) (Ouyang et al.). The method is Reef's built-in harness
method `reasoning_bank`; this directory holds its example.

- **You will:** serve pi clients whose published harness gains a `skills/rb-*` skill for each lesson that Reef learns
  from their runs.
- **You need:**
  - a Reef checkout for the example's files (`recipes/` is not in the wheel) and an OpenAI-compatible model
    endpoint, no GPU;
  - the pi harness on each client's host. The example runs no task, so Reef installs no pi: it installs its pinned pi
    only for the task runs of a recipe that sets `evolution.evaluation.scorer`.

## Run the example

The example serves `qwen3-8b` (the recipe file's `model`) from `http://127.0.0.1:8000` (the deployment file's
`inference.upstream-url`); edit both for another model. From the repository root:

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

The example's [`recipe.yaml`](examples/recipe.yaml) names the class that each Reef service runs,
[`algorithm.py`](../../reef/train/harness_backend/methods/reasoning_bank/algorithm.py) describes the job, and [`memory.py`](../../reef/train/harness_backend/methods/reasoning_bank/memory.py) the item format.

## When to use it

- To learn from live agent sessions, scored or not, on any adapter whose tree has skills: every built-in adapter
  except python.
- When the lessons are many and each fits a situation that the agent can recognise from a description.

To keep the lessons in one file that every session reads, with helpful and harmful counts, use
[ACE](../ace/README.md). To improve harness text on fixed tasks with a scorer, use [GEPA](../gepa/README.md).

## Configuration

The [settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/recipe.yaml),
[mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.implementation`: `reef.control.interfaces:HarnessEvolutionRecipe`, Reef's harness recipe.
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
- `pipeline.samples.module`: `reef.samples.interfaces:FinishedRunSamples` in the example: one sample of each recorded model
  call that ends a run. Set it to `reef.samples.interfaces:ReportSamples` when clients report a score for each run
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
  examples/serve.yaml    an online deployment on pi, without ground truth
  examples/recipe.yaml   its recipe file, which the clients' scenario mounts: the method, the samples, the policy
```

The method is in [`reef/train/harness_backend/methods/reasoning_bank/`](../../reef/train/harness_backend/methods/reasoning_bank/), and its samples class,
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
and the example's in [`tests/recipes/reasoning_bank/`](../../tests/recipes/reasoning_bank/).
