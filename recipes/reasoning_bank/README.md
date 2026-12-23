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
export REEF_TOKEN=reef-local
reef serve -c recipes/reasoning_bank/examples/serve.yaml
```

In another terminal, start the recipe directory on the scenario of the clients, which mounts no recipe file:

```bash
export REEF_TOKEN=reef-local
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
- `success_score` (1.0): a run with at least this score is a success, and one with a lower score a failure.
- `max_items_per_trace` (3): the most items that one run adds.
- `max_traces_per_step`: the most runs that one round learns from (0, no limit).
- `max_items` (50): the most items that the bank keeps; 0 sets no limit. The oldest items leave first. The bank also holds
  at most 500 KB of items as JSON: the oldest items past that leave, and the notes name them.

Deployment file ([`serve.yaml`](examples/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):
`harness.adapter`, and `reef.recipe-sources` and `reef.recipe-api-url`, which run recipe directories.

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
   | `evolution.method.config.judge_model`, `extract_model`, and their `harness.models` entries | `judge_model`, `extract_model` and entries of `models` |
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
  recipe/src/models.py   the served model, or one outside Reef
  recipe/src/prompts/    the judge's and the extractor's prompts
  examples/serve.yaml    an online deployment on pi, without ground truth
```

The tests are in [`tests/recipes/reasoning_bank/`](../../tests/recipes/reasoning_bank/).
