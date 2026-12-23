# SPADE

SPADE is self play for task generation: one policy writes Harbor tasks as the Environment Designer and learns in them
as the Reasoning Agent. The task generator follows [SPADE](https://arxiv.org/abs/2608.19197) (self play in adaptive
synthetic executable environments); the reference code is [spade-rl/spade](https://github.com/spade-rl/spade). SPADE
is beta ([issue #422](https://github.com/Human-Agent-Society/reef/issues/422); the pieces are in
[#482](https://github.com/Human-Agent-Society/reef/issues/482) and
[#498](https://github.com/Human-Agent-Society/reef/issues/498)).

- **You will:** train `Qwen/Qwen3-8B` on Tinker on shell tasks that the model writes for itself, one generation after
  the other.
- **You need:**
  - a Reef checkout with the Tinker extra: `uv pip install -e '.[tinker]'`;
  - a Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`;
  - Docker on the host of Reef and on the training host, and the `harbor` command line on the training host.

**Use the recipe directory, `recipe/`**: it runs as it is, and its script decides every round. The older form, the recipe
classes with a [recipe file](#run-the-older-recipe-file), needs a training algorithm of your own.

## Run the example

The recipe directory runs on the example's Tinker deployment, with two more keys. Copy
[`serve.yaml`](examples/tinker/serve.yaml) to `my-serve.yaml`, remove its `generator` section, and add these keys to its
`reef` section:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: ${REEF_SPADE_STATE_DIR}/recipe-sources
  # Each round runs in a Docker container on this host and reaches Reef here.
  recipe-api-url: http://host.docker.internal:8900
```

Docker Desktop gives the host this name, and Docker on Linux does not. There, the two flags below replace `reef.host`
and `reef.recipe-api-url` ([Run the example](../../minimal/README.md#run-the-example) of `minimal` explains them).
Other machines may then reach Reef, so the first lines make a random token, in a file that only you can read. With
Docker Desktop, leave out the flags. Start Reef:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export TINKER_API_KEY=tml-your-key REEF_SPADE_STATE_DIR="$PWD/work/spade"
reef serve -c my-serve.yaml --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

When `/healthz` answers, start the recipe on a new scenario in a second terminal:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run spade recipes/beta/spade/recipe --model Qwen/Qwen3-8B \
  --config @recipes/beta/spade/examples/tinker/config.json
```

`reef recipe status spade` shows the runs, `reef recipe status spade RUN_ID` the newest rounds of one, and
`reef recipe stop spade RUN_ID` stops it.

### How a generation goes

A round goes on until it has to wait, and the next round goes on there. One generation takes these steps:

1. **Propose.** The script asks the Designer, by default the served model, for `count` tasks. Each prompt holds what the
   agent did on the tasks of the generation before. The script refuses a reply without a usable task, and a copy of an
   earlier task.
2. **Check.** Two evaluations check the tasks. Harbor's oracle agent runs the reference solution, which must score 1.
   Then the nop agent does nothing, which must score less.
3. **Train.** Each job trains the built-in `group_mean_baseline` objective on `job_tasks` tasks. The recipe has no
   `tests/`, so the artifact of each job serves.
4. **Play with the hint.** An evaluation runs each trained task `hint_plays` more times, with the Designer's hint after
   the instruction. Nothing trains on these rollouts. The plays start once the version of the last job has loaded. When
   it has not loaded after 60 rounds, about an hour, the generation goes on without the plays, and the report says why.
5. **Close.** The script keeps a report in its state. The regret of a task is its mean reward with the hint minus its
   mean reward without it. The Designer's score of a proposal is the regret, at least 0, and 0 for a refused proposal.
   A task without a reward with its hint has no regret and no score: the report holds null for them, and the next
   prompt says "not measured". A task whose reply has no hint has regret 0. The script also prints each report as JSON,
   but a round that stops can lose that line.

After the last generation, the run is `finished`. A new run starts from generation 0, without the results of the run
before.

To use a Designer outside Reef, give the model a name under `inference.models` in the
[deployment file](../../../docs/reference/configuration.rst). Its `api` is `openai`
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
      timeout-s: 1800
```

Set the key's variable in the environment of `reef serve`, and `"model": "strong"` in the config of the run. Reef adds the
address and the key to each call. The rounds of every scenario of the deployment can call the model. Use an https URL
when the model is outside your own network: with http, the key and the prompts travel as clear text.

### What the regret compares

The reward without the hint comes from the agent of the training job, and the reward with it from Reef's `terminus-2`.
The regret measures the hint only when both sides are alike. The agents can be the same:

- Set `hint_agent_options` to the options of the training agent. The keys are the
  [options of terminus-2](../../../docs/reference/http-api-evaluation.rst#options-of-terminus-2). `config.json` turns
  thinking off on both sides.
- Slime's default training agent runs without summarization, and its run ends for the verifier when the context is
  full. Set `{"enable_summarize": false, "score_full_context": true}` there.
- A training agent with other settings, or one that is not `terminus-2`, has no equal here. The regret then measures the
  difference of the agents too.

The versions of the model differ, as with the recipe classes. The rewards without the hint come from the version that
the job trains from, and the plays with it run on the version that serves after the last job of the generation. So the
regret also holds what the training changed. With several jobs in a generation, or a version that Reef did not put in
service, the two can be further apart. `artifacts` of each proposal in the report names both versions: the training start
of the job, and the version that the plays ran on. Null means that Reef does not name the version.

### Run the older recipe file

This form runs the tasks through Reef's generator process, which needs the `harbor` command line on its host. The tasks
root must be under a path that Docker shares with the host (on macOS, under the home directory). The form needs a
`TinkerAlgorithm` with its `prepare_job` in `recipe.config.job_parameters.objective`
([Write an algorithm](../../../docs/developer-guide/write-an-algorithm.rst)). `recipe.yaml` names the placeholder
`my_methods.tinker:MyAlgorithm`; replace it.

```bash
export TINKER_API_KEY=tml-your-key REEF_TOKEN=reef-local REEF_SPADE_STATE_DIR="$PWD/work/spade"
reef serve -c recipes/beta/spade/examples/tinker/serve.yaml
reef scenario mount spade recipes/beta/spade/examples/tinker/recipe.yaml
```

The mount creates the scenario with the recipe file `recipe.yaml`. Round 0 starts when the training
pipeline first asks for job data.

Each generation's report is the state document `report/<n>` of the scenario's task store `generated-tasks`. To read
the report of generation 0:

```bash
sqlite3 "$REEF_SPADE_STATE_DIR/agent-record/$(printf spade | shasum -a 256 | cut -d' ' -f1).sqlite3" \
  "select document from task_state_document where store_name = 'generated-tasks' and document_key = 'report/00000'"
```

To rebuild one task from selected records, call `SpadeTaskGenerator.generate` with a
[`TaskGenerationRequest`](../../../reef/samples/generator/inputs.py) that holds the records and the local files the
Designer may read, then `validate`.

## What it trains

The recipe reads no report: the tasks and their rewards come from the rounds.

The served model's weights, on tasks that the served model writes. The two forms train on the same rollouts: those of
the training job, with the rewards of the task's verifier.

With the recipe file, each round of the generated-task method is one SPADE generation:

1. The Designer writes `count` tasks through the
   [generator](../../../docs/reference/configuration.rst#the-generator-section), and Harbor's oracle and nop agents check
   each one.
2. Reef trains the policy on the rollouts of the train tasks, with their verifier rewards, and the algorithm
   that the recipe file names (`recipe.config.job_parameters.objective`).
3. The generator plays each task with its hint and reports each proposal's regret against the Designer's call. The
   regret is the hint reward minus the plain reward (0 for a refused proposal).
4. The next generation's prompt lists the tasks of the last generation by regret: the frontier, the mastered and the
   out of reach.

[`generator.py`](generator.py) and [`generation.py`](generation.py) give the details.

## When to use it

Self play on tasks that the policy writes for itself from a description, with no tasks of your own.

To rebuild tasks from recorded coding sessions, use [AutoEnvScaling](../autoenvscaling/README.md). To build tasks from
the failures of live traffic, use [continual environments](../continual_envs/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` merges into it):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `description` | string | required | What the tasks are about |
| `generations` | integer | 20 | The generations of the run |
| `count` | integer | 8 | The Designer's proposals in each generation, 1 to 64 |
| `skills` | list of strings | `[]` | The skills that the proposals cycle through |
| `difficulty` | string | `medium` | The difficulty that the Designer aims for: `easy`, `medium` or `hard` |
| `turn_limit` | integer | 12 | The turn limit that the Designer writes for, at least 2 |
| `grounding` | string | empty | The text of a document that the tasks build on. The prompt holds its first 6000 characters |
| `model` | string | `active` | The Designer's model; `active` is the model that the scenario serves. Another value is a name of `inference.models` in the deployment file |
| `model_options` | object | `{}` | More Chat Completions fields of each request |
| `model_timeout_s` | number | 1800 | The seconds of one Designer call, at most 3000. The `timeout-s` of an entry of `inference.models` also ends a call |
| `check_concurrency` | integer | 1 | The most sandboxes of one check |
| `eval_fraction` | number | 0 | The share of the accepted tasks that goes to the scenario's `eval` split. These tasks do not train, get no play with the hint, and do not go into the prompts |
| `split_seed` | integer | 0 | The seed of the split. Keep it and `eval_fraction` for the life of a run |
| `job_tasks` | integer | 4 | The most tasks of one job |
| `objective` | string | `group_mean_baseline` | The built-in algorithm of each job, which `permissions.objectives` must list |
| `job_parameters` | object | `{}` | The other parameters of each job, such as Tinker's `rollout` |
| `hint_plays` | integer | 2 | The rollouts of each trained task with its hint, 0 to 64. They run on the model that the scenario serves, with Reef's `terminus-2` agent |
| `hint_concurrency` | integer | 2 | The most of these rollouts at once |
| `hint_agent_options` | object | `{}` | The options of that agent ([what the regret compares](#what-the-regret-compares)) |

When a required key is empty, the run ends in its first round, and its `reason` names the key.

The recipe file: see [generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

Recipe file (`recipe.yaml`,
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)), the
generator's keys in `recipe.samples.generator.config`:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `generator_url` | string | required | The generator of the deployment's `generator` section, `http://127.0.0.1:8910` at its default host and port |
| `count` | integer | 8 | The Designer's proposals in each generation |
| `skills` | list of strings | none | The skills that the proposals cycle through |
| `difficulty` | string | `medium` | The difficulty that the Designer aims for: `easy`, `medium` or `hard` |
| `turn_limit` | integer | 12 | The turn limit that the Designer writes for |
| `grounding_path` | string | none | A text file added to the Designer's prompt |
| `hint_plays` | integer | 2 | The rollouts of each task with its hint; 0 turns the hint arm off |
| `designer_report` | boolean | `true` | Report each proposal's regret against the Designer's call |
| `served_model` | string | the scenario's model | A model that Reef serves for the scenario, which the Designer and the hint plays ask for |

The recipe file also sets:

- the rounds: `rounds`, `jobs-per-round` and `description`;
- the split: `eval-fraction` and `split-seed`. Keep both fixed for the life of a scenario;
- the rollouts, in `recipe.config.job_parameters.rollout`.

Deployment file (`serve.yaml`, [the deployment file](../../../docs/reference/configuration.rst)):

- `reef.recipe-sources` and `reef.recipe-api-url`: the two keys that run recipe directories.
- `inference.models`: with the recipe directory, a Designer outside Reef.
- `generator.designer-url` and `generator.designer-model`: with the recipe file, send the Designer to another model.

## Results

No measured results. The tests check both forms against stand-ins, not learning.

## Limits

- Nothing trains on the Designer's regret yet. The recipe directory keeps the scores in its reports. Reef makes no
  record of the calls that a round makes to the served model, so no job can train on them.
- The Designer makes one model call per task. It does not read files with tools or revise a task after a failed check.
- The recipe directory writes tasks from a description only. When the recipe class rebuilds a task from records, the
  oracle check does not show that the task is faithful to the original.

## Files

```text
spade/
  recipe/                the recipe directory, which reef recipe run uploads
    recipe.yml           the recipe's config and permissions
    environment/         the image of the rounds
    src/run.py           a round: the steps of a generation
    src/designer.py      the prompt, the parse and the checks of a reply, and the task
    src/experience.py    the regret, the bands and the experience section of the prompt
    src/model.py         the calls to the Designer
    src/prompts/         the task contract
  __init__.py            exports SpadeTaskGenerator and the generation records
  generator.py           SpadeTaskGenerator: the Designer's generations, the hint plays and the regret reports
  generation.py          the experience section of the prompt, and the records of one generation
  examples/tinker/
    serve.yaml           a Tinker deployment with the generator
    recipe.yaml          the recipe file of generated tasks, which the scenario mounts
    config.json          the config of the recipe directory with the same settings
```

The tests are in [`tests/recipes/spade/`](../../../tests/recipes/spade/).
