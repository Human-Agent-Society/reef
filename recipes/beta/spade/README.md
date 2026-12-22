# SPADE

SPADE is self play for task generation: one policy writes Harbor tasks as the Environment Designer and learns in them
as the Reasoning Agent. The task generator follows [SPADE](https://arxiv.org/abs/2608.19197) (self play in adaptive
synthetic executable environments); the reference code is [spade-rl/spade](https://github.com/spade-rl/spade). The
SPADE is beta ([issue #422](https://github.com/Human-Agent-Society/reef/issues/422); the pieces are in
[#482](https://github.com/Human-Agent-Society/reef/issues/482) and
[#498](https://github.com/Human-Agent-Society/reef/issues/498)).

- **You will:** train `Qwen/Qwen3-8B` on Tinker on shell tasks that the model writes for itself, one generation after
  the other.
- **You need:**
  - a Reef checkout with the Tinker extra: `uv pip install -e '.[tinker]' -e ./third_party/reef-client`;
  - a Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`;
  - Docker on the host of Reef and on the training host, and the `harbor` command line on the training host.

There are two forms. `recipe/` is the recipe as a recipe directory, whose script decides every round. The example still
mounts the recipe classes of this directory, with Reef's generator process.

## Run the recipe directory

The deployment needs the two keys that run recipe directories, `reef.recipe-sources` and `reef.recipe-api-url`, as in
[minimal](../../minimal/README.md). The `serve.yaml` of the example does not set them, so add them to a copy. The
recipe directory needs no `generator` section. Then start the recipe on a new scenario:

```bash
reef recipe run spade recipes/beta/spade/recipe --model Qwen/Qwen3-8B \
  --config @recipes/beta/spade/examples/tinker/config.json
```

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
   prompt says "not measured". A task whose reply has no hint has regret 0. The script also prints each report as JSON, but a round that stops can lose that
   line.

After the last generation, the run is `finished`. A new run starts from generation 0, without the results of the run
before.

A Designer outside Reef needs `model_url` in the config, its host in `src.egress`, and its key in `src.secrets` of
`recipe/recipe.yml`, with the name of the key in `model_api_key_env`. Use an https URL when the model is outside your
own network: with http, the key and the prompts travel as clear text.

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
of the job, and the version that was active when the round that started the plays opened. The report does not see a
version that a person activates in the moment between.

## Run the example

The example also needs the `harbor` command line on the host of the generator. The tasks root must
be under a path that Docker shares with the host (on macOS, under the home directory). It needs a `TinkerAlgorithm`
with its `prepare_job` in `recipe.config.job_parameters.objective`
([Write an algorithm](../../../docs/developer-guide/write-an-algorithm.rst)). `recipe.yaml` names the placeholder
`my_methods.tinker:MyAlgorithm`; replace it.

```bash
export TINKER_API_KEY=... REEF_TOKEN=reef-local REEF_SPADE_STATE_DIR="$PWD/work/spade"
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

The served model's weights, on tasks that the served model writes. The two forms train on the same rollouts: those of
the training job, with the rewards of the task's verifier.

In the example, each round of the generated-task method is one SPADE generation:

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

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `description` (required): what the tasks are about.
- `generations` (20): the generations of the run.
- `count` (8): the Designer's proposals in each generation, 1 to 64.
- `skills` (none): the skills that the proposals cycle through.
- `difficulty` (`medium`): `easy`, `medium` or `hard`, the difficulty that the Designer aims for.
- `turn_limit` (12): the turn limit that the Designer writes for.
- `grounding` (none): the text of a document that the tasks build on. The prompt holds its first 6000 characters.
- `model` (`active`), `model_api` (`openai` or `responses`), `model_options` and `model_timeout_seconds` (1800): the
  Designer's calls. `model_options` holds more fields of each request.
- `model_url` and `model_api_key_env` (none): a Designer outside Reef.
- `check_concurrency` (1): the most sandboxes of one check.
- `eval_fraction` (0) and `split_seed` (0): the accepted tasks that go to the scenario's `eval` split. They do not
  train, get no play with the hint, and do not go into the prompts.
- `job_tasks` (4): the most tasks of one job.
- `objective` (`group_mean_baseline`) and `job_parameters`: the training of each job, such as Tinker's `rollout`.
- `hint_plays` (2) and `hint_concurrency` (2): the rollouts of each trained task with its hint, 0 to 64, and the most
  of them at once. An evaluation plays them on the model that the scenario serves, with Reef's `terminus-2` agent.
- `hint_agent_options` (none): the options of that agent
  ([what the regret compares](#what-the-regret-compares)).

The example: see [generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

Recipe file of the example (`recipe.yaml`,
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)), the
generator's keys in `recipe.samples.generator.config`:

- `generator_url` (required): the generator of the deployment's `generator` section, `http://127.0.0.1:8910` at its
  default host and port.
- `count` (8): the Designer's proposals in each generation.
- `skills` (none): the skills that the proposals cycle through.
- `difficulty` (`medium`): `easy`, `medium` or `hard`, the difficulty that the Designer aims for.
- `turn_limit` (12): the turn limit that the Designer writes for.
- `grounding_path` (none): a text file added to the Designer's prompt.
- `hint_plays` (2): the rollouts of each task with its hint; 0 turns the hint arm off.
- `designer_report` (true): report each proposal's regret against the Designer's call.
- `served_model` (the scenario's model): a model that Reef serves for the scenario, which the Designer and the hint
  plays ask for.

The recipe file also sets:

- the rounds: `rounds`, `jobs-per-round` and `description`;
- the split: `eval-fraction` and `split-seed`. Keep both fixed for the life of a scenario;
- the rollouts, in `recipe.config.job_parameters.rollout`.

Deployment file of the example (`serve.yaml`, [the deployment file](../../../docs/reference/configuration.rst)):

- `generator.designer-url` and `generator.designer-model`: send the Designer to another model.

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
