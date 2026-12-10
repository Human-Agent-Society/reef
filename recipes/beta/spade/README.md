# SPADE

SPADE is self play for task generation: one policy writes Harbor tasks as the Environment Designer and learns in them
as the Reasoning Agent. The recipe follows [SPADE](https://arxiv.org/abs/2608.19197) (self play in adaptive synthetic
executable environments); the reference code is [spade-rl/spade](https://github.com/spade-rl/spade). The recipe is
beta ([issue #422](https://github.com/Human-Agent-Society/reef/issues/422); the pieces are in
[#482](https://github.com/Human-Agent-Society/reef/issues/482) and
[#498](https://github.com/Human-Agent-Society/reef/issues/498)).

- **You will:** train `Qwen/Qwen3-8B` on Tinker on shell tasks that the model writes for itself, one generation per
  round.
- **You need:**
  - a Reef checkout with the Tinker extra: `uv pip install -e '.[tinker]' -e ./third_party/reef-client`;
  - a Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`;
  - Docker and the `harbor` command line on the host of the generator and on the training host. The tasks root must be
    under a path that Docker shares with the host (on macOS, under the home directory);
  - a `TinkerAlgorithm` of your own, with its `prepare_job`, for `recipe.config.job_parameters.objective`
    ([Write an algorithm](../../../docs/developer-guide/write-an-algorithm.rst)). The example names the placeholder
    `my_methods.tinker:MyAlgorithm`; replace it.

## Run the example

```bash
export TINKER_API_KEY=... REEF_TOKEN=reef-local REEF_SPADE_STATE_DIR="$PWD/work/spade"
reef serve -c recipes/beta/spade/examples/tinker/serve.yaml
reef scenario mount spade recipes/beta/spade/examples/tinker/recipe.yaml
```

The mount creates the scenario with the generated-task recipe of `recipe.yaml`. Round 0 starts when the training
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

The served model's weights, on tasks that the served model writes. Each round of the generated-task recipe is
one SPADE generation:

1. The Designer writes `count` tasks through the
   [generator](../../../docs/reference/configuration.rst#the-generator-section), and Harbor's oracle and nop agents check
   each one.
2. The recipe trains the policy on the rollouts of the train tasks, with their verifier rewards, and the algorithm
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

See [generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

Recipe file (`recipe.yaml`,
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

Deployment file (`serve.yaml`, [the deployment file](../../../docs/reference/configuration.rst)):

- `generator.designer-url` and `generator.designer-model`: send the Designer to another model.

## Results

No measured results. The tests check the generator against stand-ins, not learning.

## Limits

- Nothing trains on the Designer's regret reports yet.
- The Designer makes one model call per task. It does not read files with tools or revise a task after a failed check.
- When it rebuilds a task from records, the oracle check does not show that the task is faithful to the original.

## Files

```text
spade/
  __init__.py            exports SpadeTaskGenerator and the generation records
  generator.py           SpadeTaskGenerator: the Designer's generations, the hint plays and the regret reports
  generation.py          the experience section of the prompt, and the records of one generation
  examples/tinker/
    serve.yaml           a Tinker deployment with the generator
    recipe.yaml          the generated-task recipe, which the scenario mounts
```

The tests are in [`tests/recipes/spade/`](../../../tests/recipes/spade/).
