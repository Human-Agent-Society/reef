# SPADE

A task generator for [SPADE](https://arxiv.org/abs/2608.19197) (self play in adaptive synthetic executable
environments): one policy writes Harbor tasks as the Environment Designer and learns in them as the Reasoning Agent.
Reference code: [spade-rl/spade](https://github.com/spade-rl/spade). The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422); the pieces are in
[#482](https://github.com/Human-Agent-Society/reef/issues/482) and
[#498](https://github.com/Human-Agent-Society/reef/issues/498)).

## What it trains

The served model's weights, on tasks that the served model writes. Each round of the built-in generated-task recipe
is one SPADE generation: the Designer writes `count` tasks through the
[generator](../../../docs/reference/configuration-generated-tasks.rst), and Harbor's oracle and nop agents
check each one. The recipe trains the policy on the rollouts of the train tasks, with their verifier rewards, and the
algorithm that the deployment names. Then the generator plays each task with its hint and reports each proposal's
score against the Designer's call: by default its regret (the hint reward minus the plain reward) clipped to [0, 1],
and 0 for a refused proposal; [`designer_score`](generation.py) adds the plateau term. The next generation's prompt
lists the tasks of the last generation by regret: the frontier, the mastered and the out of reach.
[`generator.py`](generator.py) and [`generation.py`](generation.py) give the details.

With `train_designer` and `designer-delay`, a later task job on Slime also trains the Designer's replies. Their
advantages are centered per skill ([`centered_advantages`](generation.py)), and the algorithm is
[`SpadeObjective`](slime/__init__.py).

## When to use it

- Self play on tasks that the policy writes for itself from a description, with no tasks of your own.
- To rebuild tasks from recorded coding sessions, use [AutoEnvScaling](../autoenvscaling/README.md). To build tasks
  from the failures of live traffic, use [continual environments](../continual_envs/README.md).

Known limitations:

- The Designer trains only on Slime, from the exact samples of its served calls. With `generator.designer-url`, or
  on Tinker, nothing trains on its reports.
- The Slime example follows the reference code's Qwen3-4B run with declared differences: 8 plays of one task job per
  generation (scale 8, not 32), replies that train one task job later, one sampling distribution for both roles
  (0.6 / 1 / -1), and no learning progress term. [`examples/slime/serve.yaml`](examples/slime/serve.yaml) lists each.
- Slime's raw reward metrics count the Designer rows as reward 0. Checkpoint retention ranks a job by the mean reward
  of its plays.
- The Designer makes one model call per task. It does not read files with tools or revise a task after a failed check.
- When it rebuilds a task from records, the oracle check does not show that the task is faithful to the original.

## Requirements

- A Reef checkout with the Tinker extra: `uv pip install -e '.[tinker]' -e ./third_party/reef-client`.
- A Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`.
- Docker and the `harbor` command line on the host of the generator and on the training host. The tasks root
  must be under a path that Docker shares with the host (on macOS, under the home directory).
- A Tinker objective of your own for `recipe.config.job_parameters.objective`. The example names the placeholder
  `my_methods.objectives:MyObjective`; replace it.
- On Slime instead of Tinker: Linux, Docker and the Slime GPU environment of
  [Train model weights](../../../docs/user-guide/evolve-your-model.rst). The Slime example uses eight GPUs: one
  serves, and four actor GPUs run the colocated rollouts. Docker and `harbor` must also be on the training (Ray
  actor) host.
- To train the Designer: the Designer is the served model (no `generator.designer-url`). Its calls name
  `temperature`, `top_p` and `top_k` in `generator.designer-options` or the serving config (the engine's
  `sampling_defaults` do not count), with no `min_p`, penalty or logit bias.

## Run the example

```bash
export TINKER_API_KEY=... REEF_TOKEN=reef-local REEF_SPADE_STATE_DIR="$PWD/work/spade"
reef serve -c recipes/beta/spade/examples/tinker/serve.yaml
curl -s -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
  -d '{"name": "spade"}' http://127.0.0.1:8900/reef/scenarios
```

On Slime, start `reef serve -c recipes/beta/spade/examples/slime/serve.yaml` with `REEF_TOKEN` and
`REEF_SPADE_STATE_DIR`, then send the same `POST`. From round 1, the first task job also trains generation g-1's
Designer replies, and `report/<n>` also holds each task's score and the Designer advantages.

The `POST` creates the scenario, and round 0 starts when the training pipeline first asks for job data. Each
generation's report is the state document `report/<n>` of the scenario's task store `generated-tasks`. To read the
report of generation 0:

```bash
sqlite3 "$REEF_SPADE_STATE_DIR/agent-record/$(printf spade | shasum -a 256 | cut -d' ' -f1).sqlite3" \
  "select document from task_state_document where store_name = 'generated-tasks' and document_key = 'report/00000'"
```

To rebuild one task from selected records, call `SpadeTaskGenerator.generate` with a
[`TaskGenerationRequest`](../../../reef/samples/generator/inputs.py) that holds the records and the local files the
Designer may read, then `validate`.

## Configuration

The generator's keys, in `recipe.samples.generator.config`:

- `generator_url` (required): the generator, `${endpoints.generator}`.
- `count` (8): the Designer's proposals in each generation.
- `skills` (none): the skills that the proposals cycle through.
- `difficulty` (`medium`): `easy`, `medium` or `hard`, the difficulty that the Designer aims for.
- `turn_limit` (12): the turn limit that the Designer writes for.
- `grounding_path` (none): a text file added to the Designer's prompt.
- `hint_plays` (2): the rollouts of each task with its hint; 0 turns the hint arm off.
- `designer_report` (true): report each proposal's score against the Designer's call.
- `served_model` (the deployment's): the model that the Designer and the hint plays ask for.
- `plateau_low`, `plateau_high` (0.4, 0.6): the band of mean plain rewards where the plateau reward is 1.
- `plateau_ramp` (0.25): the width over which the plateau reward falls to 0 on each side of the band.
- `plateau_weight` (0.0), `regret_weight` (1.0), `regret_scale` (1.0): the score's weights, see
  [`ScoreSettings`](generation.py).
- `max_designer_scale` (50): the largest scale of the Designer's advantages.
- `train_designer` (false): send each Designer call with `x-reef-record-training`, and give the recipe the advantages
  that train the replies.

The deployment also sets the rounds (`rounds`, `jobs-per-round`, `description`), the split (`eval-fraction`,
`split-seed`; keep both fixed for the life of a scenario), the `generator` section (`generator.designer-url` and
`generator.designer-model` send the Designer to another model), and the rollouts in
`recipe.config.job_parameters.rollout`. See [generated tasks](../../../docs/reference/configuration-generated-tasks.rst)
and the [settings reference](../../../docs/reference/configuration-settings.rst#recipe).

To train the Designer, the deployment also sets `designer-delay` and `max-artifact-lag` in `recipe.samples` (see
[Designer replies](../../../docs/reference/configuration-generated-tasks.rst#designer-replies)). On Slime, it names
`recipe.config.job_parameters.objective: recipes.beta.spade.slime:SpadeObjective` with `harbor` rollouts, and Slime
options that [`check_delayed_task_job`](../../../reef/train/slime_backend/harbor_rollouts.py) accepts. The training
service refuses other options at start.

## Results

No measured results. The tests check the generator against stand-ins, not learning. The Slime example has not run
end to end.

## Files

```text
spade/
  __init__.py            exports SpadeTaskGenerator, the generation records and the Designer's score
  generator.py           SpadeTaskGenerator: the Designer's generations, the hint plays and the score reports
  generation.py          the experience section of the prompt, the Designer's score and advantages, and the records
                         of one generation
  slime/
    __init__.py          training service: SpadeObjective, a task job's plays and the Designer replies that it carries
  examples/tinker/
    serve.yaml           a Tinker deployment with the generator and the generated-task recipe
  examples/slime/
    serve.yaml           a Slime deployment that also trains the Designer, with the paper's Qwen3-4B settings
```

The tests are in [`tests/recipes/spade/`](../../../tests/recipes/spade/).
