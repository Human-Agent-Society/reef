# TTT-Discover

TTT-Discover ([Learning to Discover at Test Time, arXiv:2601.16175](https://arxiv.org/abs/2601.16175)) makes
repeated attempts at one hard problem, and trains the model while it searches. Each attempt is a program with a
measurable score, such as a packing or a bound to improve. The model specializes on that one problem while the
search goes on. The TTT-Discover recipe is a recipe directory, `recipe/`: each round trains the built-in `tttd`
algorithm on the first complete step of reports.

- **You will:** run one step of Erdős minimum overlap with Qwen3-8B: eight groups of 64 rollouts, then one LoRA
  update.
- **You need:**
  - Linux, Docker and the Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Four GPUs for the example: two train and two serve. The example's README recommends at least 256 GiB of host
    memory for the 8 by 64 grid.
  - On [Tinker](../../docs/user-guide/production.rst#train-with-tinker) instead of Slime: a Tinker account and `TINKER_API_KEY`. Start with
    the [Tinker smoke](../../tutorials/tinker/README.md).

## Run the recipe directory

The deployment needs Docker on the host of Reef for the rounds, and the two keys that run recipe directories:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: work/recipe-sources
  # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
  recipe-api-url: http://host.docker.internal:8900
```

Start the recipe directory on the problem's scenario:

```bash
reef recipe run tttd-erdos-min-overlap recipes/tttd/recipe --model ~/models/Qwen3-8B --config @tttd-config.json
```

`tttd-config.json` holds the keys of the recipe's `config` to replace, and Slime's job options, such as the `options`
of the example's `recipe.yaml`: `{"job_parameters": {"options": {"global-batch-size": 512, "kl-coef": 0.1, ...}}}`.

Each round:

1. Reads the reports after the last job, with each report's place in its step's grid. A rollout that a version older
   than the serving one sampled is stale (`max_artifact_lag`) and takes no place, so its step does not train.
2. Once one step holds a rollout at each place, and one artifact sampled all of them, leaves out the groups whose
   rollouts all have the same score (the first group stays when all do, as in the reference).
3. Registers the other reports (`register_set`): each rollout is one sample, the reply of its call with its
   score as its reward, and each group is one comparison set (the record's `group`).
4. Trains `tttd` on them. The next round proposes the trained artifact, and the recipe, which has no tests, serves it.
   That round starts no job.

Without a complete step, a round waits for the missing reports. One step is one `register_set` request, so a grid
holds at most 1000 rollouts. `reef recipe status tttd-erdos-min-overlap` shows the runs.

## Run the example

The examples still mount the recipe file `recipe.yaml` with `reef scenario mount`: it names `TTTDRecipe`, the recipe
class of this directory, which makes the same comparison sets. Their move to `reef recipe run` needs a GPU run.

```bash
cd recipes/tttd/examples/tttd
./run.sh
```

`run.sh` downloads Qwen3-8B on the first run. It runs one step of Erdős minimum overlap and exits when Reef has
committed the step; `run.py` then prints `rollout reward: ...`.

- `TTTD_TASK=circle_packing_26` or `circle_packing_32` runs a packing problem in its own scenario and state
  directory.
- [TTT-Discover on Reef](examples/tttd/README.md) covers the smaller grids, `serve-tinker.yaml`, the program contracts
  and restarts.
- [Guidance-TTT](examples/guidance_ttt/README.md) runs on this recipe. It trains a guidance model while a frozen
  executor writes the programs.

## What it trains

The served model's weights, as a LoRA adapter. Each step is a grid of `groups-per-step` groups of
`rollouts-per-group` sibling rollouts. Each report gives one rollout's score and its place in the grid:

```json
{"references": ["<inference receipt>"], "score": 1.0,
 "metadata": {"step": 0, "group": 0, "rollout": 0, "groups_per_step": 8, "rollouts_per_group": 64}}
```

When the grid is complete, the job trains the built-in `tttd` algorithm of the training backend, Slime or Tinker,
with grouped adaptive-entropic advantages and a KL term to the frozen base model. The recipe names it by its name
(`algorithm = "tttd"`); the code is in
[`reef/train/slime_backend/objectives/tttd/`](../../reef/train/slime_backend/objectives/tttd/) and
[`reef/train/tinker_backend/objectives/tttd.py`](../../reef/train/tinker_backend/objectives/tttd.py). The step drops each group whose rollouts all have the same reward. The next grid
runs on the new weights.

## When to use it

- One problem with a measurable score and no known answer, such as a packing or a bound to improve.

Use a new scenario for each problem: the model specializes on it.

For several independent questions with a checker, use [SAO](../sao/README.md) or [SDPO](../sdpo/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `groups_per_step` and `rollouts_per_group`: the grid (8 by 64). Each report must announce the same grid. Use at
  least three rollouts per group. The grid holds at most 1000 rollouts. A reply that was cut at its token limit does
  not train. A group that keeps fewer than three rollouts gets the advantage 0, and a job without a larger group fails.
- `max_artifact_lag`: how many versions older than the serving one the version that sampled a step may be (0). One
  version samples a whole step at any bound. The versions that a round of this run found serving count, not one that
  served only between two rounds.
- `job_parameters`: the parameters of each job. On Slime, `options` holds Slime's training hyperparameters, such as
  `lr` and `kl-coef`: set `global-batch-size` to groups times rollouts, `rollout-batch-size` to the groups and
  `n-samples-per-prompt` to the rollouts per group.

The examples' recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.groups-per-step` and `rollouts-per-group`: the grid (8 by 64 by default,
  [`TTTDSettings`](samples.py)). A report must announce the same grid. Use at least three rollouts per
  group: with two different scores, the winner's advantage can approach one trillion.
- `recipe.jobs.job-samples`: set it to groups times rollouts.
- On Slime, `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job, such as `lr` and
  `kl-coef`. Set `global-batch-size` to groups times rollouts, `rollout-batch-size` to the groups and
  `n-samples-per-prompt` to the rollouts per group.

Deployment file (`serve.yaml` or `serve-tinker.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- On Tinker, `training.options.batch-size`: at most groups times rollouts.
- `training.options`: the LoRA flags (`megatron-lora-rank`, `megatron-lora-alpha`) on Slime.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys. Track the best
archived score: the mean reward can fall while it rises.

## Results

- [Formal 8x64 results](examples/tttd/README.md#formal-8x64-results): one Slime run per task on Qwen3-8B. Erdős
  minimum overlap reached 0.38094 in 25 steps (paper: 0.38093). Circle packing reached 2.635983 for 26 circles and
  2.939573 for 32 circles in 50 steps (paper: 2.635983 and 2.939572).
- [Earlier Erdős experiment](examples/tttd/README.md#earlier-erdős-50-step-experiment): 50 steps with 8 groups of
  32 rollouts reached 0.380916.
- [Guidance-TTT](examples/guidance_ttt/README.md#results): paper results and earlier Reef runs.

The Tinker backend has no measured results.

## Files

Each file holds the part of the method that one service runs. The recipe names the built-in `tttd` algorithm,
so the package holds no training code:

```text
tttd/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train tttd on the first complete step
  __init__.py            exports the recipe, its report and its stages
  recipe.py              TTTDRecipe: the class of each step, and the name of the algorithm, tttd
  report.py              control: TTTDGroupedRolloutReport, one rollout's score and its place in the grid
  samples.py             samples service: TTTDSamples, one rollout as one sample; a step waits for its complete grid
  jobs.py                samples, the data of a job: TTTDJobData, one complete grid as one job, without its constant-reward groups
  examples/
    tttd/                Erdős minimum overlap and circle packing as Harbor tasks, with a PUCT search
    guidance_ttt/        Guidance-TTT on four discovery tasks
```

The recipe directory and the recipe class are two forms of the method: `recipe.py`, `report.py`, `samples.py` and
`jobs.py` are the recipe class that the examples' recipe files mount.

The tests are in [`tests/recipes/tttd/`](../../tests/recipes/tttd/). They check that a round trains the comparison
sets that the example's recipe file trains. The tests of the `tttd` algorithm are in
[`tests/slime_backend/test_tttd_algorithm.py`](../../tests/slime_backend/test_tttd_algorithm.py) and
[`tests/tinker_backend/test_tinker_objectives.py`](../../tests/tinker_backend/test_tinker_objectives.py).
