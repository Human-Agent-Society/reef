# TTT-Discover

TTT-Discover ([Learning to Discover at Test Time, arXiv:2601.16175](https://arxiv.org/abs/2601.16175)) makes
repeated attempts at one hard problem, and trains the model while it searches. Each attempt is a program with a
measurable score, such as a packing or a bound to improve. The model specializes on that one problem while the
search goes on.

- **You will:** run one step of Erdős minimum overlap with Qwen3-8B: eight groups of 64 rollouts, then one LoRA
  update.
- **You need:**
  - Linux, Docker and the Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Four GPUs for the example: two train and two serve. The example's README recommends at least 256 GiB of host
    memory for the 8 by 64 grid.
  - On [Tinker](../../docs/user-guide/production.rst#train-with-tinker) instead of Slime: a Tinker account and `TINKER_API_KEY`. Start with
    the [Tinker smoke](../../tutorials/tinker/README.md).

## Run the example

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

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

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
  __init__.py            exports the recipe, its report and its stages
  recipe.py              TTTDRecipe: the class of each step, and the name of the algorithm, tttd
  report.py              control: TTTDGroupedRolloutReport, one rollout's score and its place in the grid
  samples.py             samples service: TTTDSamples, one rollout as one sample; a step waits for its complete grid
  jobs.py                samples, the data of a job: TTTDJobData, one complete grid as one job, without its constant-reward groups
  examples/
    tttd/                Erdős minimum overlap and circle packing as Harbor tasks, with a PUCT search
    guidance_ttt/        Guidance-TTT on four discovery tasks
```

The tests are in [`tests/recipes/tttd/`](../../tests/recipes/tttd/). The tests of the `tttd` algorithm are in
[`tests/slime_backend/test_tttd_algorithm.py`](../../tests/slime_backend/test_tttd_algorithm.py) and
[`tests/tinker_backend/test_tinker_objectives.py`](../../tests/tinker_backend/test_tinker_objectives.py).
