# TTT-Discover

TTT-Discover ([Learning to Discover at Test Time, arXiv:2601.16175](https://arxiv.org/abs/2601.16175)) makes
repeated attempts at one hard problem, and trains the model while it searches. Each attempt is a program with a
measurable score, such as a packing or a bound to improve. The model specializes on that one problem while the
search goes on. The TTT-Discover recipe is a recipe directory, `recipe/`: each round trains the built-in `tttd`
algorithm on the first complete step of reports.

- **You will:** run one step of Erdős minimum overlap with Qwen3-8B: eight groups of 64 rollouts, then one LoRA
  update.
- **You need:**
  - Linux, Docker and the [Reef GPU
    image](../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
    started with the
    [command for recipe rounds](../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
    with Slime.
  - Four GPUs for the example: two train and two serve. The example's README recommends at least 256 GiB of host
    memory for the 8 by 64 grid.
  - On [Tinker](../../docs/user-guide/production.rst#train-with-tinker) instead of Slime: Docker, a Tinker account
    and `TINKER_API_KEY`. Start with the [Tinker smoke](../../tutorials/tinker/README.md).

## Run the example

```bash
cd recipes/tttd/examples/tttd
./run.sh
```

`run.sh` downloads Qwen3-8B on the first run, and starts Reef and the recipe directory
([`start_recipe.py`](examples/start_recipe.py)). It runs one step of Erdős minimum overlap and exits when Reef serves
the weights of the step; `run.py` then prints `rollout reward: ...`.

- `TTTD_TASK=circle_packing_26` or `circle_packing_32` runs a packing problem in its own scenario and state
  directory.
- [TTT-Discover on Reef](examples/tttd/README.md) covers the smaller grids, `serve-tinker.yaml`, the program contracts
  and restarts.
- [Guidance-TTT](examples/guidance_ttt/README.md) runs on this recipe. It trains a guidance model while a frozen
  executor writes the programs.

### Run it on your own deployment

The deployment needs Docker on the host of Reef for the rounds, and two keys:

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

On Linux, Docker does not give the host this name. Start Reef with the two flags and the random token of the
[minimal recipe](../minimal/README.md#run-the-example), and export the same `REEF_TOKEN` for the commands below.

Start the recipe directory on the problem's scenario:

```bash
reef recipe run tttd-erdos-min-overlap recipes/tttd/recipe --model ~/models/Qwen3-8B \
  --config @recipes/tttd/examples/tttd/config.json
```

[`config.json`](examples/tttd/config.json) holds the keys of the recipe's `config` to change, with Slime's job options.
Read the runs of the scenario, and stop one:

```bash
reef recipe status tttd-erdos-min-overlap
reef recipe stop tttd-erdos-min-overlap RUN_ID
```

## What it trains

The served model's weights, as a LoRA adapter. Each job trains the built-in `tttd` algorithm of the training backend,
Slime or Tinker, with grouped adaptive-entropic advantages and a KL term to the frozen base model.

A **rollout** is one attempt at the problem. One **step** is a complete grid: `groups_per_step` groups of
`rollouts_per_group` rollouts each. The algorithm compares the scores within a group. One step is one job, and the next
grid runs on the new weights.

### The report

The client sends one report for each rollout, to `POST /reef/report` or with `ReefClient.report`:

```json
{"references": ["<inference receipt>"], "score": 1.0,
 "metadata": {"step": 0, "group": 0, "rollout": 0, "groups_per_step": 8, "rollouts_per_group": 64}}
```

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `references` | list of one string | yes | The receipt of the rollout's call. |
| `score` | number | yes | The reward of the rollout. While the recipe runs, Reef answers 400 to a report without it. |
| `metadata.step` | integer | yes | The step of the rollout. All rollouts of one step carry the same number. |
| `metadata.group` | integer | yes | The group, from 0 to `groups_per_step` - 1. |
| `metadata.rollout` | integer | yes | The rollout in the group, from 0 to `rollouts_per_group` - 1. |
| `metadata.groups_per_step` | integer | yes | The groups of the client's grid. It must equal the recipe's config. |
| `metadata.rollouts_per_group` | integer | yes | The rollouts per group of the client's grid. It must equal the recipe's config. |

A report without one of the other fields, or of another grid, takes no place, so its step does not complete. The first
report of a place counts. [Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole
request and its errors.

### How a round goes

Each round of `recipe/src/run.py` does one of these:

1. When the round before started a training job, and the job finished, it proposes the job's artifact and starts no job.
   The recipe has no `tests/`, so the last candidate of a round serves. The round after it finds the new version as
   the serving one, and reads on.
2. Else it reads the reports after the last job, and trains the first complete step:
   - It leaves out each stale rollout: one that none of the last `max_artifact_lag + 1` versions that served sampled.
     A step with such a rollout does not complete.
   - It checks that one artifact sampled the whole step. A step that fails the check never trains.
   - It leaves out the groups whose rollouts all have the same score. When all groups do, the first group stays, as in
     the reference.
   - It registers the other rollouts, each with its score as its reward and its group as its comparison set, and trains
     `tttd` on them. The next round opens when the job ends.

Without a complete step, the round starts no job. The next round opens when as many new reports came as the most
complete step is missing. It then reads all reports since the last job again.

A round that fails runs again, up to three attempts, and repeats the same calls with the same keys. When a job fails,
its reports do not train again: the next round reads the reports after them.

## When to use it

- One problem with a measurable score and no known answer, such as a packing or a bound to improve.

Use a new scenario for each problem: the model specializes on it.

For several independent questions with a checker, use [SAO](../sao/README.md) or [SDPO](../sdpo/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `groups_per_step` | integer | `8` | The groups of one step. |
| `rollouts_per_group` | integer, from 3 | `64` | The rollouts of each group. `groups_per_step` times `rollouts_per_group` is at most 1000. |
| `max_artifact_lag` | integer | `0` | How many versions older than the serving one the version that sampled a step may be. One version samples a whole step at any value. |
| `job_parameters.options` | object | none | On Slime: the training hyperparameters of each job, such as `lr` and `kl-coef`. Set `global-batch-size` to groups times rollouts, `rollout-batch-size` to the groups and `n-samples-per-prompt` to the rollouts per group. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

Each example's `config.json`, or `config-tinker.json`, holds these keys.

- The script refuses a grid with fewer than three rollouts per group. With two rollouts of different scores, the
  winner's advantage can approach one trillion.
- A reply that was cut at its token limit does not train. A group that keeps fewer than three rollouts gets the
  advantage 0, and a job without a larger group fails.

The versions that a round of this run found serving count for `max_artifact_lag`. A version that served only between two
rounds does not count.

### Deployment file

The keys of `serve.yaml` or `serve-tinker.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the
recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |
| `training.options.megatron-lora-rank`, `training.options.megatron-lora-alpha` | On Slime: the LoRA adapter. |
| `training.options.batch-size` | On Tinker: the rollouts of one optimizer step, at most groups times rollouts. |

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

Track the best archived score: the mean reward can fall while it rises.

## Results

- [Formal 8x64 results](examples/tttd/README.md#formal-8x64-results): one Slime run per task on Qwen3-8B. Erdős
  minimum overlap reached 0.38094 in 25 steps (paper: 0.38093). Circle packing reached 2.635983 for 26 circles and
  2.939573 for 32 circles in 50 steps (paper: 2.635983 and 2.939572).
- [Earlier Erdős experiment](examples/tttd/README.md#earlier-erdős-50-step-experiment): 50 steps with 8 groups of
  32 rollouts reached 0.380916.
- [Guidance-TTT](examples/guidance_ttt/README.md#results): paper results and earlier Reef runs.

The Tinker backend has no measured results.

## Files

The training code is in [`reef/train/slime_backend/objectives/tttd/`](../../reef/train/slime_backend/objectives/tttd/)
and [`reef/train/tinker_backend/objectives/tttd.py`](../../reef/train/tinker_backend/objectives/tttd.py). This directory
holds the rest:

```text
tttd/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    report.schema.json   what Reef requires of a report: a score
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train tttd on the first complete step
  examples/
    start_recipe.py      starts the recipe directory on an example's scenario, once
    tttd/                Erdős minimum overlap and circle packing as Harbor tasks, with a PUCT search
    guidance_ttt/        Guidance-TTT on four discovery tasks
```

The tests are in [`tests/recipes/tttd/`](../../tests/recipes/tttd/). The tests of the `tttd` algorithm are in
[`tests/slime_backend/test_tttd_algorithm.py`](../../tests/slime_backend/test_tttd_algorithm.py) and
[`tests/tinker_backend/test_tinker_objectives.py`](../../tests/tinker_backend/test_tinker_objectives.py).
