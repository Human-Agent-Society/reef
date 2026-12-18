# SDPO

Self-Distillation Policy Optimization ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)) trains the served model on
questions that it answers several times. The correct attempts become teachers for the others, so the model learns
from its own successes, with no demonstrations. The reference implementation is
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`.

- **You will:** train Qwen3-8B on the Chemistry split of SciKnowEval, 32 questions eight times per step, and score the
  test split every five steps.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Docker and `uv` on the host: the example's stage runs in a task container.
  - Eight GPUs for the example: four train and four serve.

## Run the example

```bash
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
cd recipes/sdpo/examples/sciknoweval
./run.sh
```

When the rollout ends, `run.py` prints `rollout ...:` and its rewards. To check the stack first, run
`SDPO_STEPS=2 ./run.sh`. [SDPO on SciKnowEval Chemistry](examples/sciknoweval/README.md) gives the protocol.

## What it trains

The served model's weights, on the student's own tokens. Each report gives an attempt's receipt, its score and its
place in the step's grid of questions (`group`) and attempts (`rollout`):

```json
{"references": ["<inference receipt>"], "score": 1.0, "metadata": {"step": 3, "group": 12, "rollout": 5}}
```

The teacher is the served model that reads the question with a correct sibling's response. The student reads the
question alone. The `sdpo` loss is the Jensen-Shannon divergence over the student's top 100 tokens, plus one bucket
for the rest of the vocabulary.

One complete grid is one job and one optimizer step. An attempt without a correct
sibling has weight 0, but stays in the step's mean.

SDPO has no recipe class. The recipe file names Reef's `WeightTrainingRecipe` with these parts, which ship with Reef:

- `report: reef.core.interfaces:GridRolloutReport`: a report holds an attempt's score and its place in the grid.
- `pipeline.samples.module: reef.samples.interfaces:GridSamples`: the reports of one step wait for the complete grid, and
  each attempt becomes one sample.
- `pipeline.jobs.module: reef.train.interfaces:SiblingDemonstrationJobData`: one grid is one job, and a correct
  sibling's response goes into each teacher's request.
- `recipe.config.job-parameters.objective: sdpo`: Slime's built-in `sdpo` algorithm trains each job.

## When to use it

- Each question gets several scored attempts, and some of them succeed.

Use another algorithm for other feedback:

- One scored attempt per prompt: [SAO](../sao/README.md).
- Demonstrations: [SDFT](../sdft/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.groups-per-step` and `rollouts-per-group`: the grid (32 by 8 by default).
  The harness must send the same grid.
- `recipe.samples.max-teacher-tokens` and `max-teacher-prompt-tokens`: fit them to the trainer's
  `seq-length`.
- `recipe.jobs.job-samples`: set it, and Slime's `global-batch-size`, to groups times rollouts.
  Sample the next grid after the new artifact serves.
- `recipe.jobs.success-reward-threshold`: the score of a correct attempt (0.5 by default). `recipe.jobs` also
  chooses the demonstration and the environment feedback
  ([`SiblingDemonstrationSettings`](../../reef/train/jobs/grid.py)).
- `recipe.config.job-parameters.algorithm_options`: the options of the `sdpo` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `sdpo-<name>`. SDPO's method is `teacher: self` with `top-k-source: student` and `top-k-distribution: tail`. With
  another value of these, or a `top-k` of 0, the workers run the general hooks of the distillation base.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job. `global-batch-size` is
  groups times rollouts (256 in the example). Set `attention-dropout: 0` and `hidden-dropout: 0`.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.seq-length`: the longest sequence that trains.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [SciKnowEval Chemistry](examples/sciknoweval/README.md#results): one 100-step run on Qwen3-8B. Test avg@8 goes
  from 41.2% to 74.4% at step 75 and ends at 71.7%.

## Files

The directory holds the example and its recipe file:

```text
sdpo/
  examples/
    sciknoweval/         the Chemistry split of SciKnowEval on Qwen3-8B
```

The code ships with Reef, one file for each service that runs a part:

- [`reef/core/reports/grid_rollout.py`](../../reef/core/reports/grid_rollout.py): control, `GridRolloutReport`:
  `TeacherContextReport` with the attempt's step, group and rollout.
- [`reef/samples/grid.py`](../../reef/samples/grid.py): samples service, `GridSamples`: one step's reports wait for
  the complete grid; each attempt is one sample.
- [`reef/train/jobs/grid.py`](../../reef/train/jobs/grid.py): the data of a job, `SiblingDemonstrationJobData`: one
  grid, one job; a correct sibling's response goes into the teacher's request.
- [`reef/train/slime_backend/objectives/sdpo/algorithm.py`](../../reef/train/slime_backend/objectives/sdpo/algorithm.py):
  training service: SDPO's settings; a sample's row holds its teacher sequence and weight.
- [`reef/train/slime_backend/objectives/sdpo/worker.py`](../../reef/train/slime_backend/objectives/sdpo/worker.py):
  GPU workers: the self-teacher's pass before each step, and the loss of each step.

The tests are in [`tests/slime_backend/test_sdpo_pipeline.py`](../../tests/slime_backend/test_sdpo_pipeline.py),
[`tests/slime_backend/test_sdpo_worker.py`](../../tests/slime_backend/test_sdpo_worker.py),
[`tests/slime_backend/test_sdpo_parity.py`](../../tests/slime_backend/test_sdpo_parity.py) and, for the example,
[`tests/recipes/sdpo/`](../../tests/recipes/sdpo/).
