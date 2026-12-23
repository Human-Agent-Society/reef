# SDPO

Self-Distillation Policy Optimization ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)) trains the served model on
questions that it answers several times. The correct attempts become teachers for the others, so the model learns
from its own successes, with no demonstrations. The SDPO recipe is a recipe directory, `recipe/`: each round trains
Slime's built-in `sdpo` algorithm on the first complete step of reports. The reference implementation is
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`.

- **You will:** train Qwen3-8B on the Chemistry split of SciKnowEval, 32 questions eight times per step, and score the
  test split every five steps.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Docker and `uv` on the host: the example's stage runs in a task container.
  - Eight GPUs for the example: four train and four serve.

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

Start the recipe directory on a scenario:

```bash
reef recipe run sdpo-chemistry recipes/sdpo/recipe --model ~/models/Qwen3-8B --config @sdpo-config.json
```

`sdpo-config.json` holds the keys of the recipe's `config` to replace, and Slime's job options, such as the `options`
of the example's `recipe.yaml`: `{"job_parameters": {"options": {"global-batch-size": 256, ...}}}`.

Each round:

1. Reads the reports after the last job, with each report's place in its step's grid, and each attempt's call as the
   chat template reads it. An attempt that a version older than the serving one sampled is stale
   (`max_artifact_lag`) and takes no place, so its step does not train.
2. Once one step holds an attempt at each place, checks that one artifact sampled all of them and that the attempts
   at each question had one request. A step that fails a check never trains.
3. Writes each attempt's teacher request: the question, then the reply of the first correct sibling without its
   `<think>` blocks, in the reference's reprompt template. An attempt without a correct sibling (or, when enabled,
   environment feedback) has the weight 0, and its teacher reads what the student read.
4. Registers the step's reports with these requests and weights (`register_set`), and trains `sdpo` on them. The next
   round proposes the trained artifact, and the recipe, which has no tests, serves it. That round starts no job.

Without a complete step, a round waits for the missing reports. One step is one `register_set` request, so a grid
holds at most 1000 attempts. `reef recipe status sdpo-chemistry` shows the runs, and
`reef recipe stop sdpo-chemistry RUN_ID` stops one.

## Run the example

The SciKnowEval example still mounts a recipe file (`examples/sciknoweval/recipe.yaml`) with `reef scenario
mount`: it names Reef's `WeightTrainingRecipe` with the classes of this directory, which make the same teacher
requests. Its stage counts each commit of the scenario as a training step, and a round that serves a new version
commits too.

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

The recipe directory's script writes each teacher request itself (`recipe/src/run.py`), and Slime's built-in `sdpo`
algorithm trains each job. The example's recipe file names Reef's `WeightTrainingRecipe` with the classes of this
directory, which write the same requests:

- `recipes.sdpo.report:GridRolloutReport`: a report holds an attempt's score and its place in the grid.
- `recipes.sdpo.samples:GridSamples`: each attempt becomes one sample, and a step trains only as a whole.
- `recipes.sdpo.jobs:SiblingDemonstrationJobData`: a correct sibling's response goes into each teacher's request.

## When to use it

- Each question gets several scored attempts, and some of them succeed.

Use another algorithm for other feedback:

- One scored attempt per prompt: [SAO](../sao/README.md).
- Demonstrations: [SDFT](../sdft/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `groups_per_step` and `rollouts_per_group`: the grid (32 by 8). The harness must send the same grid, and Slime's
  `global-batch-size` is groups times rollouts: one step, one optimizer step. The grid holds at most 1000 attempts.
- `max_teacher_prompt_tokens` and `max_teacher_tokens`: the teacher's windows, as below.
- `max_artifact_lag`: how many versions older than the serving one the version that sampled a step may be (0). One
  version samples a whole step at any bound. The versions that a round of this run found serving count, not one that
  served only between two rounds.
- `success_reward_threshold`: the score of a correct attempt (0.5). `allow_own_success_as_demonstration`,
  `remove_thinking_from_demonstration`, `include_environment_feedback` and
  `environment_feedback_only_without_solution` choose the demonstration and the environment feedback, as
  `recipe.jobs` below.
- `job_parameters`: the parameters of each job. `options` holds Slime's training hyperparameters, and
  `algorithm_options` the options of the `sdpo` algorithm, as below. Without `algorithm_options`, the algorithm's
  defaults apply.

The example's recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.groups-per-step` and `rollouts-per-group`: the grid (32 by 8 by default).
  The harness must send the same grid.
- `recipe.samples.max-teacher-tokens` and `max-teacher-prompt-tokens`: fit them to the trainer's
  `seq-length`.
- `recipe.jobs.job-samples`: set it, and Slime's `global-batch-size`, to groups times rollouts.
  Sample the next grid after the new artifact serves.
- `recipe.jobs.success-reward-threshold`: the score of a correct attempt (0.5 by default). `recipe.jobs` also
  chooses the demonstration and the environment feedback
  ([`SiblingDemonstrationSettings`](jobs.py)).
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

```text
sdpo/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train sdpo on the first complete step
  report.py              GridRolloutReport: an attempt's score and its place in the grid
  samples.py             GridSamples: one attempt as one sample; a step waits for its complete grid
  jobs.py                SiblingDemonstrationJobData: one grid as one job, a correct sibling's reply for each teacher
  examples/              deployment files and clients, which Reef does not upload
    sciknoweval/         the Chemistry split of SciKnowEval on Qwen3-8B (a recipe file)
```

`report.py`, `samples.py` and `jobs.py` are the classes of the example's recipe file. The training code ships with
Reef:

- [`reef/train/slime_backend/objectives/sdpo/algorithm.py`](../../reef/train/slime_backend/objectives/sdpo/algorithm.py):
  training service: SDPO's settings; a sample's row holds its teacher sequence and weight.
- [`reef/train/slime_backend/objectives/sdpo/worker.py`](../../reef/train/slime_backend/objectives/sdpo/worker.py):
  GPU workers: the self-teacher's pass before each step, and the loss of each step.

The tests are in [`tests/slime_backend/test_sdpo_pipeline.py`](../../tests/slime_backend/test_sdpo_pipeline.py),
[`tests/slime_backend/test_sdpo_worker.py`](../../tests/slime_backend/test_sdpo_worker.py),
[`tests/slime_backend/test_sdpo_parity.py`](../../tests/slime_backend/test_sdpo_parity.py) and, for the recipe
directory and the example, [`tests/recipes/sdpo/`](../../tests/recipes/sdpo/). They check that a round makes the
samples of the job that the example's recipe file makes.
