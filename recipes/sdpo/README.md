# SDPO

Self-Distillation Policy Optimization ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)) trains the served model on
questions that it answers several times. The correct attempts become teachers for the others, so the model learns
from its own successes, with no demonstrations. The reference implementation is
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`.

- **You will:** train Qwen3-8B on one of the five tasks of Table 3 of the paper, 32 questions eight times per step, and
  score the test split every five steps.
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
`SDPO_STEPS=2 ./run.sh`. `SDPO_TASK` chooses one of the five tasks of Table 3 of the paper; `chemistry` is the
default. [SDPO on SciKnowEval and tool use](examples/sciknoweval/README.md) gives the tasks and the protocol.

## What it trains

The served model's weights, on the student's own tokens. Each report gives an attempt's receipt, its score and its
place in the step's grid of questions (`group`) and attempts (`rollout`):

```json
{"references": ["<inference receipt>"], "score": 1.0, "metadata": {"step": 3, "group": 12, "rollout": 5}}
```

The model call of each attempt sends `"logprobs": true` and `"return_token_ids": true`. The sample then trains the
token IDs that serving read and sampled, as they are. The samples stage refuses a call without them.

The teacher is the served model that reads the question with a correct sibling's response. The student reads the
question alone. The `sdpo` loss is the Jensen-Shannon divergence over the student's top 100 tokens, plus one bucket
for the rest of the vocabulary.

At each token, the divergence is multiplied by `min(p / q, 2)`. `p` is the token's probability under the trained
weights, and `q` its probability when serving sampled it, as in the reference's truncated importance sampling.

One complete grid is one job and one optimizer step. An attempt without a correct
sibling has weight 0, but stays in the step's mean.

## When to use it

- Each question gets several scored attempts, and some of them succeed.

Use another recipe for other feedback:

- One scored attempt per prompt: [SAO](../sao/README.md).
- Demonstrations: [SDFT](../sdft/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.groups-per-step` and `rollouts-per-group`: the grid (32 by 8 by default).
  The harness must send the same grid.
- `recipe.samples.max-teacher-tokens` and `max-teacher-prompt-tokens`: fit them to the trainer's
  `seq-length`.
- `recipe.jobs.job-samples`: set it, and Slime's `global-batch-size`, to groups times rollouts.
  Sample the next grid after the new artifact serves.
- `recipe.jobs.success-reward-threshold`: the score of a correct attempt (0.5 by default). `recipe.jobs` also
  chooses the demonstration and the environment feedback ([`SDPODemonstrationSettings`](jobs.py)).
- `recipe.algorithm`: the options of the
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `sdpo-<name>`. SDPO's method is `teacher: self` with `top-k-source: student` and `top-k-distribution: tail`. With
  another value of these, or a `top-k` of 0, the workers run the general hooks of the distillation base.
  `teacher-across-jobs` is on: the EMA teacher moves once per step through the whole run, and each Megatron
  checkpoint also holds its float32 copy, about 32 GB for Qwen3-8B.
- The recipe refuses a `recipe.config.optimization` section.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.global-batch-size`: groups times rollouts. The example sets it from
  `training.config.global_batch_size`.
- `training.options.seq-length`: the longest sequence that trains.
- `training.options`: `attention-dropout: 0` and `hidden-dropout: 0`.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [SciKnowEval and tool use](examples/sciknoweval/README.md#results): one run on Qwen3-8B for each of the five
  tasks of Table 3, to the step that the reference reached in 5 h. Within the steps that the reference reached in
  1 h and 5 h, the mean of the best test avg@16 is 66.0% and 70.6%. The reference code on H100 GPUs gives 67.1%
  and 72.9%, and the paper gives 66.1% and 72.0%.

## Files

Each file holds the part of the method that one service runs:

```text
sdpo/
  __init__.py            exports the recipe, its report and its stages
  recipe.py              SDPORecipe: the class of each step
  report.py              control: SDPOReport, TeacherContextReport with the attempt's step, group and rollout
  samples.py             samples service: one step's reports wait for the complete grid; each attempt is one sample
  jobs.py                samples, the data of a job: one grid, one job; a correct sibling's response goes into the teacher's request
  slime/
    algorithm.py         training service: SDPO's settings; a sample's row holds its teacher sequence and weight
    worker.py            GPU workers: the self-teacher's pass before each step, and the loss of each step
  examples/
    sciknoweval/         the five tasks of Table 3 on Qwen3-8B: four SciKnowEval domains and tool use
```

The tests are in [`tests/recipes/sdpo/`](../../tests/recipes/sdpo/).
