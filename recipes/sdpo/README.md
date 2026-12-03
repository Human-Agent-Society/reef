# SDPO

Self-Distillation Policy Optimization ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)) samples each question
several times and makes the correct attempts teachers for the others. The reference implementation is
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`.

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
for the rest of the vocabulary. At each token, the divergence is multiplied by `min(p / q, 2)`. `p` is the token's
probability under the trained weights, and `q` its probability when serving sampled it, as in the reference's
truncated importance sampling. One complete grid is one job and one optimizer step. An attempt without a correct
sibling has weight 0, but stays in the step's mean.

## When to use it

- Each question gets several scored attempts, and some of them succeed.

For one scored attempt per prompt, use [SAO](../sao/README.md). To learn from demonstrations, use
[SDFT](../sdft/README.md).

## Requirements

- The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
- Docker and `uv` on the host: the example's stage runs in a task container.
- Eight GPUs for the example: four train and four serve.

## Run the example

```bash
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
cd recipes/sdpo/examples/sciknoweval
./run.sh
```

[SDPO on SciKnowEval and tool use](examples/sciknoweval/README.md) samples 32 questions eight times per step and
scores the test split every five steps. `SDPO_TASK` chooses one of the five tasks of Table 3 of the paper; `chemistry`
is the default. `SDPO_STEPS=2 ./run.sh` checks the stack.

## Configuration

- `recipe.samples.groups-per-step` and `rollouts-per-group`: the grid (32 by 8 by default).
  The harness must send the same grid.
- `recipe.samples.max-teacher-tokens` and `max-teacher-prompt-tokens`: fit them to the trainer's
  `seq-length`.
- `recipe.jobs.job-samples`: set it, and Slime's `global-batch-size`, to groups times rollouts.
  Sample the next grid after the new artifact serves.
- `recipe.jobs.success-reward-threshold`: the score of a correct attempt (0.5 by default). `recipe.jobs` also
  chooses the demonstration and the environment feedback ([`SDPODemonstrationSettings`](jobs.py)).
- `recipe.algorithm`: the options of the
  [distillation base](../../reef/train/slime_backend/distill/algorithm.py), each the Slime flag `sdpo-<name>`.
  SDPO's method is `teacher: self` with `top-k-source: student` and `top-k-distribution: tail`. With another
  value of these, or a `top-k` of 0, the workers run the general hooks of the distillation base.
  `teacher-across-jobs` is on: the EMA teacher moves once per step through the whole run, and each Megatron
  checkpoint also holds its float32 copy, about 32 GB for Qwen3-8B.
- `training.options`: `attention-dropout: 0` and `hidden-dropout: 0`. The recipe refuses an `optimization` section.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [SciKnowEval and tool use](examples/sciknoweval/README.md#results): one 60-step run on Qwen3-8B for each of the
  five tasks of Table 3. Within the steps that the reference reached in 1 h, the mean of the best test avg@16 is
  66.0%. The reference code on H100 GPUs gives 67.1%, and the paper gives 66.1%.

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
