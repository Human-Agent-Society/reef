# SDPO on SciKnowEval and tool use

This example trains Qwen3-8B with the [`sdpo` recipe](../../README.md) on one of the five tasks of Table 3 of the SDPO
paper: four SciKnowEval domains and ToolAlpaca tool use. Each step samples 32 questions eight times through Reef and
scores every attempt. Each attempt is distilled toward a teacher that read a correct attempt at the same question.

- **You will:** train the model on one task and get its learning curve: the score of the served model on the test
  split every five steps.
- **You need:** eight GPUs with the GPU environment of
  [Evolve your model](../../../../docs/user-guide/evolve-your-model.rst), Docker for the task container, and `uv`.

The data, the prompts, the scoring rules and the training settings come from the reference implementation
([lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`), which the task image clones. The directory has
the name `sciknoweval`, but it also holds the tool-use task.

## Setup (once)

On the host:

```bash
pip install uv
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
```

## Run

```bash
cd recipes/sdpo/examples/sciknoweval
./run.sh                        # Chemistry
SDPO_TASK=tooluse ./run.sh      # another task of the table in "Choose a task"
```

`run.sh` does these steps:

1. It starts the stack from `serve.yaml` and waits for it. The stack takes eight GPUs: four for the actor and four
   for the serving engines.
2. It mounts `recipe.yaml` on the rollout's scenario (`REEF_SCENARIO`, `sdpo-<task>`, such as `sdpo-chemistry`).
3. It runs the rollout. When the rollout ends, `run.py` prints `rollout ...:` and its rewards.

The state of the run goes to `work/<task>/`. Each task has its own run directory and its own scenario, because a run
directory holds the checkpoints of one training run.

## Choose a task

`SDPO_TASK` chooses the task. The default is `chemistry`.

| `SDPO_TASK` | Task | Training / test questions | Qwen3-8B before training |
| --- | --- | --- | --- |
| `chemistry` | SciKnowEval Chemistry | 1890 / 210 | 41.2% |
| `physics` | SciKnowEval Physics | 720 / 80 | 59.2% |
| `biology` | SciKnowEval Biology | 450 / 50 | 30.8% |
| `material` | SciKnowEval Materials | 841 / 94 | 58.9% |
| `tooluse` | ToolAlpaca tool use | 4046 / 68 | 57.5% |

The last column is the accuracy of the base Qwen3-8B in Table 3 of the paper.

- **SciKnowEval.** A question has four options, and a system prompt asks for the answer letter inside `<answer>` tags.
  An attempt is correct when the letter in its last `<answer>` tags is the dataset's. In Biology, 181 training and 19
  test questions have two options, but their system prompt still says four, as in the reference.
- **Tool use.** A prompt holds the documentation of a tool and a user question in the ReAct format, with no system
  prompt. An attempt is correct when its `Action:` names, as a multiset, and its `Action Input:` objects, merged into
  one, equal those of the dataset. As in the reference, the scorer reads an input only up to its first `}`. It reads a
  name only up to its first character that is not a letter, a digit or `_`. So 204 of the 4046 training targets and 2
  of the 68 test targets cannot score 1.

## The protocol

Each training step:

- samples 32 questions eight times each, at temperature 1, with thinking off;
- takes one optimizer step on the grid at learning rate 1e-5;
- gives the teacher the question with the first correct attempt of another rollout appended. The teacher scores the
  attempt's own tokens. An attempt whose question no other rollout got right stays in the step with weight 0.

The teacher is a copy of the weights that moves 5% toward the policy after every step. The loss is the
Jensen-Shannon divergence over the student's top 100 tokens plus one bucket for the rest of the vocabulary, with
per-token importance weights capped at 2.

Every five steps (`SDPO_EVAL_EVERY`), the test split is scored at temperature 0.6, with `SDPO_EVAL_SAMPLES` samples
per question (16 by default, as in the recorded runs). Evaluation samples are never reported, so they never train.

Each epoch is a new shuffle of the training questions, cut into steps. As in the reference, the last partial step of
each epoch does not train. The schedule runs at most 30 epochs (`SDPO_EPOCHS`). `SDPO_STEPS` sets the most steps; the
recorded runs took from 199 to 281 steps.

## Results

One run per task trained Qwen3-8B with seed 42 on eight H100 GPUs: the actor on four, and four SGLang engines on the
other four. Each run trained the number of steps that the reference SDPO reached in 5 h on the same task, from 199 to
281 steps. The reference code ran on four H100 GPUs, once with SDPO and once with GRPO. Its GRPO runs use learning
rate 1e-6 and mini-batch size 8.

Table 3 of the paper gives the best test avg@16 within 1 h and within 5 h of training. Each cell of this table gives
the 1 h value, then the 5 h value.

| Run | Chemistry | Physics | Biology | Materials | Tool use | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| This example (SDPO), within the reference's steps | 73.3 / 82.0 | 66.0 / 71.7 | 53.9 / 57.8 | 71.9 / 76.9 | 64.7 / 64.7 | 66.0 / 70.6 |
| Reference SDPO on 4 x H100 | 72.8 / 82.3 | 67.4 / 72.7 | 54.9 / 63.6 | 71.7 / 77.2 | 68.9 / 68.9 | 67.1 / 72.9 |
| SDPO in the paper | 73.2 / 80.9 | 66.6 / 75.6 | 50.6 / 56.8 | 72.1 / 78.4 | 68.0 / 68.5 | 66.1 / 72.0 |
| Reference GRPO on 4 x H100 | 66.3 / 78.5 | 62.0 / 72.5 | 55.1 / 69.4 | 76.1 / 81.2 | 63.1 / 68.8 | 64.5 / 74.1 |
| GRPO in the paper | 65.9 / 74.5 | 63.8 / 72.7 | 35.1 / 59.9 | 74.3 / 77.1 | 64.9 / 67.7 | 60.8 / 70.4 |
| Steps of the reference SDPO in 1 h / 5 h | 49 / 263 | 48 / 255 | 52 / 281 | 51 / 236 | 51 / 199 | |

The reference updates the weights of its engines in memory. A step of this example takes about 12 minutes. So the
first row takes the best value up to the step that the reference SDPO reached in the same time on the same task: it
compares steps, not hours. The last row gives these steps.

![Test avg@16 against training steps on the five tasks, for this example, the reference SDPO and the reference GRPO](results/2026-12-05-table3-qwen3-8b/learning_curves.png)

[`learning_curves.json`](results/2026-12-05-table3-qwen3-8b/learning_curves.json) holds the values of the figure.

Over the whole curves, this example is close to the reference SDPO in Chemistry, Physics and Materials. On the steps
that both runs evaluated, from step 5, its mean test avg@16 is 0.5, 1.1 and 0.7 points lower. In Biology it is 2.6
points lower, and in Tool use it is 4.0 points higher. After step 200 in Materials, this example is between 67.0 and
70.7, and the reference between 72.3 and 77.2.

The best values differ more in Biology (57.8 against 63.6) and Tool use (64.7 against 68.9). These test sets have 50
and 68 questions, and a best value is one evaluation. The reference's 63.6 in Biology is at step 255, between 57.1
and 58.2. In Tool use, both SDPO runs peak early and then fall: this example from 64.7 at step 25 to 46.0 at step
195, and the reference from 68.9 at step 35 to 36.3 at step 195.

Within 5 h, the reference GRPO scores higher than the reference SDPO in Biology and Materials, and in the mean (74.1
against 72.9). It also scores higher than the paper's GRPO in Biology and Materials, at 1 h and at 5 h.

## Files

```text
run.sh                          starts the Reef stack and runs the rollout
run.py                          runs the Harbor task under the harness through reef-eval
harness/agent.py                runs the stage in the task container
harbor/
  instruction.md                what the task trains
  task.toml                     timeouts and resource limits
  environment/
    Dockerfile                  clones the reference at its pin and installs reef-client
    docker-compose.yaml         names the host for the task container
    tasks.py                    the five tasks: their splits, their prompts and their scorers
    sampling.py                 the Reef calls: the question order, training samples, evaluation, the wait
    stage.py                    the runner: samples each grid, reports it, waits, evaluates
  tests/grade.py                the verifier: the last test score from the runner's curve
serve.yaml                      the training stack: Qwen3-8B on four GPUs
recipe.yaml                     the sdpo recipe, which run.sh mounts on the rollout's scenario
results/                        the learning curves of the five recorded runs
```
