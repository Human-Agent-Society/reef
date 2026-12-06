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
per question (16 by default; the recorded run used eight). Evaluation samples are never reported, so they never
train.

Each epoch is a new shuffle of the training questions, cut into steps. As in the reference, the last partial step of
each epoch does not train. The schedule runs at most 30 epochs (`SDPO_EPOCHS`). `SDPO_STEPS` sets the most steps; the
recorded run took 100 steps.

## Results

![Test avg@8 against optimizer steps](results/2026-09-28-chemistry-qwen3-8b/learning_curve.png)

One run of 100 steps with seed 42. The actor and the serving engines ran on
separate GPUs. The run is older than the EMA teacher across jobs and the
sampler's importance weights: its teacher restarted from the policy's weights
at each step, and its importance weights used the actor's own log-probabilities.

Test accuracy goes from 41.2% to 66.2% in 15 steps and to 74.4% at step 75.
It stays between 72% and 74% from step 40 on and ends at 71.7%.

The rollouts stay diverse and the answer format holds through the run. A
question seen a second time is answered as well as the rest of the grid, so
the gain is not memorization. Responses shorten from 471 to 216 tokens on the
test split, and the model answers A less often than the split does.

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
results/                        the learning curve of the recorded run
```
