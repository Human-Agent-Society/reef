# SDPO on SciKnowEval and tool use

This example trains Qwen3-8B with the `sdpo` recipe (`recipes/sdpo/`) on one
of the five tasks of Table 3 of the SDPO paper. The tasks are four
SciKnowEval domains and ToolAlpaca tool use. Each step samples 32 questions eight times
through Reef and scores every attempt. An attempt is distilled toward a
teacher that read a correct attempt at the same question. Every five steps
the served model is scored on the test split and that series is the learning
curve.

The data, the prompts, the scoring rules and the training settings come from
the reference implementation ([lasgroup/SDPO](https://github.com/lasgroup/SDPO)
at `7c457fc1b1f6`), which the task image clones. The directory has the name
`sciknoweval`, but it also holds the tool-use task.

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
results/                        the learning curves of the five recorded runs
```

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

- **SciKnowEval.** A question has four options, and a system prompt asks for
  the answer letter inside `<answer>` tags. An attempt is correct when the
  letter in its last `<answer>` tags is the dataset's. In Biology, 181
  training and 19 test questions have two options, but their system prompt
  still says four, as in the reference.
- **Tool use.** A prompt holds the documentation of a tool and a user
  question in the ReAct format, with no system prompt. An attempt is correct
  when its `Action:` names, as a multiset, and its `Action Input:` objects,
  merged into one, equal those of the dataset. As in the reference, the
  scorer reads an input only up to its first `}`. It reads a name only up to
  its first character that is not a letter, a digit or `_`. So 204 of the
  4046 training targets and 2 of the 68 test targets cannot score 1.

## The protocol

A step samples 32 questions eight times each at temperature 1 and takes one
optimizer step on the grid at learning rate 1e-5. The teacher reads the
question with the first correct attempt by another rollout appended and
scores the attempt's own tokens. An attempt whose question no other rollout
got right stays in the step with weight 0. The teacher is a copy of the
weights that moves 5% toward the policy after every step. The loss is the
Jensen-Shannon divergence over the student's top 100 tokens plus one bucket
for the rest of the vocabulary, with per-token importance weights capped at
2. Thinking is off.

The test split is scored every five steps at temperature 0.6 with 16
samples per question. Evaluation samples are never reported, so they never
train.

## Setup (once)

The training stack needs the GPU environment described in
[Evolve your model](../../../../docs/user-guide/evolve-your-model.rst). The
task container needs Docker. On the host:

```bash
pip install uv
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
```

## Run

```bash
cd recipes/sdpo/examples/sciknoweval
./run.sh                        # Chemistry
SDPO_TASK=tooluse ./run.sh      # another task of the table above
```

`run.sh` starts the stack from `serve.yaml`, waits for it and runs the
rollout. The stack takes eight GPUs: four for the actor and four for the
serving engines. The run's state goes to `work/<task>/`, and its Reef
scenario is `sdpo-<task>`.

## Results

One run per task trained Qwen3-8B for 60 steps with seed 42 on eight H100
GPUs: the actor on four, and four SGLang engines on the other four. The
reference code ran on four H100 GPUs, once with SDPO and once with GRPO. Its
GRPO runs use learning rate 1e-6 and mini-batch size 8.

Table 3 of the paper gives the best test avg@16 within 1 h and within 5 h of
training. This table gives the 1 h value for each run.

| Run | Chemistry | Physics | Biology | Materials | Tool use | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| This example (SDPO), within the reference's steps | 73.3 | 66.0 | 53.9 | 71.9 | 64.7 | 66.0 |
| Reference SDPO on 4 x H100 | 72.8 | 67.4 | 54.9 | 71.7 | 68.9 | 67.1 |
| SDPO in the paper | 73.2 | 66.6 | 50.6 | 72.1 | 68.0 | 66.1 |
| Reference GRPO on 4 x H100 | 66.3 | 62.0 | 55.1 | 76.1 | 63.1 | 64.5 |
| GRPO in the paper | 65.9 | 63.8 | 35.1 | 74.3 | 64.9 | 60.8 |

The reference updates the weights of its engines in memory, and it reached 48
to 52 steps in 1 h. A step of this example takes about 12 minutes. So the
first row takes the best value up to the step that the reference SDPO reached
in 1 h on the same task: it compares steps, not hours.

![Test avg@16 against training steps on the five tasks, for this example, the reference SDPO and the reference GRPO](results/2026-12-03-table3-qwen3-8b/learning_curves.png)

[`learning_curves.json`](results/2026-12-03-table3-qwen3-8b/learning_curves.json)
holds the values of the figure.

In the four SciKnowEval tasks, this example is within 1.4 points of the
reference SDPO. In Tool use it is 4.2 points lower. There, both SDPO runs
peak and then fall: this example from 64.7 at step 25 to 59.2 at step 60, and
the reference from 68.9 at step 35 to 48.9 at step 60. So the best value in
Tool use is a single peak on 68 test questions.

The reference GRPO on H100 scores higher than the paper's GRPO in Biology
(55.1 against 35.1) and Materials (76.1 against 74.3).
