# SDPO on SciKnowEval Chemistry

This example trains Qwen3-8B on the Chemistry split of SciKnowEval with the [`sdpo` algorithm](../../README.md). Each
step samples 32 questions eight times through Reef and scores every attempt. Each attempt is distilled toward a
teacher that read a correct attempt at the same question.

- **You will:** train the model and get its learning curve: the score of the served model on the test split every
  five steps.
- **You need:** eight GPUs with the
  [Reef GPU image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the [command for recipe rounds](../../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
  Docker for the task container and for the rounds of the recipe, and `uv`.

The data, the prompts, the scoring rule and the training settings come from the reference implementation
([lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`), which the task image clones.

## Setup (once)

On the host:

```bash
pip install uv
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
```

## Run

```bash
cd recipes/sdpo/examples/sciknoweval
./run.sh
```

`run.sh` does these steps:

1. It starts the stack from `serve.yaml` and waits for it. The stack takes eight GPUs: four for the actor and four
   for the serving engines.
2. It runs the recipe directory [`recipes/sdpo/recipe`](../../recipe) on the rollout's scenario (`REEF_SCENARIO`,
   `sdpo-chemistry`), with the Slime job options of `config.json`.
3. It runs the rollout. When the rollout ends, `run.py` prints `rollout ...:` and its rewards.

The state of the run goes to `work/`.

The service token stays on the host. The task container gets a
[client token](../../../../docs/user-guide/production.rst#give-a-client-a-token), which opens only the calls, reports
and reads of the run's scenario.

Each round of the recipe runs in a Docker container on the host, and reaches Reef at `SDPO_RECIPE_API_URL`
(`http://host.docker.internal:28902` by default). On Linux, Docker does not give the host this name in a round's
container. Set the variable to an address of the host that the container reaches, such as the address of Docker's
bridge:

```bash
SDPO_RECIPE_API_URL=http://172.17.0.1:28902 ./run.sh
```

These environment variables change the run:

| Variable | Default | Meaning |
| --- | --- | --- |
| `REEF_SCENARIO` | `sdpo-chemistry` | The scenario of the run. |
| `SDPO_MODEL_PATH` | `~/models/Qwen3-8B` | The directory of the model. |
| `SDPO_RUN_DIR` | `./work` | The state, the logs and the results of the run. |
| `SDPO_RECIPE_API_URL` | `http://host.docker.internal:28902` | The address at which a round's container reaches Reef. |
| `SDPO_STEPS` | `0`, the whole schedule | The most steps. |
| `SDPO_EPOCHS` | `30` | The most passes over the training split. |
| `SDPO_TRAINING_HOURS` | `0`, no limit | Stop at the first evaluation after this much training time. |
| `SDPO_SEED` | `42` | The seed of the order of the questions. |
| `SDPO_EVAL_EVERY` | `5` | Score the test split every so many steps. |
| `SDPO_EVAL_SAMPLES` | `16` | The samples of each test question. |

`SDPO_GROUPS_PER_STEP` and `SDPO_ROLLOUTS_PER_GROUP` (32 and 8) set the grid of the client. When you change them, change
`groups_per_step`, `rollouts_per_group` and Slime's `global-batch-size` in `config.json` to match.

A scenario keeps the weights that it trained, and a recorded run with the same scenario and settings is skipped. So give
a new run a new `REEF_SCENARIO`.

## The protocol

The split has 1890 training questions and 210 test questions. A question has four options and a system prompt that
asks for the answer letter inside `<answer>` tags. An attempt is correct when the letter in its last `<answer>` tags
is the dataset's.

Each training step:

- samples 32 questions eight times each, at temperature 1, with thinking off;
- takes one optimizer step on the grid at learning rate 1e-5;
- gives the teacher the question with the first correct attempt of another rollout appended. The teacher scores the
  attempt's own tokens. An attempt whose question no other rollout got right stays in the step with weight 0.

The teacher is a copy of the weights that each job starts with. It moves 5% toward the policy after each step of a
job, and a job here is one step, so each step's teacher has the student's weights. The loss is the
Jensen-Shannon divergence over the student's top 100 tokens plus one bucket for the rest of the vocabulary, with
per-token importance weights capped at 2.

Every five steps (`SDPO_EVAL_EVERY`), the test split is scored at temperature 0.6, with `SDPO_EVAL_SAMPLES` samples
per question (16 by default; the recorded run used eight). Evaluation samples are never reported, so they never
train.

The schedule runs at most 30 epochs (`SDPO_EPOCHS`). `SDPO_STEPS` sets the most steps; the recorded run
took 100 steps.

## Results

![Test avg@8 against optimizer steps](results/2026-09-28-chemistry-qwen3-8b/learning_curve.png)

One run of 100 steps with seed 42. This run used an earlier form of the recipe, a recipe file, with the same
settings. The recipe directory did not run this example yet. The actor and the serving engines ran on
separate GPUs.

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
harness/recipe_run.py           ends the trial when the recipe stops or its training fails
harbor/chemistry/
  instruction.md                what the task trains
  task.toml                     timeouts and resource limits
  environment/
    Dockerfile                  clones the reference at its pin and installs reef-client
    docker-compose.yaml         names the host for the task container
    chemistry.py                the split, the prompts, the scorer and the Reef calls
    stage.py                    the runner: samples each grid, reports it, waits, evaluates
  tests/grade.py                the verifier: the last test score from the runner's curve
serve.yaml                      the training stack: Qwen3-8B on four GPUs
config.json                     the config of the recipe's run: Slime's options of each job
results/                        the learning curve of the recorded run
```
