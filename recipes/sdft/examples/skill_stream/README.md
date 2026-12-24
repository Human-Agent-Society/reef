# SDFT on a skill stream

This example reproduces the sequential experiment in Figure 3 of
[Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897). One model learns Tool Use first
and Science Q&A second, and both skills are scored during both stages. A drop in the skill that is not in training
is forgetting.

- **You will:** train Qwen2.5-7B-Instruct with the [`sdft` algorithm](../../README.md) on the two stages. The recorded
  run compares it with an SFT control on the same demonstrations.
- **You need:** eight GPUs, Docker, the
  [Reef GPU image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training)
  with the tag `reef`, and `uv` on the host.

## Setup (once)

On the host:

```bash
pip install uv
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
```

## Run

```bash
cd recipes/sdft/examples/skill_stream
./run.sh   # Tool Use for 252 steps and then Science Q&A for 167
```

Each stage runs as a [reef-eval](https://github.com/Human-Agent-Society/reef-eval) rollout. `run.py` prints the
rewards of each stage when it ends, as `[<stream> <position>] <task>: {...}`.

The run reads these environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `REEF_IMAGE` | `reef` | The stack image. |
| `MODEL_DIR` | `~/models` | The directory of the model. |
| `RUN_DIR` | `./work` | The Lab store and the checkpoints of each stage. |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3,4,5,6,7` | The eight GPUs of the stack. |
| `REEF_PORT` | `28902` | The host port of the stack. |
| `SDFT_STEPS` | the whole stage | The most steps of each stage. |

`run.py` takes `--stream` and `--seed`. The stream names the run in the Lab store:

- A recorded stage is skipped, so a stream that crashed continues where it stopped. A new name starts over.
- A stage that failed is recorded too. `run.py` then stops, and asks for a new `--stream` name.
- The stream also names the stack, so two streams can run side by side on different GPUs and ports.

## The protocol

The data comes from the reference implementation
([idanshen/Self-Distillation](https://github.com/idanshen/Self-Distillation) at `d77573212fa0`).

- **Tool Use** is ToolAlpaca, with 4046 training prompts and 97 test prompts. Each prompt holds a tool's
  documentation and a user request in the ReAct format. The demonstration is the dataset's golden response. A test
  answer is correct when its API call equals the golden call.
- **Science Q&A** is the Chemistry L-3 subset of SciKnowEval, with 2674 training prompts and 507 test prompts. Each
  prompt is a four-option question. The demonstration is GPT-4o's response. A test answer is correct when the text
  in its last `<answer>` tag matches exactly.

The training settings are the ones that the authors gave for this experiment in issue 9 of the reference:

- Learning rate 1e-5, with 10 warmup steps and a cosine schedule over the stage.
- Each step takes 32 prompts, with one on-policy sample per prompt. A stage runs for two epochs.
- The loss is the forward KL, with truncated importance sampling capped at 2. It skips the first three response
  tokens.
- The teacher is a frozen copy (EMA=0) of the stage's initial weights (the algorithm option `teacher-update-rate: 0`).
  With a non-zero EMA, we saw SDFT training collapse as the model drifted.

How a run goes:

- The task's containers get a [client token](../../../../docs/user-guide/production.rst#give-a-client-a-token) of the
  stage's scenario. The service token stays in the stack and in `run.py`.
- `run.py` starts each stage from the previous stage's HF export. The first stage starts from the base model.
- The stack uses eight GPUs: four for the actor and four for the serving engines.
- `stage.py` sends the 32 prompts of each step through Reef, and reports each demonstration as the report's
  `teacher_context`. It waits for the training step before it samples again, so every sample is on policy.
- A judge scores the served model on both test splits before the first step, every ten steps, and after the last
  step.

## Results

![Both skills' test accuracy against gradient steps for SDFT and the SFT control](results/2026-09-19-skill-stream-qwen2.5-7b/learning_curve.png)

The figure shows one run of each method on Qwen2.5-7B-Instruct.
The curves follow the Science Q&A stage through step 120.

Tool Use training comes first and both methods learn it to about the same
level. SFT pushes Science Q&A below the base model and SDFT does not. SFT's
Science Q&A score falls from 32% to 28% while SDFT's rises from 30% to 36%.

Science Q&A training comes second and both methods learn the new skill. SDFT
forgets only a little Tool Use and goes from 67% to 61%. SFT forgets much
more and goes from 70% to 56%.

## Files

```text
run.py                runs the two stages in order and starts each one from the previous stage's weights
harness/agent.py      the Harbor agent that runs the stage runner in the task container
harbor/tooluse/       the Tool Use stage
harbor/science/       the Science Q&A stage
  environment/
    skills.py         the two datasets with their scorers and the Reef calls
    stage.py          the stage runner that samples 32 prompts and reports them and waits for the training step
    score.py          scores the served model on both test splits
    judge_server.py   the reef-eval template judge
  tests/grade.py      the verifier that returns the judge's final score
serve.yaml            the training stack config
recipe.yaml           the recipe file of the sdft algorithm, which run.py mounts on each stage's scenario
docker-compose.yaml   the stack in the reef image on eight GPUs
run.sh                checks the setup and runs run.py
results/              the learning curve of the recorded run
```
