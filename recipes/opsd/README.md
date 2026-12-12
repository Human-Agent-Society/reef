# OPSD

On-Policy Self-Distillation with a hint and an anchor trains the served model on its own attempts at scored tasks.
A stronger model writes a hint for each task before training. A failed attempt then distils the same model with
the hint in its prompt, and a solved attempt distils the weights of the start, so the model keeps what it could do
already. The method follows On-Policy Self-Distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)),
whose teacher reads a reference solution. It is Slime's built-in `opsd` algorithm, and this directory holds its
examples.

- **You will:** train all the weights of Qwen3.5-9B for five steps on shop bills, with hints that a stronger
  model wrote.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst), as the `reef`
    image (`docker/Dockerfile.reef`).
  - Two GPUs for the example: one trains and one serves. The optimizer state stays in host memory.
  - An OpenAI-compatible endpoint of a stronger model, to write the hints.
  - One chat template for serving and training.
- **Time:** not measured.

## Run the example

```bash
hf download Qwen/Qwen3.5-9B --local-dir ~/models/Qwen3.5-9B
cd recipes/opsd/examples/quickstart
python write_hints.py --url <the stronger model's endpoint> --model <its name> --out work/hints.json
reef serve -c serve.yaml
reef scenario mount opsd-quickstart recipe.yaml
python client.py
```

`write_hints.py` prints, for each task, whether it has a hint. `client.py` prints the loss and the share of solved
attempts of each step.

## Terminal tasks

`examples/terminal` trains the same model on whole attempts at Harbor terminal tasks. The served model works on
each task with mini-swe-agent, without a hint, and the task's own tests score the attempt. One attempt of many
calls is one sample, and every reply of it trains. Each step trains 16 failed and 16 solved attempts.

You bring the task directories and a file of task names. The example needs Docker for the task containers and the
`mini-swe-agent` package, version 2. It runs in two stages, and each stage has its own deployment file, so each
can use every GPU of the host.

**Stage 1: the hinter writes the hints.** The `hinter` section of `serve-hinter.yaml` starts one engine of the
hint model on each GPU. `hint_tasks.py` lets the hinter attempt each task as the student will, and then asks it for
a hint from its own solved attempt. A hint is prose: the check refuses a code block and any line of the attempt's
commands. A task that the hinter does not solve gets no hint and does not train.

```bash
export OPSD_RUN_DIR=<a directory for the run>
export OPSD_HINTER_MODEL=~/models/Qwen3.6-27B OPSD_HINTER_GPUS=2
cd recipes/opsd/examples/terminal
reef serve -c serve-hinter.yaml
python hint_tasks.py --tasks-root <task directories> --task-list <names> \
    --hinter-url http://127.0.0.1:30100 http://127.0.0.1:30101 \
    --work-dir $OPSD_RUN_DIR/hints --out $OPSD_RUN_DIR/hints.json
```

Stop that deployment before the next one starts.

**Stage 2: the student trains.** No hinter runs in this stage. `run.py` reads the hints of stage 1, and the hint of
a task reaches only the teacher of a failed attempt at it.

```bash
export OPSD_MODEL_PATH=~/models/Qwen3.5-9B OPSD_ROLLOUT_GPUS=1 OPSD_GPUS=2
reef serve -c serve.yaml
reef scenario mount opsd-terminal recipe.yaml
python run.py --tasks-root <task directories> --task-list <names> --hints $OPSD_RUN_DIR/hints.json \
    --work-dir $OPSD_RUN_DIR/run
```

The hinter is not Reef's `teacher` section. Every distillation job of a deployment reads the teacher engine. No
job reads a hinter: the teacher of OPSD is the student's own weights, and the hinter only writes text.

A chat template can leave the thinking of earlier turns out of a later prompt. Qwen3.5's template does so after
each new user message, such as the agent's note about a wrong tool call. Such an attempt is not one sequence, and
it does not train: the job's `unrenderable_samples` counts it. To train these attempts, serve and train a copy of
the model directory whose `chat_template.jinja` writes the thinking of every turn.

`run.py` writes one line for each attempt and one for each step. After a stop, `--first-step <n>` goes on with
step `n` on the scenario's current version, while the Reef server still runs. The recipe file sets `training-mode: manual`:
`run.py` asks for each job and names its samples, so each step has the same count of failed and of solved
attempts. The attempts go on while a job trains.

## What it trains

The served model's weights. Each report references the last receipt of one attempt, and gives the attempt's score
and the hint of its task:

```json
{"references": ["<inference receipt>"], "score": 0.0, "metadata": {"teacher_context": "<hint>"}}
```

The score selects the teacher of the attempt:

- A failed attempt with a hint: the teacher is the model with the hint after the task in its prompt. It is a copy
  of the weights that moves 1% toward the policy after each step. The sample has the weight 1.
- A solved attempt: the teacher is the weights of the start on the student's own sequence, without the hint. The
  sample has the weight `anchor-weight`, 0.1 by default.
- A failed attempt without a hint has the weight 0.

Reef starts new workers for each job, from the checkpoint of the job before. So both teachers come from files:

- The weights of the start are the model of the scenario, which each job's workers load.
- The copy that moves is kept in `opsd-self-teacher/` beside the Megatron checkpoints. Each job's workers read
  it, move it once, and write it again. It is a float32 copy of all the weights.

The `opsd` loss is the forward KL from the teacher to the student at each token that the student sampled. By
default each distribution is its probabilities at the teacher's 64 highest ids, plus one bucket for the rest.

OPSD has no recipe class. The recipe file names Reef's `WeightTrainingRecipe` with these parts, which ship with
Reef:

- `report: reef.core.reports:TeacherContextReport`: a report holds the score and the hint.
- `pipeline.samples.module: reef.samples.distill:HintSamples`: each report becomes one sample, and its score
  selects the teacher's request and the sample's weight.
- `recipe.config.job-parameters.objective: opsd`: Slime's built-in `opsd` algorithm trains each job.

## When to use it

- The tasks have a score, the model fails a part of them, and a stronger model can solve them and write a hint.
- The model must not lose the tasks that it solves already.

Use another algorithm for other feedback:

- A demonstration of the response for each call, without scores: [SDFT](../sdft/README.md).
- Several scored attempts at each question, without a stronger model: [SDPO](../sdpo/README.md).
- A stronger model that scores the student's tokens directly: [OPD](../opd/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.jobs.job-samples`: the samples of one job. Set it to Slime's `global-batch-size`.
  Sample again after the new artifact serves: an older attempt does not train.
- `recipe.samples.anchor-weight`: the weight of a solved attempt. 0 leaves the solved attempts without a target.
- `recipe.samples.success-reward-threshold`: an attempt at or above this score is solved.
- `recipe.samples.context-template`: the hint block of the teacher prompt
  ([`HintSettings`](../../reef/samples/distill.py)).
- `recipe.samples.insert-before`: a text of the first user message. The hint block goes before it, so the hint
  follows the task when an agent's own instructions come after the task. Empty puts the block at the end.
- `recipe.samples.accept-multi-turn-policy-samples`: train every reply of an attempt of several calls. The chat
  template must render each call as a prefix of the next one. Else the attempt does not train.
- `recipe.samples.max-teacher-tokens`: set it to the trainer's `seq-length`.
- `recipe.config.job-parameters.algorithm_options`: the options of the `opsd` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opsd-<name>`.
  - `teacher-update-rate`: the rate at which the self-teacher follows the policy. 0 keeps the weights of the start.
  - `top-k` and `top-k-distribution`: the ids on which the loss compares the two distributions.
  - `anchor-checkpoint`: the weights that score the solved attempts. Empty selects the model of the scenario.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job.
  - `calculate-per-token-loss`: divide the loss by the trained tokens of the step, so a long attempt counts by its
    tokens.
  - `rollout-temperature`: the loss divides the logits of both models by it. Set 1 to compare the distributions
    as they are.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.seq-length`: the longest sequence that trains.
- `training.options.log-probs-chunk-size`: the rows of one block of the loss and of the teachers' passes. With the
  top-K representation the model hands out its logits in the dtype of the weights, and each block is converted to
  float32 by itself. A long attempt then needs about 1 MB of GPU memory for each token with bf16 weights, for the
  logits and their gradient, and the memory of one block. With `top-k: 0` the logits are float32.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the keys of `HintSamples` and
the other keys.

Each worker keeps two more copies of the weights in host memory: the self-teacher, with a float32 accumulator, and
the anchor.

A job of one optimizer step has a fixed cost: the workers start, load the checkpoint with the optimizer state,
and save it again. With Qwen3.5-9B this cost was several minutes for each job in a first run, more than the step
itself.

## Results

No measured results.

## Files

The directory holds the example and its files:

```text
opsd/
  examples/
    quickstart/
      serve.yaml         two GPUs: one trains and one serves
      recipe.yaml        the opsd algorithm, HintSamples and the training hyperparameters
      tasks.py           the tasks and the score of a reply
      write_hints.py     before training: a stronger model solves each task and writes its hint
      client.py          the loop: attempt, score, report with the hint, wait for the new version
    terminal/
      serve-hinter.yaml  stage 1: the engines of the hinter, and nothing else
      hint_tasks.py      stage 1: the hinter attempts each task and writes its hint
      serve.yaml         stage 2: one GPU trains, and the others serve the attempts
      recipe.yaml        whole attempts as samples, the hint after the task, jobs on request
      mini_agent.py      mini-swe-agent as a Harbor agent that runs outside the task container
      run.py             the loop: attempts at tasks, 16 failed and 16 solved for each step, one job a step
```

The code ships with Reef, one file for each service that runs a part:

- [`reef/deploy/hinter.py`](../../reef/deploy/hinter.py): deployment, the `hinter` section: the engines of the
  hint model, which `reef serve` starts and stops.
- [`reef/samples/distill.py`](../../reef/samples/distill.py): samples service, `HintSamples`.
- [`reef/train/slime_backend/objectives/opsd/algorithm.py`](../../reef/train/slime_backend/objectives/opsd/algorithm.py):
  training service: every job trains; OPSD's settings; a sample's row holds its teacher sequence and its weight.
- [`reef/train/slime_backend/objectives/opsd/worker.py`](../../reef/train/slime_backend/objectives/opsd/worker.py):
  GPU workers: the two teachers' passes before each step, the kept copy of the self-teacher, and the KL loss of
  each step, computed in blocks of rows.

The tests are in [`tests/slime_backend/test_opsd_pipeline.py`](../../tests/slime_backend/test_opsd_pipeline.py),
[`tests/slime_backend/test_opsd_worker.py`](../../tests/slime_backend/test_opsd_worker.py) and, for the example,
[`tests/recipes/opsd/`](../../tests/recipes/opsd/). The `hinter` section's tests are in
[`tests/deploy/test_hinter_deploy.py`](../../tests/deploy/test_hinter_deploy.py).
