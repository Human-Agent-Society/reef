# OPSD

On-Policy Self-Distillation with a hint and an anchor trains the served model on its own attempts at scored tasks.
A stronger model writes a hint for each task before training. A failed attempt then distils the same model with
the hint in its prompt, and a solved attempt distils the weights of the start, so the model keeps what it could do
already. The method follows On-Policy Self-Distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)),
whose teacher reads a reference solution. It is Slime's built-in `opsd` algorithm, and this directory holds its
examples.

- **You will:** train Qwen2.5-1.5B-Instruct for five steps on shop bills, with hints that a stronger model wrote.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst), as the `reef`
    image (`docker/Dockerfile.reef`).
  - Two GPUs for the example: one trains and one serves.
  - An OpenAI-compatible endpoint of a stronger model, to write the hints.
  - One chat template for serving and training.
- **Time:** not measured. The example has not run on GPUs yet.

## Run the example

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
cd recipes/opsd/examples/quickstart
python write_hints.py --url <the stronger model's endpoint> --model <its name> --out work/hints.json
reef serve -c serve.yaml
reef scenario mount opsd-quickstart recipe.yaml
python client.py
```

`write_hints.py` prints, for each task, whether it has a hint. `client.py` prints the loss and the share of solved
attempts of each step.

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
- `recipe.samples.accept-multi-turn-policy-samples`: train every reply of an attempt of several calls. The chat
  template must render each call as a prefix of the next one. Else the attempt does not train.
- `recipe.samples.max-teacher-tokens`: set it to the trainer's `seq-length`.
- `recipe.config.job-parameters.algorithm_options`: the options of the `opsd` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opsd-<name>`.
  - `teacher-update-rate`: the rate at which the self-teacher follows the policy. 0 keeps the weights of the start.
  - `top-k` and `top-k-distribution`: the ids on which the loss compares the two distributions.
  - `anchor-checkpoint`: the weights that score the solved attempts. Empty keeps a copy of the weights that the
    worker starts with. Name the base model when a run restarts from a trained checkpoint.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job.
  - `calculate-per-token-loss`: divide the loss by the trained tokens of the step, so a long attempt counts by its
    tokens.
  - `rollout-temperature`: the loss divides the logits of both models by it. Set 1 to compare the distributions
    as they are.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.seq-length`: the longest sequence that trains.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the keys of `HintSamples` and
the other keys.

Each worker keeps two more copies of the weights in host memory: the self-teacher, with a float32 accumulator, and
the anchor.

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
```

The code ships with Reef, one file for each service that runs a part:

- [`reef/samples/distill.py`](../../reef/samples/distill.py): samples service, `HintSamples`.
- [`reef/train/slime_backend/objectives/opsd/algorithm.py`](../../reef/train/slime_backend/objectives/opsd/algorithm.py):
  training service: every job trains; OPSD's settings; a sample's row holds its teacher sequence and its weight.
- [`reef/train/slime_backend/objectives/opsd/worker.py`](../../reef/train/slime_backend/objectives/opsd/worker.py):
  GPU workers: the two teachers' passes before each step, and the KL loss of each step.

The tests are in [`tests/slime_backend/test_opsd_pipeline.py`](../../tests/slime_backend/test_opsd_pipeline.py),
[`tests/slime_backend/test_opsd_worker.py`](../../tests/slime_backend/test_opsd_worker.py) and, for the example,
[`tests/recipes/opsd/`](../../tests/recipes/opsd/).
