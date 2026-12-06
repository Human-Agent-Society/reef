# OPD

On-policy distillation ([Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/)) trains a
student model on its own responses. A frozen teacher scores each token of each response, so the student moves toward
the teacher without answer labels. The reference implementation is the
[tinker-cookbook distillation recipe](https://github.com/thinking-machines-lab/tinker-cookbook/tree/dfe4d77e8e8c/tinker_cookbook/recipes/distillation)
at `dfe4d77e8e8c`; Reef runs it on Slime.

- **You will:** distil Qwen3-32B into a Qwen3-8B-Base SFT student on math prompts for 55 updates, and score AIME'24.
- **You need:** eight 80 GB GPUs with the Slime GPU environment.

## Requirements

- The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
- Eight 80 GB GPUs for the example.
- One of two teachers:
  - a teacher engine: the `teacher` section starts a frozen SGLang model on its own GPUs. It must use the student's
    tokenizer, and Slime's `rollout-temperature` must be 1;
  - a teacher checkpoint (`recipe.algorithm.teacher-checkpoint`) with the student's architecture, parallel layout and token ids.
- Sequences that fit the teacher's context. A scoring failure stops training before the step.

## Run the example

Download the models, write the chat template and prepare the data as
[OPD on mathematical reasoning](examples/math/README.md#setup-once) says. Then:

```bash
export OPD_MODEL_PATH=/work/models/Qwen3-8B-Base-SFT
export OPD_TEACHER_PATH=/work/models/Qwen3-32B
export OPD_RUN_DIR=/work/opd
recipes/opd/examples/math/run.sh
```

The example writes the AIME'24 scores to `$OPD_RUN_DIR/results`. To check the stack first, set
`OPD_STEPS=1 OPD_EVAL_REPEATS=1`.

## What it trains

The student's weights. Each report references one receipt with an empty `teacher_context`:

```json
{"references": ["<inference receipt>"], "metadata": {"teacher_context": ""}}
```

The teacher scores the student's exact prompt and response token ids. The `opd` loss is the sampled-token reverse
KL between student and teacher, with one optimizer step per batch. A reported score does not enter the loss.

## When to use it

- A larger or better model can score the student, and you have prompts without answers.

To learn from demonstrations, use [SDFT](../sdft/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario)):

- `recipe.algorithm.teacher`: `separate` with a teacher engine (the deployment file's `teacher` section). The engine
  takes the place of `recipe.algorithm.teacher-checkpoint`: set only one of the two.
- `recipe.jobs.job-samples`: set it to Slime's `global-batch-size`. Sample the next batch after the
  new artifact serves.
- `recipe.samples.max-teacher-tokens`: the longest teacher sequence that trains (0, no limit, by
  default).
- `recipe.algorithm`: the options of the
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opd-<name>`. The defaults are the method's ([`OpdSettings`](slime/algorithm.py)). Another divergence changes the
  method, and the workers then run the general hooks of the distillation base.
  - `advantage-clip: 1.0` bounds the teacher-student log-prob difference in the gradient to `[-1, 1]`. It needs the
    default `top-k-distribution: renormalized`.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `teacher.model-path` and `teacher.num-gpus`: the teacher engine.
- `training.options.global-batch-size`: the samples of one optimizer step. The example sets it from
  `training.config.global_batch_size`.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the `teacher` section and the
other keys.

## Results

- [AIME'24](examples/math/README.md#results): one run of 55 updates. Accuracy goes from 41.0% at the SFT checkpoint
  to 52.1%; the teacher scores 80.2%.

## Files

Each file holds the part of the method that one service runs:

```text
opd/
  __init__.py            exports the recipe and its samples stage
  recipe.py              OPDRecipe: the class of each step; the report is TeacherContextReport
  samples.py             control: the student's call, whose rendered sequence the teacher scores
  slime/
    algorithm.py         training service: OPD's settings; a teacher engine scores the batch here
    worker.py            GPU workers: the pass of a teacher checkpoint before each step, and the loss of each step
  examples/
    math/                DeepMath prompts and AIME'24 evaluation through a reef_client driver
```

The tests are in [`tests/recipes/opd/`](../../tests/recipes/opd/).
