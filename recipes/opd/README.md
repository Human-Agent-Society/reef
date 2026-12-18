# OPD

On-policy distillation ([Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/)) trains a
student model on its own responses. A frozen teacher scores each token of each response, so the student moves toward
the teacher without answer labels. The reference implementation is the
[tinker-cookbook distillation recipe](https://github.com/thinking-machines-lab/tinker-cookbook/tree/dfe4d77e8e8c/tinker_cookbook/recipes/distillation)
at `dfe4d77e8e8c`; Reef runs it on Slime.

- **You will:** distil Qwen3-32B into a Qwen3-8B-Base SFT student on math prompts for 55 updates, and score AIME'24.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Eight 80 GB GPUs for the example.
  - One of two teachers:
    - a teacher engine: the `teacher` section starts a frozen SGLang model on its own GPUs. It must use the student's
      tokenizer, and Slime's `rollout-temperature` must be 1;
    - a teacher checkpoint (the algorithm option `teacher-checkpoint`) with the student's architecture, parallel
      layout and token ids.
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

Set `return_token_ids: true` on the student's training requests, as the math example does. The teacher then scores
the exact prompt and reply IDs, including any sampled stop token. A reply cut short by the token limit trains on
the sampled prefix. Reef skips samples with missing or invalid IDs and counts them in `unrenderable_samples`.
Calls that omit this option still use the model's chat template.

The `opd` loss is the sampled-token reverse KL between student and teacher, with one optimizer step per batch.
A reported score does not enter the loss.

OPD has no recipe class. The recipe file names Reef's `WeightTrainingRecipe` with these parts, which ship with Reef:

- `report: reef.core.interfaces:TeacherContextReport`: a report names one model call.
- `pipeline.samples.module: reef.samples.interfaces:StudentSequenceSamples`: each report becomes one sample, and the
  teacher reads the student's own sequence.
- `recipe.config.job-parameters.objective: opd`: Slime's built-in `opd` algorithm trains each job.

## When to use it

- A larger or better model can score the student, and you have prompts without answers.

To learn from demonstrations, use [SDFT](../sdft/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.config.job-parameters.algorithm_options.teacher`: `separate` with a teacher engine (the deployment file's
  `teacher` section). The engine takes the place of the `teacher-checkpoint` option: set only one of the two.
- `recipe.jobs.job-samples`: set it to Slime's `global-batch-size`. Sample the next batch after the
  new artifact serves.
- `recipe.samples.max-teacher-tokens`: the longest teacher sequence that trains (0, no limit, by
  default).
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job. `global-batch-size` is the
  samples of one optimizer step (256 in the example).
- `recipe.config.job-parameters.algorithm_options`: the options of the `opd` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opd-<name>`. The defaults are the method's
  ([`OpdSettings`](../../reef/train/slime_backend/objectives/opd/algorithm.py)). Another divergence changes the
  method, and the workers then run the general hooks of the distillation base.
  - `advantage-clip: 1.0` bounds the teacher-student log-prob difference in the gradient to `[-1, 1]`. It needs the
    default `top-k-distribution: renormalized`.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `teacher.model-path` and `teacher.num-gpus`: the teacher engine.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the `teacher` section and the
other keys.

## Results

- [AIME'24](examples/math/README.md#results): one run of 55 updates. Accuracy goes from 41.0% at the SFT checkpoint
  to 52.1%; the teacher scores 80.2%.

## Files

The directory holds the example and its recipe file:

```text
opd/
  examples/
    math/                DeepMath prompts and AIME'24 evaluation through a reef_client driver
```

The code ships with Reef, one file for each service that runs a part:

- [`reef/samples/distill.py`](../../reef/samples/distill.py): samples service, `StudentSequenceSamples`: the
  student's call, whose sequence the teacher scores.
- [`reef/train/slime_backend/objectives/opd/algorithm.py`](../../reef/train/slime_backend/objectives/opd/algorithm.py):
  training service: OPD's settings; a teacher engine scores the batch here.
- [`reef/train/slime_backend/objectives/opd/worker.py`](../../reef/train/slime_backend/objectives/opd/worker.py):
  GPU workers: the pass of a teacher checkpoint before each step, and the loss of each step.

The tests are in [`tests/slime_backend/test_opd_pipeline.py`](../../tests/slime_backend/test_opd_pipeline.py),
[`tests/slime_backend/test_opd_worker.py`](../../tests/slime_backend/test_opd_worker.py) and, for the example,
[`tests/recipes/opd/`](../../tests/recipes/opd/).
