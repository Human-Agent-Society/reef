# SDFT

Self-Distillation Fine-Tuning ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)) teaches the served model a new
skill from demonstrations, and makes it forget less of its old skills than SFT does. The model trains on its own
responses: the same model, with the demonstration in its prompt, is the teacher. The reference implementation is
[idanshen/Self-Distillation](https://github.com/idanshen/Self-Distillation) at `d77573212fa0`.

- **You will:** train Qwen2.5-7B-Instruct on Tool Use and then on Science Q&A, and score both skills every ten steps.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst), as the `reef`
    image (`docker/Dockerfile.reef`).
  - Docker and `uv` on the host.
  - Eight GPUs for the example: four train and four serve.
  - One chat template for serving and training.

## Run the example

```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
cd recipes/sdft/examples/skill_stream
./run.sh
```

`run.py` prints the rewards of each stage when it ends. To check the stack first, run
`SDFT_STEPS=2 ./run.sh --stream smoke`. [SDFT on a skill stream](examples/skill_stream/README.md) gives the protocol.

## What it trains

The served model's weights. Each report references one receipt and gives a demonstration:

```json
{"references": ["<inference receipt>"], "metadata": {"teacher_context": "<demonstration>"}}
```

The served model that reads the demonstration in its prompt is the teacher. The same model without it is the
student. The `sdft` loss is the forward KL over the whole vocabulary along the student's response. By default the
teacher moves 1% toward the policy after each step. Scores do not enter the loss.

SDFT has no recipe class. The recipe file names Reef's `WeightTrainingRecipe` with these parts, which ship with Reef:

- `report: reef.core.interfaces:TeacherContextReport`: a report holds the demonstration.
- `pipeline.samples.module: reef.samples.interfaces:DemonstrationSamples`: each report becomes one sample, and the
  teacher's request is the student's request with the demonstration block.
- `recipe.config.job-parameters.objective: sdft`: Slime's built-in `sdft` algorithm trains each job.

## When to use it

- You have demonstrations, and the model must learn a new skill and forget less of the old ones.

Use another algorithm for other feedback:

- To train directly on the demonstration tokens: [SFT](../../docs/user-guide/recipes/sft.rst).
- To learn from scored attempts without demonstrations: [SDPO](../sdpo/README.md).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.jobs.job-samples`: the samples of one job. Set it to Slime's `global-batch-size`.
  Sample again after the new artifact serves: an older response does not train.
- `recipe.samples.max-teacher-tokens`: set it to the trainer's `seq-length`.
- `recipe.samples.context-template`: the demonstration block of the teacher prompt
  ([`DemonstrationSettings`](../../reef/samples/distill.py)).
- `recipe.config.job-parameters.algorithm_options`: the options of the `sdft` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `sdft-<name>`.
  - `teacher-update-rate`: the self-teacher is a copy of the weights that a job starts with, and this rate moves it
    between the steps of one job. The skill stream sets 0: its runs with a moving teacher collapsed.
  - `teacher` and `top-k`: SDFT's method is `teacher: self` with `top-k: 0`. With `teacher: separate` or a `top-k`
    above 0, the workers run the general functions of the distillation base.
  - `importance-sampling-cap`: the importance weight compares the trainer with the sampler when every sample records
    the sampler's log-probabilities, and with the job's start weights otherwise.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job. `global-batch-size` is the
  samples of one optimizer step. Training refuses `calculate-per-token-loss` with a `skip-response-tokens` option
  above 0.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.seq-length`: the longest sequence that trains.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the keys of `DistillSamples`
and the other keys.

## Results

- [Skill stream](examples/skill_stream/README.md#results): one run each on Qwen2.5-7B-Instruct. After both stages,
  Tool Use falls from 67% to 61% with SDFT and from 70% to 56% with an SFT control on the same demonstrations.

## Files

The directory holds the examples and their recipe files:

```text
sdft/
  examples/
    quickstart/          two GPUs: five steps of the loop on sums, with a demonstration for each answer
    skill_stream/        Tool Use, then Science Q&A, against an SFT control
```

The code ships with Reef, one file for each service that runs a part:

- [`reef/samples/distill.py`](../../reef/samples/distill.py): samples service, `DemonstrationSamples`.
- [`reef/train/slime_backend/objectives/sdft/algorithm.py`](../../reef/train/slime_backend/objectives/sdft/algorithm.py):
  training service: every job trains; SDFT's settings; a sample's row holds its teacher sequence.
- [`reef/train/slime_backend/objectives/sdft/worker.py`](../../reef/train/slime_backend/objectives/sdft/worker.py):
  GPU workers: the self-teacher's pass before each step, and the KL loss of each step.

The tests are in [`tests/slime_backend/test_sdft_pipeline.py`](../../tests/slime_backend/test_sdft_pipeline.py),
[`tests/slime_backend/test_sdft_worker.py`](../../tests/slime_backend/test_sdft_worker.py) and, for the examples,
[`tests/recipes/sdft/`](../../tests/recipes/sdft/).
