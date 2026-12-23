# OPD

On-policy distillation ([Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/)) trains a
student model on its own responses. A frozen teacher scores each token of each response, so the student moves toward
the teacher without answer labels. The OPD recipe is a recipe directory, `recipe/`: each round trains Slime's built-in
`opd` algorithm on the reports that came since the last job. The reference implementation is the
[tinker-cookbook distillation recipe](https://github.com/thinking-machines-lab/tinker-cookbook/tree/dfe4d77e8e8c/tinker_cookbook/recipes/distillation)
at `dfe4d77e8e8c`; Reef runs it on Slime.

- **You will:** distil Qwen3-32B into a Qwen3-8B-Base SFT student on math prompts for 55 updates, and score AIME'24.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
  - Eight 80 GB GPUs for the example.
  - Docker on the host of Reef: each round of the recipe runs in a container.
  - One of two teachers:
    - a teacher engine: the `teacher` section starts a frozen SGLang model on its own GPUs. It must use the student's
      tokenizer, and Slime's `rollout-temperature` must be 1;
    - a teacher checkpoint (the algorithm option `teacher-checkpoint`) with the student's architecture, parallel
      layout and token ids.
  - Sequences that fit the teacher's context. A scoring failure stops training before the step.

## Run the recipe directory

The deployment needs a teacher: a teacher engine (the `teacher` section), or a teacher checkpoint (the algorithm
option `teacher-checkpoint` in `job_parameters.algorithm_options` of the run's config). It also needs Docker on the
host of Reef for the rounds, and the two keys that run recipe directories:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: work/recipe-sources
  # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
  recipe-api-url: http://host.docker.internal:8900
```

Start the recipe directory on a scenario:

```bash
reef recipe run opd-math recipes/opd/recipe --model "$OPD_MODEL_PATH" --config @opd-config.json
```

`opd-config.json` holds the keys of the recipe's `config` to replace, and Slime's job options, as the math example's
[`config.json`](examples/math/config.json) does.

Each round takes the next `job_samples` reports that are not stale, registers them as samples whose teacher reads the
student's own sequence, and trains `opd` on them. A report is stale when a version older than the serving one answered
its call (`max_artifact_lag`). The next round proposes the trained artifact, and the recipe, which has no tests, serves
it. That round starts no job: the round after it finds the new version as the serving one. Without enough reports, a
round waits for the missing ones. `reef recipe status opd-math` shows the runs, and `reef recipe stop opd-math RUN_ID`
stops one. [Evolve a model](../../docs/user-guide/evolve-your-model.rst) explains the rounds with SDFT's recipe, which
works the same way.

## Run the example

Download the models, write the chat template and prepare the data as
[OPD on mathematical reasoning](examples/math/README.md#setup-once) says. Then:

```bash
export OPD_MODEL_PATH=/work/models/Qwen3-8B-Base-SFT
export OPD_TEACHER_PATH=/work/models/Qwen3-32B
export OPD_RUN_DIR=/work/opd
recipes/opd/examples/math/run.sh
```

`run.sh` starts Reef, runs the recipe directory with `examples/math/config.json`, and starts the client. The example
writes the AIME'24 scores to `$OPD_RUN_DIR/results`. To check the stack first, set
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

Each round of the recipe directory registers its reports. Each report is one sample, whose teacher reads the student's
own sequence (`teacher` with null `messages` in `register_set`), and Slime's built-in `opd` algorithm trains each job. A
report trains nothing when its `teacher_context` is not empty, or when it does not reference exactly one call.

## When to use it

- A larger or better model can score the student, and you have prompts without answers.

To learn from demonstrations, use [SDFT](../sdft/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `job_samples`: the reports of one job (256). Set Slime's `global-batch-size` to the same number, so that one job is
  one optimizer step. Sample the next batch after the new artifact serves. A job of more than 1000 reports registers
  several sets, as `register_set` takes at most 1000 records.
- `max_teacher_tokens`: the longest student sequence that trains (0, no limit).
- `max_artifact_lag`: how many versions older than the serving one the version that answered a report's call may be
  (0). A staler report does not train, and does not count for `job_samples`. The versions that a round of this run
  found serving count, not one that served only between two rounds.
- `job_parameters.options`: Slime's training hyperparameters of each job.
- `job_parameters.algorithm_options`: the options of the `opd` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opd-<name>`. The defaults are the method's
  ([`OpdSettings`](../../reef/train/slime_backend/objectives/opd/algorithm.py)). Another divergence changes the
  method, and the workers then run the general hooks of the distillation base.
  - `teacher-checkpoint` names a teacher checkpoint. A teacher engine (the deployment file's `teacher` section) takes
    its place: set only one of the two.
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

```text
opd/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train opd on the next reports
  examples/              deployment files and clients, which Reef does not upload
    math/                DeepMath prompts and AIME'24 evaluation through a reef_client driver
```

The algorithm ships with Reef, one file for each service that runs a part:

- [`reef/train/slime_backend/objectives/opd/algorithm.py`](../../reef/train/slime_backend/objectives/opd/algorithm.py):
  training service: OPD's settings; a teacher engine scores the batch here.
- [`reef/train/slime_backend/objectives/opd/worker.py`](../../reef/train/slime_backend/objectives/opd/worker.py):
  GPU workers: the pass of a teacher checkpoint before each step, and the loss of each step.

The tests are in [`tests/slime_backend/test_opd_pipeline.py`](../../tests/slime_backend/test_opd_pipeline.py),
[`tests/slime_backend/test_opd_worker.py`](../../tests/slime_backend/test_opd_worker.py) and, for the recipe directory
and the example, [`tests/recipes/opd/`](../../tests/recipes/opd/).
