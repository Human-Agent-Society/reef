# OPD

On-policy distillation ([Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/)) trains a
student model on its own responses. A frozen teacher scores each token of each response, so the student moves toward the
teacher without answer labels. The OPD recipe is a recipe directory, `recipe/`: each round trains Slime's built-in `opd`
algorithm on the reports that came since the last job. The reference implementation is the [tinker-cookbook distillation
recipe](https://github.com/thinking-machines-lab/tinker-cookbook/tree/dfe4d77e8e8c/tinker_cookbook/recipes/distillation)
at `dfe4d77e8e8c`; Reef runs it on Slime.

- **You will:** distil Qwen3-32B into a Qwen3-8B-Base SFT student on math prompts for 55 updates, and score AIME'24.
- **You need:**
  - The [Reef GPU image](../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
    started with the
    [command for recipe rounds](../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
    with Slime.
  - Eight 80 GB GPUs for the example.
  - Docker on the host of Reef: each round of the recipe runs in a container.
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

`run.sh` starts Reef, runs the recipe directory with `examples/math/config.json`, and starts the client. The example
writes the AIME'24 scores to `$OPD_RUN_DIR/results`. To check the stack first, set
`OPD_STEPS=1 OPD_EVAL_REPEATS=1`.

### Run it on your own deployment

The deployment needs one of the two teachers, Docker on the host of Reef for the rounds, and two keys:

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

On Linux, Docker does not give the host this name. Start Reef with the two flags and the random token of the
[minimal recipe](../minimal/README.md#run-the-example), and export the same `REEF_TOKEN` for the commands below.

Start the recipe directory on a scenario:

```bash
reef recipe run opd-math recipes/opd/recipe --model "$OPD_MODEL_PATH" --config @opd-config.json
```

`opd-config.json` holds the keys of the recipe's `config` to change, with Slime's job options, as the math example's
[`config.json`](examples/math/config.json) does. Read the runs of the scenario, and stop one:

```bash
reef recipe status opd-math
reef recipe stop opd-math RUN_ID
```

## What it trains

The student's weights. The student is the served model; the teacher reads the student's own sequence and scores each
token of the reply. The `opd` loss is the sampled-token reverse KL between student and teacher, with one optimizer step
per batch.

### The report

The client sends one report for each model call, to `POST /reef/report` or with `ReefClient.report`:

```json
{"references": ["<inference receipt>"], "metadata": {"teacher_context": ""}}
```

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `references` | list of one string | yes | The receipt of the call whose reply trains. A report without exactly one trains nothing. |
| `metadata.teacher_context` | string | no | Empty, or left out. A report with a text here trains nothing. |
| `score` | number | no | It does not enter the loss. |

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole request and its errors.

Set `return_token_ids: true` on the student's training requests, as the math example does. The teacher then scores
the exact prompt and reply IDs, including any sampled stop token. A reply cut short by the token limit trains on
the sampled prefix. Reef skips samples with missing or invalid IDs and counts them in `unrenderable_samples`.
Calls that omit this option still use the model's chat template.

### How a round goes

Each round of `recipe/src/run.py` does one of these:

1. When the round before started a training job, and the job finished, it proposes the job's artifact and starts no job.
   The recipe has no `tests/`, so the last candidate of a round serves. The round after it finds the new version as
   the serving one, and reads on.
2. Else it takes the next `job_samples` reports since the last job, oldest first, without the stale ones: a report is
   stale when none of the last `max_artifact_lag + 1` versions that served answered its call. It registers them as a
   trajectory set, in which each report is one sample, and trains the built-in `opd` algorithm on the set. The next
   round opens when the job ends.

Without enough reports, the round starts no job. The next round opens when as many new reports came as are missing. It
then reads all reports since the last job again.

A round that fails runs again, up to three attempts, and repeats the same calls with the same keys. When a job fails,
its reports do not train again: the next round reads the reports after them.

[Evolve a model](../../docs/user-guide/evolve-your-model.rst) explains the rounds with SDFT's recipe, which works the
same way.

## When to use it

- A larger or better model can score the student, and you have prompts without answers.

To learn from demonstrations, use [SDFT](../sdft/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `job_samples` | integer | `256` | The reports of one job. Set Slime's `global-batch-size` to the same number, so that one job is one optimizer step. |
| `max_teacher_tokens` | integer | `0` | The longest student sequence that trains, in tokens; `0` is no limit. |
| `max_artifact_lag` | integer | `0` | How many versions older than the serving one the version that answered a report's call may be. An older one makes the report stale: it does not train, and does not count for `job_samples`. |
| `job_parameters.options` | object | none | Slime's training hyperparameters of each job. |
| `job_parameters.algorithm_options` | object | none | The options of the `opd` algorithm, in the next table. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

Sample the next batch after the new artifact serves. A job of more than 1000 reports registers several sets, as
`register_set` takes at most 1000 records.

The versions that a round of this run found serving count for `max_artifact_lag`. A version that served only between two
rounds does not count.

The keys of `algorithm_options`. Each is the Slime flag `opd-<name>`, and
[`DistillAlgorithmSettings`](../../reef/train/slime_backend/objectives/distill/algorithm.py) describes them all. The
defaults are the method's ([`OpdSettings`](../../reef/train/slime_backend/objectives/opd/algorithm.py)):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `teacher-checkpoint` | string | empty | The directory of a teacher checkpoint. A teacher engine (the deployment file's `teacher` section) takes its place: set only one of the two. |
| `divergence` | string | `reverse` | The loss at each token: `KL(student \|\| teacher)`. |
| `top-k` | integer | `1` | A value above 0 estimates the loss at the token that the student sampled. |
| `importance-sampling-cap` | number | `0` | The largest importance weight; `0` uses none. |
| `advantage-clip` | number | `0` | The bound on the teacher-student log-probability difference in the gradient: `1.0` keeps it in `[-1, 1]`, `0` sets no bound. It needs the default `top-k-distribution: renormalized`. |

Another divergence changes the method, and the workers then run the general functions of the distillation base.

### Deployment file

The keys of `serve.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |
| `teacher.model-path` | The model of the teacher engine. |
| `teacher.num-gpus` | The GPUs of the teacher engine. |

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
