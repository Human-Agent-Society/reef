# SDPO

Self-Distillation Policy Optimization ([arXiv:2601.20802](https://arxiv.org/abs/2601.20802)) trains the served model on
questions that it answers several times. The correct attempts become teachers for the others, so the model learns
from its own successes, with no demonstrations. The SDPO recipe is a recipe directory, `recipe/`: each round trains
Slime's built-in `sdpo` algorithm on the first complete step of reports. The reference implementation is
[lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`.

- **You will:** train Qwen3-8B on the Chemistry split of SciKnowEval, 32 questions eight times per step, and score the
  test split every five steps.
- **You need:**
  - The [Reef GPU image](../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the [command for recipe rounds](../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image), with
    Slime.
  - Docker and `uv` on the host: each round of the recipe and the example's stage run in containers.
  - Eight GPUs for the example: four train and four serve.

## Run the example

```bash
hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
cd recipes/sdpo/examples/sciknoweval
# Linux: the address of Docker's bridge. Docker Desktop: leave this line out.
export SDPO_RECIPE_API_URL=http://172.17.0.1:28902
./run.sh
```

`run.sh` starts Reef, runs the recipe directory with the example's `config.json`, and starts the rollout. The rollout
samples the next grid only after the new artifact serves. When the rollout ends, `run.py` prints `rollout ...:` and
its rewards. To check the stack first, run `SDPO_STEPS=2 ./run.sh`.
[SDPO on SciKnowEval Chemistry](examples/sciknoweval/README.md) gives the protocol.

### Run it on your own deployment

The deployment needs Docker on the host of Reef for the rounds, and two keys:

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
reef recipe run sdpo-chemistry recipes/sdpo/recipe --model ~/models/Qwen3-8B --config @sdpo-config.json
```

`sdpo-config.json` holds the keys of the recipe's `config` to change, with Slime's job options, as the example's
[`config.json`](examples/sciknoweval/config.json) does. Read the runs of the scenario, and stop one:

```bash
reef recipe status sdpo-chemistry
reef recipe stop sdpo-chemistry RUN_ID
```

## What it trains

The served model trains on its own tokens. As the student, it reads the question alone. The teacher also sees
a correct response from a sibling (another attempt at the same question). By default, the teacher uses a copy
of the student's weights that workers keep across jobs. The copy updates gradually, so its weights can differ
from the student's. The `sdpo` loss is the Jensen-Shannon divergence over the student's top 100 tokens, plus one
bucket for the rest of the vocabulary.

One **step** is a complete grid: `groups_per_step` questions with `rollouts_per_group` attempts each. One step is one
job and one optimizer step.

### The report

The client sends one report for each attempt, to `POST /reef/report` or with `ReefClient.report`:

```json
{"references": ["<inference receipt>"], "score": 1.0, "metadata": {"step": 3, "group": 12, "rollout": 5}}
```

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `references` | list of one string | yes | The receipt of the attempt's call. The request must end with the user's question. |
| `score` | number | yes | The score of the attempt. It is correct from `success_reward_threshold` on. While the recipe runs, Reef answers 400 to a report without it. |
| `metadata.step` | integer | yes | The step of the attempt. All attempts of one step carry the same number. |
| `metadata.group` | integer | yes | The question, from 0 to `groups_per_step` - 1. All attempts of a group must have the same request. |
| `metadata.rollout` | integer | yes | The attempt at the question, from 0 to `rollouts_per_group` - 1. |
| `metadata.teacher_context` | string | no | The environment's feedback on this attempt. Only `include_environment_feedback` uses it. |

A report without another required field, or with a value out of the grid, takes no place, so its step does not
complete. The first report of a place counts. [Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the
whole request and its errors.

### How a round goes

Each round of `recipe/src/run.py` does one of these:

1. When the round before started a training job, and the job finished, it proposes the job's artifact and starts no job.
   The recipe has no `tests/`, so the last candidate of a round serves. The round after it finds the new version as
   the serving one, and reads on.
2. Else it reads the reports after the last job, and trains the first complete step:
   - It leaves out each stale attempt: one that none of the last `max_artifact_lag + 1` versions that served sampled.
     A step with such an attempt does not complete.
   - It checks that one artifact sampled the whole step, and that the attempts at each question had one request. A
     step that fails a check never trains.
   - It writes each attempt's teacher request: the question, then the reply of the first correct sibling, in the
     reference's reprompt template. Without a correct sibling, or feedback when it is enabled, the teacher reads what
     the student read. The attempt then has the weight 0, and stays in the step's mean.
   - It registers the step's reports with these requests and weights, and trains the built-in `sdpo` algorithm on them.
     The next round opens when the job ends.

Without a complete step, the round starts no job. The next round opens when as many new reports came as the most
complete step is missing. It then reads all reports since the last job again.

A round that fails runs again, up to three attempts, and repeats the same calls with the same keys. When a job fails,
its reports do not train again: the next round reads the reports after them.

## When to use it

- Each question gets several scored attempts, and some of them succeed.

Use another algorithm for other feedback:

- One scored attempt per prompt: [SAO](../sao/README.md).
- Demonstrations: [SDFT](../sdft/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `groups_per_step` | integer | `32` | The questions of one step. |
| `rollouts_per_group` | integer | `8` | The attempts at each question. `groups_per_step` times `rollouts_per_group` is at most 1000. |
| `max_teacher_prompt_tokens` | integer | `10240` | The longest teacher prompt, in tokens; `0` is no limit. Reef cuts a longer prompt at its end. |
| `max_teacher_tokens` | integer | `18944` | The longest teacher sequence (the prompt and the attempt) that trains, in tokens; `0` is no limit. A longer one does not train. Fit it to the trainer's `seq-length`. |
| `success_reward_threshold` | number | `0.5` | The lowest score of a correct attempt. |
| `allow_own_success_as_demonstration` | boolean | `false` | Whether a correct attempt may be its own demonstration. |
| `remove_thinking_from_demonstration` | boolean | `true` | Whether the demonstration leaves out its `<think>` blocks. |
| `include_environment_feedback` | boolean | `false` | Whether the teacher reads the report's `teacher_context`. |
| `environment_feedback_only_without_solution` | boolean | `true` | Whether only an attempt without a correct sibling gets that feedback. |
| `max_artifact_lag` | integer | `0` | How many versions older than the serving one the version that sampled a step may be. One version samples a whole step at any value. |
| `job_parameters.options` | object | none | Slime's training hyperparameters of each job. Set `global-batch-size` to groups times rollouts, and `attention-dropout` and `hidden-dropout` to 0. |
| `job_parameters.algorithm_options` | object | none | The options of the `sdpo` algorithm, in the next table. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

The client must send the same grid as the config, and sample the next grid after the new artifact serves.

The versions that a round of this run found serving count for `max_artifact_lag`. A version that served only between two
rounds does not count.

The keys of `algorithm_options`. Each is the Slime flag `sdpo-<name>`, and
[`DistillAlgorithmSettings`](../../reef/train/slime_backend/objectives/distill/algorithm.py) describes them all. The
defaults are the method's ([`SdpoSettings`](../../reef/train/slime_backend/objectives/sdpo/algorithm.py)):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `teacher` | string | `self` | Who scores the student's response. `self` is SDPO's method: a copy of the student's weights, which the same workers keep across jobs. |
| `teacher-update-rate` | number, 0 to 1 | `0.05` | How far the self-teacher moves toward the student before each training call. `0` freezes it. |
| `divergence` | string | `jsd` | The loss at each token: the Jensen-Shannon divergence. |
| `top-k` | integer | `100` | The token IDs of each position that the loss compares. |
| `top-k-source` | string | `student` | Who selects these IDs. |
| `top-k-distribution` | string | `tail` | `tail` keeps one bucket for the rest of the vocabulary. |
| `importance-sampling-cap` | number | `2.0` | The largest importance weight of a token; `0` turns the weights off. |

With another `teacher`, `top-k-source` or `top-k-distribution`, or a `top-k` of 0, the workers run the general
functions of the distillation base.

### Deployment file

The keys of `serve.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |
| `training.options.seq-length` | The longest sequence that trains, in tokens. |

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [SciKnowEval Chemistry](examples/sciknoweval/README.md#results): one 100-step run on Qwen3-8B. Test avg@8 goes
  from 41.2% to 74.4% at step 75 and ends at 71.7%.

## Files

```text
sdpo/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    report.schema.json   what Reef requires of a report: a score
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train sdpo on the first complete step
  examples/              deployment files and clients, which Reef does not upload
    sciknoweval/         the Chemistry split of SciKnowEval on Qwen3-8B
```

The training code ships with Reef:

- [`reef/train/slime_backend/objectives/sdpo/algorithm.py`](../../reef/train/slime_backend/objectives/sdpo/algorithm.py):
  training service: SDPO's settings; a sample's row holds its teacher sequence and weight.
- [`reef/train/slime_backend/objectives/sdpo/worker.py`](../../reef/train/slime_backend/objectives/sdpo/worker.py):
  GPU workers: the self-teacher's pass before each step, and the loss of each step.

The tests are in [`tests/slime_backend/test_sdpo_pipeline.py`](../../tests/slime_backend/test_sdpo_pipeline.py),
[`tests/slime_backend/test_sdpo_worker.py`](../../tests/slime_backend/test_sdpo_worker.py),
[`tests/slime_backend/test_sdpo_parity.py`](../../tests/slime_backend/test_sdpo_parity.py) and, for the recipe
directory and the example, [`tests/recipes/sdpo/`](../../tests/recipes/sdpo/).
