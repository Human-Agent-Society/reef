# SAO

Single-Rollout Asynchronous Optimization ([arXiv:2607.07508](https://arxiv.org/abs/2607.07508)) trains the served
model on one scored rollout per prompt. A scored rollout joins the next optimizer step at once: it does not wait for
other rollouts. A critic (value model) gives the baseline that a group of rollouts gives in GRPO. The SAO recipe is
a recipe directory, `recipe/`: each round trains Slime's built-in `sao` algorithm on the next scored rollouts.

- **You will:** train Qwen2.5-1.5B-Instruct on three IMOAnswerBench problems, one optimizer step per scored rollout.
- **You need:**
  - The [Reef GPU image](../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the [command for recipe rounds](../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image), which holds the Slime training stack.
  - Docker: Harbor runs the verifier of each task in a container.
  - Two GPUs for the example: the actor and the critic share one, and the serving engine uses the other.

## Run the example

```bash
cd recipes/sao/examples/imo_answerbench
uv pip install -e .
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
./run.sh
```

`run.py` solves three IMOAnswerBench problems in order, with six scored rollouts each. With a batch of one, each
rollout makes one job and one snapshot. The first ten steps train only the critic. After each problem, `run.py`
prints its reward and `trained: N/M rollouts committed`. The service log is `work/reef.log`.

- [SAO on IMOAnswerBench](examples/imo_answerbench/README.md) also has the paper-scale configurations.
- [SAO on CEO-Bench](examples/ceobench/README.md) trains on long conversations.

## Run the recipe directory

The deployment needs Docker on the host of Reef for the rounds, and the two keys that run recipe directories
(`reef.recipe-sources` and `reef.recipe-api-url`, as in [minimal](../minimal/README.md)). Write the changes to the
recipe's `config` to `sao-config.json`, with Slime's options of each job. These are the options of the example's
`recipe.yaml`:

```json
{
  "job_samples": 1,
  "max_artifact_lag": 18,
  "job_parameters": {
    "algorithm_options": {"lambda-alpha": "1.5"},
    "options": {
      "num-rollout": "100000000", "rollout-batch-size": "1", "global-batch-size": "1", "n-samples-per-prompt": "1",
      "rollout-max-response-len": "2048",
      "optimizer": "adam", "lr": "1e-6", "lr-decay-style": "constant",
      "eps-clip": "0.3", "eps-clip-high": "5.0",
      "critic-lr": "5e-6", "critic-steps-per-actor": "2", "num-critic-only-steps": "10",
      "gamma": "1.0", "lambd": "1.0", "entropy-coef": "0.0"
    }
  }
}
```

The objects merge key by key, so `length-adaptive-lambda` of the recipe stays on. Start the recipe on a scenario:

```bash
reef recipe run sao-imo recipes/sao/recipe --model ~/models/Qwen2.5-1.5B-Instruct --config @sao-config.json
```

Each round reads the reports after the last job, takes the next `job_samples` scored rollouts that are not stale,
registers them (each rollout one sample: the reply of its last call, with its score as the reward) and trains `sao` on
them. The next round proposes the trained artifact, and the recipe, which has no tests, serves it. A
rollout is stale when the version of its last call is not among the `max_artifact_lag + 1` newest versions that
served; it does not train. Without enough rollouts, a round waits for the missing ones.

The examples still mount their recipe files with `reef scenario mount`; their move to `reef recipe run` needs a GPU
run.

## What it trains

The served model's weights, from one report for each rollout.

### The report

`POST /reef/report`, with the header `x-reef-scenario`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `references` | list with one string | yes | The receipt of the last model call of the rollout. A report of several conversations does not train |
| `score` | number | yes | The reward of the rollout. While the recipe runs, Reef answers 400 to a report without it |

```json
{"references": ["<receipt>"], "score": 1.0}
```

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole route.

### The algorithm

The recipe file names Reef's generic weight recipe and Slime's built-in `sao` algorithm; SAO has no recipe class of
its own. Each scored rollout becomes one sample (`ScoredRolloutSamples`), and one job holds `job-samples` rollouts from
as many prompts, as they come.

The `sao` algorithm trains a critic beside the policy. It calibrates the policy gradient with the DIS ratio against
the old-policy log-probabilities. The actor computes these with the weights at the start of the job.

## When to use it

- Each prompt gets one scored attempt, such as a math problem with a checker.
- Each rollout must train as soon as it has a score, while the model keeps serving.

Use another algorithm or recipe for other feedback:

- Several scored attempts at each question: [SDPO](../sdpo/README.md).
- Many attempts at one problem without a known answer: [TTT-Discover](../tttd/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` merges into it):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `job_samples` | integer | 8 | The rollouts of one job, 1 to 1000, equal to Slime's `global-batch-size` |
| `max_artifact_lag` | integer | 64 | How many versions older than the serving one a rollout may be |
| `job_parameters` | object | `{"algorithm_options": {"length-adaptive-lambda": true}}` | The parameters of each job: `algorithm_options` and, on Slime, `options` |

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.implementation`: `reef.plugins.samples:WeightTrainingRecipe`, with `recipe.report`
  `reef.plugins.samples:ScoredRolloutReport` and `pipeline.samples` `reef.plugins.samples:ScoredRolloutSamples`.
- `recipe.config.job-parameters.objective`: `sao`, the built-in algorithm of Slime.
- `recipe.config.job-parameters.algorithm_options`: the options of
  [`SaoSettings`](../../reef/train/slime_backend/objectives/sao/algorithm.py), such as `length-adaptive-lambda` and
  `lambda-alpha`. Each is the Slime flag `sao-<name>`.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job. `global-batch-size` is the
  rollouts of one optimizer step. The objective's flags are `eps-clip` and `eps-clip-high` (the DIS mask),
  `critic-lr`, `critic-steps-per-actor` and `num-critic-only-steps`.
- `recipe.jobs.job-samples`: the rollouts of one job. Set it to Slime's `global-batch-size`
  (the paper uses 128, the smoke example 1).
- `recipe.algorithm.max-artifact-lag`: how many artifacts a rollout can lag behind the served one and still train
  (0 by default; 18 in the example). Control reads it; the jobs do not carry it. Reef also reads the older key
  `recipe.samples.max-artifact-lag`.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.options.use-critic`: it creates the value model that the objective needs.
- `training.options` model flags, such as `padded-vocab-size` and `add-qkv-bias`: match them to the model family.

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [IMOAnswerBench comparison](examples/imo_answerbench/README.md#results): Qwen3-30B-A3B-Thinking-2507, 128
  rollouts per step, no tools. SAO trained stably for 99 steps and gained 2 to 4 points on AIME 2025 and
  IMO-AnswerBench, within the per-checkpoint intervals. A GRPO(+DIS) control fell to 9.6% on AIME 2025 by step 140.
- [CEO-Bench](examples/ceobench/README.md#results): one rollout of Qwen3.6-27B trained in the run completed the
  game with $257,682; the untrained rollout went bankrupt on day 255.

## Files

```text
sao/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    report.schema.json   what Reef requires of a report: a score
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train sao on the next rollouts
  examples/
    imo_answerbench/     three IMOAnswerBench problems as Harbor tasks, and the batch-128 comparison
    ceobench/            CEO-Bench through Reef, trained in the rollout
```

Each example's `recipe*.yaml` is its recipe file. The algorithm is in
[`reef/train/slime_backend/objectives/sao/`](../../reef/train/slime_backend/objectives/sao/): `algorithm.py` (the
critic beside the actor, the schedule and the `--sao-*` flags), `rows.py` (the row that a sample becomes) and
`worker.py` (the advantages from the critic's values, and the policy loss). The samples class is
[`reef/samples/scored_rollout.py`](../../reef/samples/scored_rollout.py).

The tests of the algorithm are the `test_sao_*` modules of [`tests/slime_backend/`](../../tests/slime_backend/), and
the samples class is tested in
[`tests/samples/test_scored_rollout_samples.py`](../../tests/samples/test_scored_rollout_samples.py). The tests of
the recipe directory, the examples and their recipe files are in [`tests/recipes/sao/`](../../tests/recipes/sao/).
They check that a round trains the samples that the example's recipe file trains.
