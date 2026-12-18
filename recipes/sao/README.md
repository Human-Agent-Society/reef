# SAO

Single-Rollout Asynchronous Optimization ([arXiv:2607.07508](https://arxiv.org/abs/2607.07508)) trains the served
model on one scored rollout per prompt. A scored rollout joins the next optimizer step at once: it does not wait for
other rollouts. A critic (value model) gives the baseline that a group of rollouts gives in GRPO.

- **You will:** train Qwen2.5-1.5B-Instruct on three IMOAnswerBench problems, one optimizer step per scored rollout.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst).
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

## What it trains

The served model's weights. Each report gives the receipt of one rollout and its score:

```json
{"references": ["<inference receipt>"], "score": 1.0}
```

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

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.implementation`: `reef.control.interfaces:WeightTrainingRecipe`, with `recipe.report`
  `reef.core.interfaces:ScoredRolloutReport` and `pipeline.samples` `reef.samples.interfaces:ScoredRolloutSamples`.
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
the examples and their recipe files are in [`tests/recipes/sao/`](../../tests/recipes/sao/).
