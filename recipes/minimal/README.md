# Minimal recipe

The smallest complete weight recipe. Copy it to start a new recipe:
[Use or write a recipe](../../docs/developer-guide/write-a-recipe.rst) explains it hook by hook.

## What it trains

The served model's weights, with supervised fine-tuning on the agent runs that a client reports.
A report references the last call of one run. The recipe trains each reply that the served model sent in that run,
with cross-entropy (the built-in `sft` objective). The objective does not read the report's score.

## When to use it

- As the starting point of a new recipe.
- To train on runs that passed a check of your own, such as a test suite. Report only those runs.

To train on target responses that you write, use [SFT](../../docs/user-guide/recipes/sft.rst).

## Requirements

- A Reef checkout with the Tinker extra: `uv pip install -e '.[tinker]' -e ./third_party/reef-client`.
- A Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`.

The recipe also trains on Slime. On Slime, set `training.options.loss-type: sft_loss`
(see [Train model weights](../../docs/user-guide/evolve-your-model.rst)).

## Run the example

From the checkout:

```bash
export TINKER_API_KEY=...
export REEF_TOKEN=reef-local
export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
reef serve -c recipes/minimal/examples/tinker/serve.yaml
```

When `/healthz` answers, create a scenario, send requests and report the runs to train, as in the
[README example](../../README.md#send-an-inference-request-and-report-feedback), with `MODEL_PATH=Qwen/Qwen3-8B`.
After four reports, Reef trains one job. `GET /reef/scenarios/{scenario}/commits` lists the new version.

## Configuration

- `pipeline.sample2job.config.job-samples`: the reported runs of one job (4 in the example).
- `training.options`: the Tinker options, such as `batch-size` and `learning-rate`
  (see [Train with Tinker](../../docs/user-guide/tinker.rst)).

The recipe has no settings of its own.

## Results

No measured results. The recipe is an example of the recipe contract.

## Files

```text
minimal/
  __init__.py            exports MinimalRecipe
  recipe.py              MinimalRecipe: the built-in stages ReportSamples and DistillJobData, and the sft objective
  examples/
    tinker/serve.yaml    a deployment on Tinker
```

The test is [`tests/recipes/minimal/test_minimal_recipe.py`](../../tests/recipes/minimal/test_minimal_recipe.py).
