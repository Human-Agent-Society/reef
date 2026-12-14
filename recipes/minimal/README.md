# Minimal recipe

The smallest complete recipe. It fine-tunes the served model on the agent runs that pass your own check, such as a
test suite. [Write a recipe](../../docs/developer-guide/write-a-recipe.rst) explains it step by step. To start a new
recipe, copy it and rename every `minimal` as
[Start your own recipe](../../docs/developer-guide/write-a-recipe.rst#start-your-own-recipe) lists.

- **You will:** send runs until four pass, and see Reef train and serve a new version of the model.
- **You need** one of these, from a Reef checkout:
  - **Two GPUs**, one to serve the model and one to train it, inside the Reef GPU image
    (`docker/Dockerfile.reef`). Reef downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face; to use a local
    copy, name its directory in `model` of `recipe.yaml`.
  - **A Tinker account** with access to `Qwen/Qwen3-8B`, its key in `TINKER_API_KEY`, and the Tinker extra:
    `uv pip install -e '.[tinker]' -e ./third_party/reef-client`.

## Run the example

Start Reef with one of the two deployment files:

```bash
export REEF_TOKEN=reef-local
export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
reef serve -c recipes/minimal/examples/slime/serve.yaml    # or examples/tinker/serve.yaml
```

When `/healthz` answers, open a second terminal. Mount the recipe file beside the deployment file on the client's
scenario, `demo`, and run the client:

```bash
export REEF_TOKEN=reef-local
reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml    # or examples/tinker/recipe.yaml
python recipes/minimal/examples/client.py
```

The client sends runs until four have scored 1, and prints `a new version serves` when Reef has trained them.
[Use Reef](../../docs/user-guide/use-reef.rst) goes through each step.

## What it trains

The served model's weights, with supervised fine-tuning on the agent runs that pass a check of the client.
A client reports every run, with the last call of the run and the score of its check.

Each run that scores at least `min-score` becomes one sample. Each job trains every reply of the served model in its
runs, with cross-entropy (the built-in `sft` algorithm).

## When to use it

- As the starting point of a new recipe.
- To train on the runs that pass a check of your own, such as a test suite (rejection-sampling fine-tuning).

To train on target responses that you write, use [SFT](../../docs/user-guide/recipes/sft.rst).

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `model`: the model that the scenario serves and trains ([The model](../../docs/user-guide/recipes/recipe-file.rst#the-model)).
  Neither example's `serve.yaml` names a model.
- `recipe.samples.min-score`: the lowest score of a run that trains (1.0).
- `recipe.jobs.job-samples`: the runs of one job (4 in the example).
- `recipe.config.job-parameters.options`: on Slime, the training hyperparameters of each job, such as
  `global-batch-size` and `lr`. Keep `global-batch-size` equal to `job-samples`.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `training.backend`: `slime` or `tinker`, one in each example directory.
- `training.options`: the backend's options. On Slime, they set the GPUs, the parallelism and the model flags;
  `reef serve` refuses the training hyperparameters here. On Tinker, they include `batch-size` and
  `learning-rate` (see [Train with Tinker](../../docs/user-guide/production.rst#train-with-tinker)).

## Results

No measured results. The recipe is an example of the recipe contract.

## Files

```text
minimal/
  __init__.py            exports MinimalRecipe, PassedRuns and RunReport
  recipe.py              MinimalRecipe: the four classes, of which Reef has two (sft and the evaluation)
  report.py              control: RunReport, what a report holds
  samples.py             samples: PassedRuns, what a report becomes
  examples/
    client.py            calls the model, reports each run, waits for the new version
    agent.py             the same loop for an agent whose run is two model calls
    versions.py          lists the versions, and serves the first one again
    slime/serve.yaml     a deployment on two GPUs
    slime/recipe.yaml    its recipe, which the client's scenario mounts
    tinker/serve.yaml    a deployment on Tinker
    tinker/recipe.yaml   its recipe
```

The tests are in [`tests/recipes/minimal/`](../../tests/recipes/minimal/):

- [`test_recipe.py`](../../tests/recipes/minimal/test_recipe.py): the template to copy for a new recipe's test. It
  checks which runs became samples, so it fails when the samples rule is wrong.
  [Write a recipe](../../docs/developer-guide/write-a-recipe.rst#write-the-test) explains it.
- [`test_evaluation.py`](../../tests/recipes/minimal/test_evaluation.py) and
  [`test_algorithm.py`](../../tests/recipes/minimal/test_algorithm.py): templates for a test of an evaluation class
  and of an algorithm.
- [`test_minimal_recipe.py`](../../tests/recipes/minimal/test_minimal_recipe.py): the checks of this recipe and its
  examples, and of the guides that quote them. Do not copy it.
