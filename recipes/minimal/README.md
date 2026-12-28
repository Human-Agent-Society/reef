# Minimal recipe

The smallest complete recipe directory. It fine-tunes the served model on the agent runs that pass your own check,
such as a test suite. Reef runs it on a scenario in rounds: each round runs `recipe/src/run.py` in a container of the
recipe's image. [Write a recipe](../../docs/developer-guide/write-a-recipe.rst) explains it step by step. To start a
new recipe, copy it as [Start your own recipe](../../docs/developer-guide/write-a-recipe.rst#start-your-own-recipe)
says.

- **You will:** send runs until four pass, and see a round of the recipe train and serve a new version of the model.
- **You need**, from a Reef checkout:
  - **Docker** on the host of Reef. Each round runs in a Docker container, with Harbor, which installs with Reef.
  - **Two GPUs**, one to serve the model and one to train it, inside the Reef GPU image
    (`docker/Dockerfile.reef`). Reef downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face; to use a local
    copy, give its directory to `--model`.
  - Or **a Tinker account** with access to `Qwen/Qwen3-8B`, its key in `TINKER_API_KEY`, and the Tinker extra:
    `uv pip install -e '.[tinker]'`.

## Run the example

Make a random token once, and start Reef. For Tinker, use `examples/tinker/serve.yaml`. The two flags are for Linux:
with Docker Desktop, leave them out.

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
reef serve -c recipes/minimal/examples/slime/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

Each round runs in a Docker container on the host of Reef, and reaches Reef at `reef.recipe-api-url`. The deployment
file has `http://host.docker.internal:8900`, a name that Docker Desktop gives the host and Docker on Linux does not. On
Linux, a container also does not reach a Reef that listens on `127.0.0.1`. So the flags make Reef listen on every
address of the host, and give the rounds the usual address of Docker's bridge.

Other machines may then reach Reef, and the token opens every route. So keep the token secret, and never use one from
an example, such as `reef-local`. The first lines keep it in a file that only you can read, and each terminal reads it
there.

When `/healthz` answers, open a second terminal. Start the recipe directory on the client's scenario, `demo`, and
run the client. On Slime:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
  --config @recipes/minimal/examples/slime/config.json
python recipes/minimal/examples/client.py
```

On Tinker, start the run with `reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B`.

`reef recipe run` uploads the directory, creates the scenario with the model, and prints the run, with its `run_id`
and the state `running`. The client sends runs until four have scored 1, and prints `a new version serves` when a
round has trained them and the next round has served the new version.
[Use Reef](../../docs/user-guide/use-reef.rst) goes through each step.

Read the runs of the scenario, and stop one:

```bash
reef recipe status demo
reef recipe stop demo RUN_ID
```

## What it trains

The served model's weights, with supervised fine-tuning on the agent runs that pass a check of the client.

### The report

The client sends one report for each run, to `POST /reef/report` or with `ReefClient.report`:

```json
{"references": ["<receipt of the run's last call>"], "score": 1.0}
```

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `references` | list of strings | yes | The receipt of the last model call of the run. Reef finds the earlier calls of the run from it. |
| `score` | number | yes | The result of your check. The run trains when it is `min_score` or more. While the recipe runs, Reef answers 400 to a report without a score. |

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole request and its errors.

### How a round goes

Each round of `recipe/src/run.py` does two things:

1. When the round before started a training job, and the job finished, it proposes the job's artifact. The recipe
   has no `tests/`, so the last candidate of a round serves.
2. It reads the reports that came since the last job. When `job_samples` runs scored `min_score` or more, it registers
   them as a trajectory set and trains the built-in `sft` objective on it. Each job trains every reply of the served
   model in its runs, with cross-entropy.

When the round started a job, the next round opens when the job ends. Else the next round opens when as many new
reports came as passing runs are missing. It then reads all reports since the last job again.

A round that fails runs again, up to three attempts, and repeats the same calls with the same keys. When a job fails,
its reports do not train again: the next round reads the reports after them.

## When to use it

- As the starting point of a new recipe directory.
- To train on the runs that pass a check of your own, such as a test suite (rejection-sampling fine-tuning).
- To train on target responses that you write. While the recipe runs, import each one as an exchange whose reply is the
  target, then a report with the score 1 that references it
  ([Store a record](../../docs/reference/http-api-records.rst#post-reef-records)).

To train the model on its own answers, with your demonstrations for the teacher, use [SDFT](../sdft/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `min_score` | number | `1.0` | The lowest score of a run that trains. |
| `job_samples` | integer | `4` | The runs of one job. |
| `job_parameters` | object | `{}` | The parameters of each training job, which the training backend checks. |
| `job_parameters.options` | object | none | On Slime: the training hyperparameters, such as `global-batch-size` and `lr`. Keep `global-batch-size` equal to `job_samples`. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

[`examples/slime/config.json`](examples/slime/config.json) holds the Slime options of the example.
`--model` names the model of a new scenario. Neither example's `serve.yaml` names a model.

### Deployment file

The keys of `serve.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |
| `training.backend` | `slime` or `tinker`, one in each example directory. |
| `training.options` | The backend's options. On Slime: the GPUs, the parallelism and the model flags; `reef serve` refuses the training hyperparameters here. On Tinker: also `batch-size` and `learning-rate` (see [Train with Tinker](../../docs/user-guide/production.rst#train-with-tinker)). |

The [settings reference](../../docs/reference/configuration-settings.rst) lists every key of `serve.yaml`.

## Results

No measured results. The recipe is an example of the recipe directory format.

## Files

```text
minimal/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objectives that it may use
    report.schema.json   what Reef requires of a report: a score
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train on the runs that passed
  examples/              deployment files and clients, which Reef does not upload
    client.py            calls the model, reports each run, waits for the new version
    agent.py             the same loop for an agent whose run is two model calls
    versions.py          lists the versions, and serves the first one again
    slime/serve.yaml     a deployment on two GPUs
    slime/config.json    the Slime job parameters, for --config of reef recipe run
    tinker/serve.yaml    a deployment on Tinker
```

The tests are in [`tests/recipes/minimal/`](../../tests/recipes/minimal/):

- [`test_minimal_rounds.py`](../../tests/recipes/minimal/test_minimal_rounds.py): runs the rounds in Docker with
  Harbor against a Reef server with a stub trainer, and checks that the runs that passed train and the new version
  serves. It runs only with `REEF_HARBOR_E2E=1`.
- [`test_minimal_recipe.py`](../../tests/recipes/minimal/test_minimal_recipe.py): the checks of the directory and its
  examples, and of the guides that quote them.
- [`test_minimal_round_script.py`](../../tests/recipes/minimal/test_minimal_round_script.py): runs the script against a
  Reef server in the test, for a large job and for a round with too few reports.
- [`test_min_eval_score.py`](../../tests/recipes/minimal/test_min_eval_score.py): tests an example `tests` script,
  [`min_eval_score.py`](../../tests/recipes/minimal/min_eval_score.py), which
  [decides which version serves](../../docs/developer-guide/write-a-recipe.rst#with-a-tests-script).
