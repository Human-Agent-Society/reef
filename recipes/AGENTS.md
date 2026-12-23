# How to write a new recipe, algorithm or example

## What belongs in `recipes/`

`recipes/` holds recipes and their examples, and the Reef wheel ships none. A recipe has one of two forms:

- **A recipe directory** (RFC #2370): `recipe/` with `recipe.yml`, `environment/Dockerfile`, the `src/` script of
  each round and optionally `tests/`. Reef runs it on a scenario in rounds. Every recipe except `beta/reefine/` has
  one. Write a new recipe in this form.
- **A recipe package**: the Python classes that a mounted recipe file names. `beta/reefine/` has only this form.
  `beta/autoenvscaling/`, `beta/continual_envs/` and `beta/spade/` have both forms, until the classes move to recipe
  directories.

`basic/` is the one other directory: the record-only example, with no recipe.

A training algorithm, such as a loss on Slime or Tinker or a harness evolution method, belongs to its backend.
`reef/` must not import `recipes`.

## A new recipe

Copy `recipes/minimal/`. A cookbook recipe keeps its recipe directory in `recipe/` (`recipe.yml`,
`environment/`, `src/` and optional `tests/`), which `reef recipe run` uploads, and its `README.md` and `examples/`
beside it, which Reef does not upload. [Write a recipe](../docs/developer-guide/write-a-recipe.rst)
gives the parts of a recipe directory, how to test it, and how to run it. Its `recipe.yml` lists the built-in
objectives that its rounds may train, such as `sft`, in `permissions.objectives`. The same page describes the recipe
classes of the older form.

## A new training algorithm

Add the algorithm to its backend as a built-in, with its tests beside the backend's tests, such as
`tests/slime_backend/`. [Write an algorithm](../docs/developer-guide/write-an-algorithm.rst) gives the contract.

- Slime: `reef/train/slime_backend/objectives/<name>/`, with `algorithm.py` and `worker.py`, registered in
  `BUILTIN_LOSS_FAMILIES` of `loss_families.py` and `BUILTIN_ALGORITHMS` of `__init__.py` in
  `reef/train/slime_backend/objectives/`.
- Tinker: a class in `reef/train/tinker_backend/objectives/`, registered in `BUILTIN_ALGORITHMS` there.
- Harness: `reef/train/harness_backend/methods/<name>/`, registered in `BUILTIN_METHODS` of
  `reef/train/harness_backend/methods/__init__.py`.

Name a built-in in `snake_case`, such as `slime_dataset` or `group_mean_baseline`. Then add `recipes/<name>/` with
`README.md` and `examples/`. An example runs a recipe directory whose script trains the algorithm, as `sdpo/` does, or
mounts a recipe file that names Reef's generic recipe and the algorithm:
`reef.plugins.samples:WeightTrainingRecipe` with `recipe.config.job-parameters.objective`, or
`reef.plugins.recipe_host:HarnessEvolutionRecipe` with `recipe.config.evolution.method`. A control class that
the algorithm needs, such as a samples class, goes into core with a name that says what it does
(`reef/samples/`, `reef/train/jobs/`, `reef/core/reports/`).

## The README

Give the `README.md` of every recipe and of every algorithm's examples these headings, in this order. Keep each
section to a few lines, and link to the docs and docstrings instead of repeating them.
[`minimal/README.md`](minimal/README.md) and [`sdft/README.md`](sdft/README.md) follow the template for a recipe,
and [`sdpo/README.md`](sdpo/README.md) for an algorithm.

```markdown
# <Recipe or algorithm name>

(The name as the paper or method writes it, such as SAO or ReasoningBank; the docs site uses it as the page title.)

Two or three plain sentences: what the recipe or algorithm trains on, what improves, and the paper or method it
follows, with a link. For an algorithm, say that it is the backend's built-in `<name>` and that the directory holds
its examples.

- **You will:** the outcome of the example, in one line.
- **You need:** the backend (Slime, Tinker or a model endpoint), GPUs, accounts, keys and installs, as sub-items.
  Only a long list gets its own `## Requirements` section, which this line links.
- **Time:** a measured time of the example, if there is one.

## Run the example

The commands that start the example, and what the reader sees when it works.

## What it trains

The weights or the harness, the feedback that it reads, and the algorithm. A recipe names its built-in algorithm.
An algorithm's README also names the generic recipe and the classes of its recipe files, if it has any.

## When to use it

The tasks and the feedback that fit the recipe or the algorithm. Name the one to use instead when another fits
better.

## Configuration

The settings that a reader sets or changes, each with one line, in two lists:

Recipe file (`recipe.yaml`): the keys that a scenario mounts, such as `model`, `recipe.samples`, `recipe.jobs`,
`recipe.algorithm`, `recipe.config`, `pipeline` and `activation`. For a recipe directory, the keys of `config` in
`recipe.yml`, which `--config` of `reef recipe run` changes, instead.

Deployment file (`serve.yaml`): the keys that `reef serve` reads, such as `training.options`, `teacher`,
`inference` and `harness`.

Leave out a list that has no keys. Link each list to its owner page: the recipe file to
docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario, the deployment file to
docs/reference/configuration.rst. Link to the
settings reference.

## Results

The measured results, each with a link to its results page. Else: "No measured results."

## Files

A tree of the directory with one line for each file, and the path of the tests. For an algorithm, also list its
files in `reef/`, each with the service that runs it.
```

## A new example

Most examples are a self-contained Harbor task and a Reef harness that `run.sh`
wires together through [reef-eval](https://github.com/Human-Agent-Society/reef-eval).
Copy `recipes/basic/` as a starting point: it is the minimal valid structure. The examples of a recipe or an
algorithm live under `recipes/<directory>/examples/<example>/`.

## Directory layout

```text
my_example/
  harbor/                task definition (consumed by reef-eval/Harbor)
    task.toml             metadata, timeouts, resource limits
    instruction.md        the prompt shown to the model
    environment/
      Dockerfile          container image the verifier runs in
    solution/             optional seed/initial solution files
    tests/
      test.sh             verifier: writes reward to /logs/verifier/reward.txt
  harness/                agent harness (imports reef_client, not reef)
    __init__.py           lazily exports HarborAgent
    agent.py              HarborAgent(BaseAgent) — the agent logic
    report.py             optional: post a trainable verifier reward to Reef
  serve.yaml              the deployment file: Reef config (inference, training, HTTP settings)
  config.json             the config of the recipe directory's run; or recipe.yaml, the recipe file that the
                          scenario mounts (neither for a record-only example)
  run.sh                  starts reef serve, starts the recipe on the scenario, then runs reef-eval with the harness
  pyproject.toml          makes harness/ importable by reef-eval
  README.md               what the example demonstrates and how to run it
```

## No top-level `__init__.py`

The example directory is **not** a Python package. There is no
`my_example/__init__.py`. The `harness/` subdirectory is the package, and
`pyproject.toml` declares it:

```toml
[project]
requires-python = ">=3.12"
dependencies = [
    "reef-client",
    "reef-eval",
    "harbor",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["harness*"]
```

Only examples that do not use reef-eval (for example, a direct
`reef_client` campaign driver) should omit the reef-eval dependency.

Examples that run in Reef's environment use `reef-eval` and `harbor` directly,
so Reef controls the compatible Harbor version. The `reef-eval[harbor]` extra
pins a Harbor version that is incompatible with Reef.

Examples that use a separate ephemeral `uvx` environment can use that extra
and install the harness there with `--with-editable "$PWD"`.

## harness/`__init__.py`

Lazily export `HarborAgent` so importing the harness package does not require
the `harbor` runtime — reef-eval loads it when resolving
`--agent harness:HarborAgent`:

```python
__all__ = ["HarborAgent"]

def __getattr__(name: str):
    if name == "HarborAgent":
        from .agent import HarborAgent
        return HarborAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

## harness/`agent.py`

Subclass `harbor.agents.base.BaseAgent`. The `run()` method is the agent
logic: call the model through Reef's `/v1/chat/completions`, write the answer
to the path the instruction names, and stash the inference receipt in
`context.metadata` so the reporter can link the verifier reward back to it.

The harness needs the Reef URL, the token and the scenario. `basic/harness/agent.py` writes them as constants
that match its `run.sh`. A harness that runs in another environment, such as a `uv run` environment or a task
container, reads them from environment variables that `run.sh` sets, such as `REEF_SERVICE_URL`, `REEF_SCENARIO`
and `REEF_TOKEN`.

When the task verifier's reward is feedback consumed by the scenario's recipe,
a background thread watches for Harbor's `result.json` and posts it to Reef via
`harness.report.post_report`. See `basic/harness/agent.py` for the complete
pattern. Do not add that reporter when the harness already posts its training
feedback and the final Harbor reward is evaluation-only; Harbor keeps that
value in the trial result.

## harness/`report.py` (optional)

Extract the verifier reward from Harbor's trial result and post it to Reef as
a report that references the trial's inference receipts. The report id is
deterministic (`uuid5` of the trial id), so a duplicate post is a no-op.

Only use this path when the recipe consumes the verifier reward. A terminal
evaluation that is explicitly ineligible for training belongs in Harbor's
trial result, not in the training scenario's report contract.

## `serve.yaml`

The deployment file: the Reef server config that `reef serve -c serve.yaml`
reads. It holds no recipe; a scenario that mounts none only records. The
minimal record-only config (no training stack) is:

```yaml
reef:
  host: 127.0.0.1
  port: ${REEF_PORT}
  tokens: ["${REEF_TOKEN}"]
inference:
  upstream-url: ${REEF_UPSTREAM_URL:?}
  upstream-api-key: ${REEF_UPSTREAM_API_KEY}
storage:
  agent-record-dir: ${REEF_WORK}/agent-record
  artifact-repository: ${REEF_WORK}/artifacts.git
  artifact-work-dir: ${REEF_WORK}/artifact-work
  artifact-cache-dir: ${REEF_WORK}/artifact-cache
```

The deployment file of a recipe directory also sets `reef.recipe-sources` and `reef.recipe-api-url`, as
`minimal/examples/slime/serve.yaml` does.

The deployment file names no model: each scenario names the model that it serves and trains. `reef recipe run` gives
it with `--model`, and a recipe file under `model`. A script that creates a scenario sends that model too.

Training examples set `training.backend`, and put native training flags in `training.options`, engine flags in
`inference.options`, and inference GPU capacity/parallelism in `inference.num-gpus` and
`inference.tensor-parallel-size`; Reef assembles their worker topology. Do not add `service` or `services` to Reef
YAML. HTTP settings belong in `reef`.

Deploy method-owned servers independently and pass their endpoints through recipe fields; Reef coordinates only native
inference and training. See `recipes/openclawrl/examples/openclawrl/docker-compose.yaml` for starting external servers
and GPU isolation. Docker Compose and third-party task files retain their own schemas.

## `config.json`

The config of a recipe directory's run, for `reef recipe run --config @config.json`. It is a JSON object with the keys
of `config` in `recipe.yml` that the example changes, such as `job_samples` and `job_parameters`. Reef refuses a run
with another key. No `${ENV_VAR}` reference expands in it. A variant pairs `serve-<name>.yaml` with
`config-<name>.json`, such as TTT-Discover's `serve-tinker.yaml` and `config-tinker.json`.

Declare each key that a script reads in `config` of `recipe.yml`, with an empty value when it has no default.
A recipe that calls one model uses the keys `model`, `model_url`, `model_api`, `model_api_key_env` and
`model_timeout_s`. The name `active` is the model that the scenario serves.

A recipe that calls several models uses `models`, an object of models by name. Its script reads these keys of each
model, all written with underscores:

- `url`: the address without `/v1`. Required.
- `model`: the model's name there. Required.
- `api`: `openai` (the default), `responses` or `anthropic`.
- `api_key_env`: the name of the variable that holds the key. List the same name in `src.secrets`.
- `timeout_s`: the seconds of one call, 600 by default.

## `recipe.yaml`

An example of a recipe file has `recipe.yaml` instead of `config.json`: the recipe file beside the deployment file.
Name the files of an example by this rule:

- The main pair is `serve.yaml` (the deployment file) and `recipe.yaml` (the
  recipe file).
- A variant pairs `serve-<name>.yaml` with `recipe-<name>.yaml`, such as SAO's
  `serve-30b.yaml` and `recipe-30b.yaml`. A variant that mounts the same recipe
  as the main pair has no recipe file of its own and uses `recipe.yaml`.

The recipe file holds the `recipe` section and, optionally, `activation`, `pipeline` and `model` (the scenario's
model), nothing else: `reef scenario mount` refuses any other section. The settings of
the recipe's classes go in `recipe.samples`, `recipe.jobs` and `recipe.algorithm`; recipe fields and owned sections go
under `recipe.config`.

Only `${ENV_VAR}` references expand in a recipe file: write the values that the deployment file sets, such as its
global batch size, as literals. `reef scenario mount
<scenario> recipe.yaml` mounts it on a scenario of a running Reef.

## `run.sh`

1. Set environment variables (port, token, scenario, work dir).
2. Start `reef serve -c serve.yaml` in the background; wait for `/healthz`.
   `reef serve` finds the checkout that holds the `recipes/` package, above
   the YAML, and puts it on the import path of every process it starts.
   Then start the recipe on the scenario that the harness uses. For a recipe directory:
   `reef recipe run <scenario> <directory> --model <model> --config @config.json`.
   For a recipe file: `reef scenario mount <scenario> recipe.yaml`.
3. Run the driver, `run.py`, which runs the Harbor task through reef-eval.
   reef-eval resolves the agent `harness:HarborAgent`. `basic/` installs
   `harness/` once with `pip install -e`; an example that runs the driver in a
   `uv run` environment adds `--with-editable "$PWD"` (installs `harness/`)
   and `--with reef-client`.

See `basic/run.sh` for the minimal version (35 lines). `tttd/examples/tttd/run.sh`
adds model download and GPU stack startup.

## harbor/`task.toml`

Declares the task metadata, timeouts, and resource limits:

```toml
version = "1.0"

[metadata]
author_name = "Reef"
difficulty = "easy"
category = "integration"
tags = ["reef", "harbor"]

[verifier]
timeout_sec = 30.0

[agent]
timeout_sec = 300.0

[environment]
build_timeout_sec = 120.0
cpus = 1
memory_mb = 512
storage_mb = 1024
gpus = 0
```

## harbor/`instruction.md`

The prompt shown to the model. Keep it self-contained: the harness reads it
from Harbor's `instruction` argument and passes it to the model.

## harbor/`solution/` (optional)

Seed or initial solution files the harness loads to bootstrap its search. The harness reads them at startup (e.g. to
seed a PUCT archive or provide a baseline the model must improve on).

Not every task needs this — `basic/` has none; `tttd/examples/tttd/` seeds its archive with an empty program at
runtime; the `polyomino_packing` task of `tttd/examples/guidance_ttt/` loads its seed library from `solution/`. The
directory is a convention for when the task ships concrete starting points that are too large or too structured to
inline in code.

## harbor/environment/`Dockerfile`

The container the verifier runs in. Minimal:

```dockerfile
FROM debian:bookworm-slim
WORKDIR /workspace
```

## harbor/tests/`test.sh`

The verifier script. Harbor runs it inside the environment container after
`run()` returns. Write a float to `/logs/verifier/reward.txt`:

```sh
#!/bin/sh
set -eu
if [ -f /workspace/answer.txt ] && [ "$(cat /workspace/answer.txt)" = "391" ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
```

## Tests

Unit tests for the harness live in `tests/recipes/<directory>/`, such as
`tests/recipes/tttd/test_tttd_harness.py`. They import directly from
`recipes.<method>.examples.<example>.harness.*` — the test inserts
`REPO_ROOT` into `sys.path` so `recipes/` is importable and each `examples/`
directory resolves as a namespace package (each example's `harness/` has its own `__init__.py`, but
the example directory itself does not).

## Self-containment

Each example must be fully self-contained: no cross-example Python imports.
If two examples share a pattern (scoring, sandboxing, search), each copies
its own copy. The only shared dependencies are external: `reef_client`,
`harbor`, and the `reef` package itself (for `reef serve`).
