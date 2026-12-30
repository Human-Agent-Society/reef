# Basic

The simplest recipe: it reads the reports of a scenario and ends with their mean score. It trains nothing, so it needs
no GPU and no training backend. Its example runs one task through Reef. Copy it to start a recipe or an example
([How to write a new recipe or example](../README.md#start-from-a-small-example)).

- **You will:** run one task through Reef, see Reef record the call and the report, and read the result of a recipe run.
- **You need:** the Reef environment of this checkout, Docker, and a key for the provider in
  [`serve.yaml`](examples/arithmetic/serve.yaml) (`gpt-4o` at `https://api.openai.com`; edit the file for another
  provider).

## Run the example

```bash
pip install -e recipes/basic/examples/arithmetic
export REEF_UPSTREAM_API_KEY=sk-...
recipes/basic/examples/arithmetic/run.sh
```

`run.sh` does these steps:

1. It starts `reef serve` with `serve.yaml`, a random token and its state in `work/`, and waits for `/healthz`.
2. It runs `run.py`, which prints `rollout reward: ...`. The task asks for `17 * 23` in `/workspace/answer.txt`. The
   harness asks the model through Reef and writes the answer. The verifier gives reward 1 for `391`, else 0. The harness
   sends the reward to Reef as a report that references the call.
3. It starts the recipe on the harness's scenario, waits until the run ends, and prints its result:

   ```text
   "state": "finished",
   "reason": "read 1 reports: the mean score is 1.000",
   ```

The script fails when the run fails. The state stays in `work/`, so a second start reads two reports. The service log
is `work/reef.log`.

The rounds run in Docker containers, which reach Reef on the host. On Linux, `run.sh` gives them the address of the host
on Docker's bridge, `172.17.0.1`. Set `DOCKER_BRIDGE` when yours has another one: `docker network inspect bridge` shows
it as `Gateway`.

To run the recipe on another scenario:

```bash
reef recipe run SCENARIO recipes/basic/recipe --config '{"reports": 10}'
reef recipe status SCENARIO
```

### With a local model

[`serve-sglang.yaml`](examples/arithmetic/serve-sglang.yaml) is the same deployment on a local SGLang engine, which
needs a GPU. `run.sh` does not use it, so start the parts yourself:

1. Set `MODEL` in `run.py` to a Hugging Face repository or a model directory, such as `Qwen/Qwen2.5-7B-Instruct`.
2. Start Reef:

   ```bash
   export REEF_TOKEN="$(openssl rand -hex 16)"
   reef serve -c recipes/basic/examples/arithmetic/serve-sglang.yaml
   ```

   On Linux, add `--reef.recipe-api-url http://172.17.0.1:8900`.

3. When `/healthz` answers, run `python recipes/basic/examples/arithmetic/run.py` in a second terminal with the same
   `REEF_TOKEN`, then `reef recipe run basic-arithmetic recipes/basic/recipe`.

The engine starts with that model when the scenario first serves, and serves only that model.

## What it trains

Nothing: [`recipe.yml`](recipe/recipe.yml) has `target: none`. A round reads all reports of the scenario. When enough of
them came, the script ends the run, and the reason of the run holds the number of reports and their mean score. Else the
next round opens when the missing reports came. Reef refuses a report without a score while the recipe runs.

## When to use it

To check a deployment, an agent and its reports before you train. To train the model on the runs that pass your check,
use [`minimal`](../minimal/README.md).

## Configuration

Recipe config, in [`recipe.yml`](recipe/recipe.yml):

- `reports` (1): the reports with a score that the run waits for.

Deployment file ([settings](../../docs/reference/configuration.rst)): `inference` names the provider or the engine. It
names no model: the harness creates its scenario with `MODEL` of `run.py`.

## Results

No measured results.

## Files

```text
basic/
  recipe/
    recipe.yml              the manifest
    report.schema.json      a report needs a score
    environment/Dockerfile  the image of each round
    src/run.py              the script of each round
  examples/arithmetic/
    harbor/                 the task: instruction.md, task.toml, environment/Dockerfile, tests/test.sh
    harness/
      __init__.py           exports HarborAgent lazily
      agent.py              HarborAgent: one model call through Reef, then the report of the verifier's reward
      report.py             post_report: the verifier's reward as a Reef report
    serve.yaml              the deployment file: Reef in front of an HTTP provider
    serve-sglang.yaml       the deployment file for a local SGLang engine
    run.py                  runs the task once through reef-eval
    run.sh                  starts Reef, runs run.py, then runs the recipe
    pyproject.toml          makes harness/ importable
```

The tests are [`tests/recipes/basic/`](../../tests/recipes/basic/), and
[`test_example_startup.py`](../../tests/contributing/test_example_startup.py) and
[`test_example_entrypoints.py`](../../tests/contributing/test_example_entrypoints.py) in `tests/contributing/`.
