# Coral

Test-time training of the served model on a [CORAL](https://github.com/Human-Agent-Society/CORAL) task. CORAL's
coding agents work on one problem in git worktrees, and every model call goes through Reef. The graded attempts train
the model, and later attempts run on the new weights. The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422));
[issue #3](https://github.com/Human-Agent-Society/reef/issues/3) tracks the experiment.

- **You will:** connect your CORAL run to Reef, and train a LoRA of the served model on the scores of its attempts.
- **You need**, from a Reef checkout:
  - The [Reef GPU image](../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the [command for recipe rounds](../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
    with GPUs to train and to serve the model.
  - Docker on the host of Reef, for the rounds.
  - CORAL at the commit that the adapter is written against, the CLI of a CORAL agent runtime on `PATH`, such as
    `opencode`, and a CORAL task.

## Run the example

There is no example task: you bring a CORAL task of your own. `recipe/` is a recipe directory, whose script Reef runs
in rounds. The other modules of this directory run on your side. They connect CORAL to Reef and report its attempts.

### 1. Start Reef

The deployment file needs the two keys that run recipe directories (`reef.recipe-sources` and `reef.recipe-api-url`, as
in [minimal](../../minimal/README.md#run-the-example)), and Slime as its `training.backend`. TTT-Discover's
[`serve.yaml`](../../tttd/examples/tttd/serve.yaml) trains the same algorithm on Qwen3-8B, and shows the other keys:
the GPUs, the engines and the LoRA flags. It listens on every address of the host, so other machines may reach Reef.
Make a random token once, in a file that only you can read, and start Reef with it:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
```

### 2. Start the recipe

Write Slime's options of each job to `coral-config.json`, such as:

```json
{
  "job_parameters": {
    "options": {
      "num-rollout": 100000000,
      "rollout-batch-size": 1,
      "n-samples-per-prompt": 4,
      "global-batch-size": 4,
      "optimizer": "adam",
      "lr": 4e-5,
      "lr-decay-style": "constant",
      "kl-coef": 0.1,
      "rollout-temperature": 1,
      "rollout-max-response-len": 4096
    }
  }
}
```

These options train one group of four attempts in each job, the recipe's defaults. `tttd` needs a `kl-coef` above 0.
Then start the recipe on the scenario of the CORAL run, from the root of the checkout:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)    # the token of step 1
reef recipe run coral-demo recipes/beta/coral/recipe --model Qwen/Qwen3-8B --config @coral-config.json
```

The command also creates the scenario. Do this before CORAL starts: the inference routes serve only a scenario that
exists.

### 3. Connect CORAL

Install CORAL and Reef's client in the environment that runs CORAL:

```bash
pip install reef-client \
  "coral @ git+https://github.com/Human-Agent-Society/CORAL.git@0123dfb939b35228cf2c1fde224cd0561e727408"
```

In `task.yaml` of your CORAL task, send the agents' calls through CORAL's gateway:

```yaml
agents:
  runtime: opencode
  model: openai/reef-policy
  gateway:
    enabled: true
    port: 8091
    config: "./litellm_config.yaml"
run:
  stop:
    max_real_attempts: 32    # CORAL stops the run after this many attempts; a group needs four of one parent
```

In `litellm_config.yaml`, beside it, make Reef the only upstream. `return_response_headers` lets the adapter read
Reef's receipts:

```yaml
model_list:
  - model_name: reef-policy
    litellm_params:
      model: openai/reef-policy
      api_base: os.environ/REEF_API_BASE
      api_key: os.environ/REEF_TOKEN
litellm_settings:
  drop_params: true
  return_response_headers: true
```

Then run CORAL's `AgentManager` with the adapter and the watcher, in place of `coral start`. Save this as
`run_coral.py`:

```python
import os
import threading
from pathlib import Path

from coral.agent.manager import AgentManager
from coral.config import CoralConfig

from recipes.beta.coral import AttemptWatcher
from recipes.beta.coral.gateway_launcher import attach_reef_adapter_to_agent_manager

REEF_URL = "http://127.0.0.1:8900"
SCENARIO = "coral-demo"
RUN_ID = "coral-1"  # a new one for each run
TASK = Path("path/to/your/task").resolve()  # holds task.yaml and litellm_config.yaml
WORK = Path("work/coral").resolve()

os.environ["REEF_API_BASE"] = f"{REEF_URL}/v1"  # litellm_config.yaml reads it, and REEF_TOKEN
config = CoralConfig.from_yaml(TASK / "task.yaml")
config.task_dir = TASK
config.workspace.repo_path = str((TASK / config.workspace.repo_path).resolve())
config.workspace.results_dir = str(WORK / "results")
config.run.session = "local"
manager = AgentManager(config, verbose=True, config_dir=TASK)

# Before start_all: the middleware goes into the gateway when the manager starts it, before any agent calls it.
journal = attach_reef_adapter_to_agent_manager(
    manager, scenario=SCENARIO, journal_path=WORK / "calls.jsonl", extra_tags={"coral-run": RUN_ID}
)
manager.start_all()

# After start_all: the manager then knows the directory of the run's attempts.
watcher = AttemptWatcher(
    coral_dir=manager.paths.coral_dir,
    journal=journal,
    reef_url=REEF_URL,
    scenario=SCENARIO,
    run_id=RUN_ID,
    token=os.environ["REEF_TOKEN"],
    state_path=WORK / "reported.json",
)
stop = threading.Event()
reporting = threading.Thread(target=watcher.run, args=(stop,), daemon=True)
reporting.start()
try:
    manager.monitor_loop()  # until the run stops, by its attempt budget or with Ctrl+C
finally:
    manager.stop_all()
    stop.set()
    reporting.join(timeout=60)  # the watcher reports once more after the stop
    if reporting.is_alive():
        print("The reports did not finish in time: Reef may not have the last attempts")
    else:
        watcher.poll_once()  # what an error in the thread left unreported
```

Run it with a [client token](../../../docs/user-guide/production.rst#give-a-client-a-token) of the scenario, which you
make in the environment of Reef. It opens only the calls, reports and reads of `coral-demo`, so the agents' gateway
does not hold the token of the deployment. `PYTHONPATH` names the Reef checkout, which holds `recipes/`:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)    # the token of step 1
CLIENT_TOKEN=$(reef token create coral-demo --expires-in 30d)
REEF_TOKEN=$CLIENT_TOKEN PYTHONPATH=/path/to/reef python run_coral.py
```

- The launcher puts `ReefGatewayMiddleware` inside CORAL's gateway. The middleware names the scenario, the agent and
  the commit on each model call, and writes the call's receipt to the journal, `calls.jsonl`.
- The watcher reads the attempts that CORAL has graded, and reports each one once: its score, its calls from the
  journal, and its commit and parent commit. `reported.json` keeps what it reported, so a restart repeats nothing.
  An attempt that got no score, such as one that crashed, cannot train: the watcher sends no report for it.
- If your code builds CORAL's `GatewayManager` itself, call `attach_reef_adapter` between its construction and its
  `start()` instead.

Read the runs of the scenario, and stop one:

```bash
reef recipe status coral-demo
reef recipe stop coral-demo RUN_ID
```

## What it trains

The served model's weights. The feedback is CORAL's grader score of each attempt.

### The report

The watcher sends one `POST /reef/report` for each graded attempt, with these fields. A client of your own must send
the required ones:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `references` | list of strings | yes | The receipt of the last call of each conversation of the attempt |
| `score` | number | yes | The grader's score of the attempt. While the recipe runs, Reef answers 400 to a report without it |
| `metadata.coral.commit_hash` | string | yes | The commit of the attempt. Its first report counts |
| `metadata.coral.parent_hash` | string or null | no | The commit that the attempt started from, which names its group; null for the root |
| `metadata.coral.agent_id`, `status`, `run_id` | string | no | Where the attempt comes from; the recipe does not read them |
| `feedback` | string or object | no | The grader's feedback; the recipe does not read it |

### The rounds

The scored attempts that start from
one parent commit form a group, and each group trains with the built-in `tttd` algorithm, TTT-Discover's: grouped
leave-one-out advantages, with a KL penalty to the base model. Later attempts run on the new weights.

Each round:

1. Reads the reports after the last job. A report is one graded attempt, with `metadata.coral`.
2. Puts the attempts of one parent commit (of no parent: the root) in groups of `group_size`, the first report of a
   commit counting; a parent's later siblings form a new group. A complete group trains when one artifact served all
   its calls, and that artifact is not stale (`max_artifact_lag`); another group is left as a whole.
3. Once complete groups hold `job_samples` attempts, registers them (each attempt's calls one sample, the score its
   reward), each group one comparison set (the record's `calls` and `group` in `register_set`), and trains `tttd`. The
   next round proposes the trained artifact, and the recipe, which has no tests, serves it. That round starts no job.

An attempt whose calls have different `tools` does not train, and does not count for its group: one sample has one list
of tools.

A group that is not complete when a job trains is left: its later siblings would run on the new version. Without
enough complete groups, a round waits for more reports.

## When to use it

- A CORAL task: several coding agents, graded attempts on one problem, and a model that Reef serves and trains.

For one problem without CORAL's runtime, use [TTT-Discover](../../tttd/README.md).

Known limitations:

- A parent commit with fewer than `group_size` scored attempts never trains.
- The adapter reads and replaces internal parts of CORAL's gateway ([`gateway_launcher.py`](gateway_launcher.py)). It
  is written against CORAL commit `0123dfb`.

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` merges into it):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `group_size` | integer | 4 | The scored attempts of one parent that make a group, at least 3: `tttd` has no finite advantages for a group of two |
| `job_samples` | integer | 4 | The attempts of one job, in complete groups: a multiple of `group_size` |
| `max_artifact_lag` | integer | 0 | How many versions older than the serving one the version that ran a group may be |
| `job_parameters` | object | `{}` | The parameters of each job. On Slime, `options` holds the training hyperparameters, such as `lr` and `kl-coef` |

- **`max_artifact_lag`.** CORAL's agents work on while a job trains: with 0, a group with an attempt of an older version
  does not train. The versions that a round of this run found serving count, not one that served only between two rounds.
- **The batch on Slime.** Set `global-batch-size` to `job_samples`, `n-samples-per-prompt` to `group_size`, and
  `rollout-batch-size` to the groups of one job, `job_samples` divided by `group_size`.
- **Large groups.** A group whose attempts have more than 10000 calls together, the limit of one `register_set`, does not
  train.

Deployment file (`serve.yaml`, [the deployment file](../../../docs/reference/configuration.rst)):

- `reef.recipe-sources` and `reef.recipe-api-url`: the two keys that run recipe directories.
- `training.options`: the other Slime options, such as the GPUs and the LoRA rank.

See the [settings reference](../../../docs/reference/configuration-settings.rst) for the shared settings.

## Results

No measured results. The tests check the wiring, not learning.

## Move from `CoralRecipe`

The recipe class `recipes.beta.coral.recipe:CoralRecipe` is gone. A scenario that still mounts it does not load.

1. Before you upgrade Reef, unmount the recipe from each such scenario. The scenario keeps its records and versions:

   ```bash
   export REEF_URL=http://127.0.0.1:8900    # the address of the deployment
   export REEF_TOKEN=reef-local             # its token
   curl -sS -f -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": null}' "$REEF_URL/reef/scenarios/SCENARIO/update"
   ```

2. Move the settings of the recipe file to `config` of the recipe directory (`--config`):

   | Recipe file | Recipe directory |
   |---|---|
   | `recipe.samples.group-size` (4) | `group_size` (4), at least 3 |
   | `recipe.jobs.job-samples` | `job_samples` (4) |
   | `recipe.config.job-parameters` | `job_parameters` |

3. After the upgrade, start the recipe directory on a new scenario, and name that scenario in `run_coral.py`. On the
   old scenario, the first round would start at the oldest report that Reef keeps, and could train again what
   `CoralRecipe` already trained. The new scenario starts from the model of `--model`.

## Files

```text
coral/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    report.schema.json   what Reef requires of a report: a score
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train tttd on complete sibling groups
  __init__.py            exports the client side
  middleware.py          ReefGatewayMiddleware: Reef scenario and tag headers on CORAL's gateway calls, and receipts
  gateway_launcher.py    puts the middleware inside CORAL's gateway
  journal.py             CallJournal: the append-only journal of the gateway's calls
  watcher.py             AttemptWatcher: reports each finalized attempt once
  reporter.py            AttemptReport: one attempt as a POST /reef/report
```

The tests are in [`tests/recipes/coral/`](../../../tests/recipes/coral/). `test_coral_round_script.py` runs the round
script against a Reef app with a stub trainer, and checks the groups, rewards and calls that its job trains.
