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
    with four GPUs: two to train the model and two to serve it.
  - Docker on the host of Reef, for the rounds.
  - CORAL at the commit that the adapter is written against, the CLI of a CORAL agent runtime on `PATH`, such as
    `opencode`, and a CORAL task.

## Run the example

There is no example task: you bring a CORAL task of your own. `recipe/` is a recipe directory, whose script Reef runs
in rounds. `examples/` holds the deployment file, and the side that you run: it connects CORAL to Reef and reports its
attempts.

### 1. Start Reef

[`examples/serve.yaml`](examples/serve.yaml) trains a LoRA of Qwen3-8B with Slime on two GPUs, and serves it on two
others. No run has tested its GPU settings yet. Make a random token once, in a file that only you can read, and start
Reef with it. The two flags are for Linux: with Docker Desktop, leave them out
([minimal](../../minimal/README.md#run-the-example) explains them).

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_CORAL_STATE_DIR="$PWD/work/coral"
reef serve -c recipes/beta/coral/examples/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

### 2. Start the recipe

When `/healthz` answers, open a second terminal. Start the recipe on the scenario of the CORAL run, from the root of the
checkout:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)    # the token of step 1
reef recipe run coral-demo recipes/beta/coral/recipe --model Qwen/Qwen3-8B \
  --config @recipes/beta/coral/examples/config.json
```

[`config.json`](examples/config.json) holds Slime's options of each job. They train one group of four attempts in each
job, the recipe's defaults. `tttd` needs a `kl-coef` above 0. The command also creates the scenario. Do this before
CORAL starts: the inference routes serve only a scenario that exists.

### 3. Connect CORAL

Install CORAL and Reef's client in the environment that runs CORAL. It needs Python 3.12 or 3.13, since the adapter reads
conversations with Reef's own rule:

```bash
pip install "reef-client>=0.20" \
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

[`litellm_config.yaml`](examples/litellm_config.yaml) makes Reef the only upstream of the gateway. Its
`return_response_headers` lets the adapter read Reef's receipts.

[`run_coral.py`](examples/run_coral.py) runs CORAL's `AgentManager` with the adapter and the watcher, in place of
`coral start`. Copy both files into the directory of your task, beside `task.yaml`:

```bash
cp recipes/beta/coral/examples/{litellm_config.yaml,run_coral.py} /path/to/your/task/
cd /path/to/your/task
```

Its constants name the address of Reef, the scenario and the run: give each run a new `RUN_ID`. It keeps its files in
`work/coral`.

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
| `metadata.coral.calls` | list of strings | no | The receipts of the attempt's own calls. An agent keeps one conversation over its attempts, and only these calls of it train. Without the list, every call of the conversations trains |
| `metadata.coral.agent_id`, `status`, `run_id` | string | no | Where the attempt comes from; the recipe does not read them |
| `feedback` | string or object | no | The grader's feedback; the recipe does not read it |

### The rounds

The scored attempts that start from one parent commit form a group, and each group trains with the built-in `tttd`
algorithm, TTT-Discover's: grouped leave-one-out advantages, with a KL penalty to the base model. Later attempts run on
the new weights.

Each round:

1. Reads the reports after the last job. A report is one graded attempt, with `metadata.coral`.
2. Puts the attempts of one parent commit (of no parent: the root) in groups of `group_size`, the first report of a
   commit counting; a parent's later siblings form a new group. A complete group trains when one artifact served all
   its attempts' own calls, and that artifact is not stale (`max_artifact_lag`); another group is left as a whole.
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
- The adapter reads and replaces internal parts of CORAL's gateway
  ([`gateway_launcher.py`](examples/adapter/gateway_launcher.py)). It is written against CORAL commit `0123dfb`.

## Configuration

Recipe config, the keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run`
changes:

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
- `inference.options.tool-call-parser` and `inference.handler-config.tool_call_parser`: the format of the model's tool
  calls, which CORAL's agents need.

See the [settings reference](../../../docs/reference/configuration-settings.rst) for the shared settings.

## Results

No measured results. The tests check the wiring, not learning.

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
  examples/              the deployment and the side that you run, which Reef does not upload
    serve.yaml           a deployment on four GPUs
    config.json          the Slime job parameters, for --config of reef recipe run
    litellm_config.yaml  CORAL's gateway with Reef as its upstream; copy it into your task
    run_coral.py         runs CORAL with the adapter and the watcher; copy it into your task
    adapter/             the package that run_coral.py imports
      middleware.py        ReefGatewayMiddleware: Reef scenario and tag headers on the gateway's calls, and receipts
      gateway_launcher.py  puts the middleware inside CORAL's gateway
      journal.py           CallJournal: the append-only journal of the gateway's calls
      watcher.py           AttemptWatcher: reports each finalized attempt once
      reporter.py          AttemptReport: one attempt as a POST /reef/report
```

The tests are in [`tests/recipes/coral/`](../../../tests/recipes/coral/). `test_coral_round_script.py` runs the round
script against a Reef app with a stub trainer, and checks the groups, rewards and calls that its job trains.
`test_coral_examples.py` checks the files of `examples/`. The other tests run the adapter without CORAL.
