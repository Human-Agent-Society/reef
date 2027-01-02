# Continual environments

Continual environments turn the failures of a policy's live traffic into training tasks. The failed sessions go to
the Reef Platform's generation service, which builds Harbor tasks from them, and the policy trains on those tasks. The
recipe is beta: no learning results are published yet.

- **You will:** serve Qwen3.5-9B on Slime, send it scored traffic, and train it on tasks built from its failed
  sessions.
- **You need:** a Reef Platform with a generation spec and an access token, and one Linux node with 8 GPUs of 80 GB.
  [Requirements](#requirements) lists each.

## Requirements

- A Reef Platform whose generation Cell runs a spec with:
  - a mine stage that reads the run source `traffic` (one folder `<session folder>/session.json` for each session);
  - a build stage named by `stage`. Each task that the build stage publishes names its session's folder among its
    source records.
- The Platform's generation API with keyed starts (`request_id`), the publications of a run, and the archive of one
  published task revision. The Platform must keep a start's request ID with its run as long as the run of the
  recipe goes on, since a round can send a start again.
- A workspace access token with the scope `generators:write`. The recipe reads it from `GENERATION_ACCESS_TOKEN`.
- For the example: one Linux node with 8 GPUs of 80 GB in the Reef image
  ([docker/README.md](../../../docker/README.md)), 4 for the actor, 3 for Slime's rollout engines and 1 for Reef's
  serving engine, and a local copy of `Qwen/Qwen3.5-9B`.
- Docker on the host of Reef, for the rounds, the checks and the training rollouts.

## Run the example

The deployment file is [`serve.yaml`](examples/terminalworld/serve.yaml). Copy the recipe directory and the config,
since both name your Platform:

```bash
cp -R recipes/beta/continual_envs/recipe my-continual-envs
cp recipes/beta/continual_envs/examples/terminalworld/config.json config.json
```

In `my-continual-envs/recipe.yml`, add the host of the Platform to `src.egress`, with the host of its signed task
downloads when it redirects to one. In `config.json`, set `service_url`, `spec` and `generator`. An `http` URL sends the
access token and the sessions unencrypted: use one only in a network that you trust.

Start Reef. The two flags are for Linux, where the containers of the rounds need an address of Reef
([Run the example](../../minimal/README.md#run-the-example) of `minimal` explains them). With them, other machines may
reach Reef, so the first lines make a random token, in a file that only you can read. With Docker Desktop, leave out the
flags:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token) GENERATION_ACCESS_TOKEN=rft_...
export REEF_CONTINUAL_ENVS_STATE_DIR="$PWD/work/continual-envs" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
reef serve -c recipes/beta/continual_envs/examples/terminalworld/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

In a second terminal, start the recipe directory on the scenario of the traffic, and then
[send the traffic](#the-traffic):

```bash
export REEF_TOKEN=$(cat ~/.reef-token) REEF_CONTINUAL_ENVS_MODEL_PATH=/models/Qwen3.5-9B
reef recipe run traffic my-continual-envs --model "$REEF_CONTINUAL_ENVS_MODEL_PATH" --config @config.json
```

`reef recipe status traffic` shows the runs, and `reef recipe stop traffic RUN_ID` stops one.

### The traffic

Send the traffic to the scenario `traffic`:

- Each model call of a session has the header `x-reef-tag-source: traffic` (`source_tag`).
- Each session ends with one `POST /reef/report`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `references` | list of strings | yes | The receipt of the session's last call. Without it, the report is no session |
| `score` | number | yes | The score of the session, from 0 to 1. A session at or below `max_score` is a failure. One without a score fills the window, but builds no task |
| `feedback` | string or object | no | Goes to the generation service with the session. The report's `metadata` does not |

`reef.harness.harbor.rollouts.TaskRolloutRunner` with `labels={"source": "traffic"}` and `is_reporting=False` runs such
sessions on Harbor tasks. The client then reports its own score with `ReefClient.report`.

### How a round goes

A round is short: it looks at everything that is under way, does what it can, and says when to look again. In order:

1. When the running job ended, it keeps the rewards of each task, reviews the pool when a review is due, and proposes
   the trained artifact, which then serves.
2. It reads the new reports. Each window of `window_sessions` sessions gives one run of the generation service, of the
   sessions that scored at most `max_score`. A new window starts only while the pool has room and fewer than 16 windows
   are under way. The other reports wait in Reef.
3. It downloads the tasks that the runs published since the last look, names in each one the records of its sessions,
   and registers them as candidates.
4. It evaluates the candidates with Harbor's `oracle` agent, which must score exactly 1, and then with `nop`, which must
   score less. The tasks that pass join the pool.
5. When no job runs, it trains `slime_dataset` on the first `job_tasks` tasks of the pool's queue. After the job, these
   tasks wait again behind the others, until a review retires them.

While a run of the service works, or a job trains and the pool has room, the next round opens after `poll_seconds`. Else
it opens when the check or the job ended, or when enough reports came for the next window.

The state of the script keeps the progress in pieces below Reef's limit of 1 MiB for one value, so a large pool fits. It
also keeps one small value for each reported session and each accepted task: a session goes out once, and a task name
trains as one task, however long the run is. The session files of each window, at most `max_source_bytes`, stay in the
state until its run ended and its tasks are registered.

A round that stops goes on in its next attempt: a start is sent again with the same session files and request ID, also
when Reef no longer keeps the records, and each task and job is registered once. When a round stops while it registers
tasks, the next attempt downloads their archives again. These tasks wait while the service does not give one of the
archives; the others go on. A service that is down stops only its own steps. A window whose start was refused or
whose run ended without a task starts again, up to nine times.

## What it trains

The served model's weights, on Harbor tasks built from its own failures. Each job trains `slime_dataset`, Slime's own
GRPO loop, with the rewards of the tasks' verifiers. The traffic itself needs no verifier: each session ends with the
score of a judge.

The spec of the generation service mines environments from the failed sessions, and builds and reviews the tasks. Later
windows hold traffic of the trained policy.

After three failed jobs in a row, the run ends, and its `reason` gives the error of the last one. Correct the config or
the deployment, and start the recipe again.

## When to use it

- A policy that serves live traffic with a scored outcome for each session, where the failures can become tasks.
- A deployment changes how tasks are built by changing the generation spec, not this recipe.

For tasks that the policy writes itself, use [SPADE](../spade/README.md). To train on tasks that you have, such
as TMax, and vary them, use [AutoEnvScaling](../autoenvscaling/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe.yml`](recipe/recipe.yml), into which `reef recipe run --config` merges. When a required
key is empty, the run ends in its first round, and its `reason` names the key:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `service_url` | string | required | The Platform's URL |
| `spec` | string | required | The generation spec, `<name>` or `<name>@<version>` |
| `generator` | string | required | The service's generator, whose tables and stage memory every run of the scenario shares |
| `token_env` | string | `GENERATION_ACCESS_TOKEN` | The variable of the access token, a name of `src.secrets`. It cannot start with `REEF_` |
| `stage` | string | `tasks` | The spec's build stage whose published tasks come back |
| `params` | object | `{}` | The run's parameters, such as `per_failure` |
| `targets` | object | `{}` | The targets of each stage |
| `source_tag` | string | `source=traffic` | The tag of each call of a session, `<name>=<value>` of the header `x-reef-tag-<name>` |
| `window_sessions` | integer | 64 | The sessions of one window |
| `max_score` | number | 0.5 | The highest score of a failure; 1 sends every scored session |
| `max_source_bytes` | integer | 15728640 | The most bytes of the session files of one run (15 MiB). A session that does not fit is left out |
| `stall_seconds` | number | 7200 | A run whose progress stops for this long is cancelled |
| `poll_seconds` | number | 300 | The seconds between two looks at the runs. Each look is a round, which starts a container |
| `check_tasks` | boolean | `true` | Check each candidate with the oracle and nop agents, in the sandbox provider of `sandbox.tasks.provider` |
| `check_concurrency` | integer | 8 | The most sandboxes of one check |
| `job_tasks` | integer | 8 | The tasks of one job, Slime's `rollout-batch-size` |
| `pool_capacity` | integer | 256 | A new window starts only while the training pool holds fewer tasks |
| `review_interval` | integer | 16 | The jobs between two reviews of the pool; 0 for no review |
| `review_window` | integer | 32 | The last rewards of a task that a review reads |
| `review_band_low`, `review_band_high` | number | 0.0625, 0.9375 | A review retires a task whose mean reward is outside this band |
| `review_min_reward_std` | number | 0 | A review also retires a task whose rewards have a lower standard deviation |
| `job_parameters` | object | `{}` | The parameters of each job, such as the agent of the rollouts (`harbor`) and Slime's `options` |

### Deployment file

The example is [`serve.yaml`](examples/terminalworld/serve.yaml). The keys that matter for this recipe:

- `reef.recipe-sources` and `reef.recipe-api-url`: the two keys that run recipe directories.
- `sandbox.tasks.provider`: where the rounds and the checks run, `docker` by default. The training rollouts run in the
  `sandbox` of `job_parameters`.
- `training.options`: Slime's options, such as the GPUs and the parallel layout.

See [the deployment file](../../../docs/reference/configuration.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst) for every key.

## Results

No measured results. The tests check the rounds against a stand-in of the generation service.

## Files

```text
continual_envs/
  recipe/recipe.yml        the manifest of the recipe directory, with its config
  recipe/environment/      the image of the rounds
  recipe/src/run.py        one round: the job, the traffic, the runs, the checks and the next job
  recipe/src/sessions.py   the traffic sessions, and the folders that a run reads
  recipe/src/service.py    the client of the Reef Platform's generation API
  recipe/src/task_files.py the records of the sessions in each task's task.toml
  recipe/src/pool.py       the training pool and its reviews
  recipe/src/progress.py   the progress of the script in the state of the run
  examples/terminalworld/
    serve.yaml             Qwen3.5-9B on Slime, one node of 8 GPUs, on a replay of TerminalWorld traffic
    config.json            the config of the run
```

The tests are in [`tests/recipes/continual_envs/`](../../../tests/recipes/continual_envs/).
