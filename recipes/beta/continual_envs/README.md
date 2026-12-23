# Continual environments

Continual environments turn the failures of a policy's live traffic into training tasks. The failed sessions go to
the Reef Platform's generation service, which builds Harbor tasks from them, and the policy trains on those tasks. The
recipe is beta: no learning results are published yet.

**Use the recipe directory, `recipe/`**, whose rounds run the whole method. The recipe classes of this directory, with a
[recipe file](#run-the-older-recipe-file), are the older form of the same method.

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
  published task revision. The Platform must keep a start's request ID with its run as long as a generation can start
  again.
- A workspace access token with the scope `generators:write`. The recipe directory reads it from
  `GENERATION_ACCESS_TOKEN`, and the recipe file from `REEF_ACCESS_TOKEN`.
- For the example: one Linux node with 8 GPUs of 80 GB in the Reef image ([docker/README.md](../../../docker/README.md)),
  4 for the actor, 3 for Slime's rollout engines and 1 for Reef's serving engine, and a local copy of `Qwen/Qwen3.5-9B`.
- Docker and the `harbor` command line on the training host, for the training rollouts and the checks of the recipe
  classes.

## Run the example

The deployment is the example's [`serve.yaml`](examples/terminalworld/serve.yaml) without its `generator` section, with
the two keys that run recipe directories. It needs Docker on the host of Reef for the rounds, and an evaluation service
that runs Harbor tasks for the checks:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: ${REEF_CONTINUAL_ENVS_STATE_DIR}/recipe-sources
  # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
  recipe-api-url: http://host.docker.internal:8900
```

Docker Desktop gives the host this name, and Docker on Linux does not. There, the two flags of the start command below
replace `reef.host` and `reef.recipe-api-url` ([Run the example](../../minimal/README.md#run-the-example) of `minimal`
explains them). Keep `reef.tokens`.

Copy the recipe directory and the config of the example:

```bash
cp -R recipes/beta/continual_envs/recipe my-continual-envs
cp recipes/beta/continual_envs/examples/terminalworld/config.json config.json
```

In `my-continual-envs/recipe.yml`, add the host of the Platform to `src.egress`, with the host of its signed task
downloads when it redirects to one. In `config.json`, set `service_url`, `spec` and `generator`. An `http` URL sends the
access token and the sessions unencrypted: use one only in a network that you trust.

Start Reef with `my-serve.yaml`, your copy of the deployment file. With the two flags, other machines may reach Reef, so
the first lines make a random token, in a file that only you can read. With Docker Desktop, leave out the flags:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token) GENERATION_ACCESS_TOKEN=rft_...
export REEF_CONTINUAL_ENVS_STATE_DIR="$PWD/work/continual-envs" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
reef serve -c my-serve.yaml --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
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

1. When the running job ended, it keeps the rewards of each task, reviews the pool when a review is due, and proposes the
   trained artifact, which then serves.
2. It reads the new reports. Each window of `window_sessions` sessions gives one run of the generation service, of the
   sessions that scored at most `max_score`. A new window starts only while the pool has room and fewer than 16 windows
   are under way. The other reports wait in Reef.
3. It downloads the tasks that the runs published since the last look, names in each one the records of its sessions, and
   registers them as candidates.
4. It evaluates the candidates with Harbor's `oracle` agent, which must score exactly 1, and then with `nop`, which must score
   less. The tasks that pass join the pool.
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

### Run the older recipe file

```bash
export REEF_TOKEN=reef-local REEF_CONTINUAL_ENVS_STATE_DIR="$PWD/work/continual-envs"
export REEF_CONTINUAL_ENVS_MODEL_PATH=/models/Qwen3.5-9B PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export REEF_PLATFORM_URL=https://console.example REEF_ACCESS_TOKEN=rft_...
export REEF_GENERATION_SPEC=terminal-failures REEF_GENERATION_GENERATOR=terminalworld-continual
reef serve -c recipes/beta/continual_envs/examples/terminalworld/serve.yaml
reef scenario mount traffic recipes/beta/continual_envs/examples/terminalworld/recipe.yaml
```

Then send [the same traffic](#the-traffic).

A round starts when a whole window of 64 sessions waits. The rewards of each task's first rollout are in the state
document `results/<generation>` of the task store `generated-tasks`.

## What it trains

The served model's weights, on Harbor tasks built from its own failures. The traffic needs no verifier: each session
ends with the score of a judge. [How a round goes](#how-a-round-goes) gives the steps of the recipe directory.

With the recipe file, each round of the generated-task method runs these steps:

1. The round takes one window of sessions. It sends the sessions that scored at most `max_score` to a new run of the
   generation service.
2. The run's spec mines environments from the failures, builds and reviews tasks, and keeps what its reviews learn
   about building tasks. A run publishes each task when it passes, and goes on across rounds.
3. Each generation downloads the tasks that every working run published since the last one, and returns once
   `min_tasks` are there. Harbor's oracle and nop agents check each task on this host.
4. Reef trains on the tasks' rollouts with their verifier rewards. The next window is the traffic of the trained
   policy.

A run has no time limit; one whose progress stops for `stall_seconds` is cancelled. [`generator.py`](generator.py)
gives the flow and its restart rules.

## When to use it

- A policy that serves live traffic with a scored outcome for each session, where the failures can become tasks.
- A deployment changes how tasks are built by changing the generation spec, not this package.

For tasks that the policy writes itself, use [SPADE](../spade/README.md). To rebuild tasks from recorded coding
sessions, use [AutoEnvScaling](../autoenvscaling/README.md).

## Configuration

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` merges into it). When a required key
is empty, the run ends in its first round, and its `reason` names the key:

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

The recipe file configures the recipe classes. See
[generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the [settings reference](../../../docs/reference/configuration-settings.rst#recipe).

The recipe file (`recipe.yaml`,
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)) sets the
generator's keys in `recipe.samples.generator.config`:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `service_url`, `spec`, `generator`, `stage`, `params`, `targets`, `max_score`, `max_source_bytes`, `stall_seconds` | | | As for the recipe directory |
| `token_env` | string | `REEF_ACCESS_TOKEN` | The variable that holds the access token |
| `min_tasks` | integer | 8 | A generation returns once so many new tasks downloaded, or when no run works |
| `poll_seconds` | number | 30 | The seconds between two looks at the runs. A start refused by the workspace's run limit (429) waits and is tried at each look |
| `oracle_check` | boolean | `true` | Harbor's oracle and nop check of each task on this host |
| `oracle_environment` | string | `docker` | Where this check runs |

The recipe file also sets the stage's keys in `recipe.samples`:

- `source-tag` (`source=traffic`).
- `source-records-per-round` and `min-source-records-per-round`, at the window size.
- `collect-interval-seconds`: start a round without a new window, so that the tasks that the runs made since the last
  round train.
- `generation-deadline-seconds`: the longest that one generation waits for `min_tasks`.
- The example also trains each task again in a training pool (`pool-capacity` and the `review-*` keys).

## Restarts of the recipe classes

**Starts.** Each start carries a request ID that follows from the generator, the generation's window of sessions and
the generation's attempt. After a lost answer or a restart, the generator sends the same start again and gets the same
run.

A run that ends before it publishes a task ends the attempt, and the next attempt starts a new run. A run keeps the
build stage that it started with, also after `stage` changes.

**Changed settings.** If `spec`, `params` or `targets` change after a start whose answer was lost, the service refuses
the start again (409). That ends the attempt, and the next attempt starts a new run; the run of the lost answer is not
collected.

**Delivery.** A task counts as delivered only after the generation that took it saved it as a candidate:

- A generation that its deadline cancels, or that fails, gives its tasks to the next generation call. No two
  generations save one task.
- Reef calls the generator for another generation only after it saved the candidates of the last one, also after a
  failed save or a restart. So the generator takes a generation's tasks as saved when the next call is for another
  generation.
- A generation that ends after `generation-failure-limit` failed attempts without saved candidates gets results of no
  task first, so the generator releases its tasks and they go out again.
- One case still loses tasks: a generation that saved its candidates but ended before their checks passed. Reef
  rejects those candidates, and the generator takes them as delivered. `generation-retry-seconds` makes this need a
  long outage of the checks.

**Failed starts.** A start that fails stops only its own generation. The start of an earlier generation that is still
pending is tried again at each look after a failure that can pass. A refusal (4xx) ends it with an error in the log,
and its sessions build no task.

**Old records.** A `run/<generation>` record of an older version resumes directly. An older `starting/<generation>`
record without a run record names no run: that generation fails until you fix it by hand. Either write the verified
run ID to `run/<generation>` as `{"run_id": "<ID>"}`, or remove `starting/<generation>` if the service queued no run
for it (as after a 429).

## Results

No measured results. The tests check the recipe directory, the generator, its sessions and its client against
stand-ins.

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
  __init__.py              exports TrafficTaskGenerator and TrafficGeneratorSettings
  generator.py             TrafficTaskGenerator: the failed sessions of a round to a run, and every run's new tasks back
  generation_service.py    the client of the Reef Platform's generation API
  sessions.py              the traffic sessions of a round's records, and the folders that a run reads
  examples/terminalworld/
    serve.yaml             Qwen3.5-9B on Slime, one node of 8 GPUs, on a replay of TerminalWorld traffic
    recipe.yaml            the recipe file of generated tasks, which the scenario traffic mounts
    config.json            the config of the recipe directory with the same settings
```

The tests are in [`tests/recipes/continual_envs/`](../../../tests/recipes/continual_envs/).
