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
  published task revision. The Platform must keep a start's request ID with its run as long as a generation can start
  again.
- A workspace access token with the scope `generators:write`, in `REEF_ACCESS_TOKEN`.
- For the example: one Linux node with 8 GPUs of 80 GB in the Reef image ([docker/README.md](../../../docker/README.md)),
  4 for the actor, 3 for Slime's rollout engines and 1 for Reef's serving engine, and a local copy of `Qwen/Qwen3.5-9B`.
- Docker and the `harbor` command line on the training host, for the training rollouts and the oracle checks.

## Run the example

```bash
export REEF_TOKEN=reef-local REEF_CONTINUAL_ENVS_STATE_DIR="$PWD/work/continual-envs"
export REEF_CONTINUAL_ENVS_MODEL_PATH=/models/Qwen3.5-9B PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export REEF_PLATFORM_URL=https://console.example REEF_ACCESS_TOKEN=rft_...
export REEF_GENERATION_SPEC=terminal-failures REEF_GENERATION_GENERATOR=terminalworld-continual
reef serve -c recipes/beta/continual_envs/examples/terminalworld/serve.yaml
reef scenario mount traffic recipes/beta/continual_envs/examples/terminalworld/recipe.yaml
```

Then send the traffic to the scenario `traffic`:

- Each session sends `x-reef-tag-source: traffic` with each model call.
- Each session ends with a report of its score, from 0 to 1, against its last call.
- `reef.harness.harbor.rollouts.TaskRolloutRunner` with `labels={"source": "traffic"}` and `is_reporting=False` runs
  such sessions on Harbor tasks; the client then reports its own score with `ReefClient.report`.

A round starts when a whole window of 64 sessions waits. The rewards of each task's first rollout are in the state
document `results/<generation>` of the task store `generated-tasks`.

## What it trains

The served model's weights, on Harbor tasks built from its own failures. Each traffic session ends with a report of a
judge's score, with no verifier. Each round of the built-in generated-task recipe runs these steps:

1. The round takes one window of sessions. It sends the sessions that scored at most `max_score` to a new run of the
   generation service.
2. The run's spec mines environments from the failures, builds and reviews tasks, and keeps what its reviews learn
   about building tasks. A run publishes each task when it passes, and goes on across rounds.
3. Each generation downloads the tasks that every working run published since the last one, and returns once
   `min_tasks` are there. Harbor's oracle and nop agents check each task on this host.
4. The recipe trains on the tasks' rollouts with their verifier rewards. The next window is the traffic of the trained
   policy.

A run has no time limit; one whose progress stops for `stall_seconds` is cancelled. [`generator.py`](generator.py)
gives the flow and its restart rules.

## When to use it

- A policy that serves live traffic with a scored outcome for each session, where the failures can become tasks.
- A deployment changes how tasks are built by changing the generation spec, not this package.

For tasks that the policy writes itself, use [SPADE](../spade/README.md). To rebuild tasks from recorded coding
sessions, use [AutoEnvScaling](../autoenvscaling/README.md).

## Configuration

See [generated tasks](../../../docs/reference/configuration-generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

The recipe file (`recipe.yaml`,
[mounted on a scenario](../../../docs/reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario)) sets the
generator's keys in `recipe.samples.generator.config`:

- `service_url`, `spec`, `generator` (required): the Platform's URL, the spec (`<name>` or `<name>@<version>`), and
  the service's generator, whose tables and stage memory every generation of the scenario shares.
- `token_env` (`REEF_ACCESS_TOKEN`): the variable that holds the access token.
- `stage` (`tasks`): the spec's build stage whose published tasks come back.
- `params`, `targets` (`{}`): the run's parameters, such as `per_failure`, and the targets of each stage.
- `max_score` (0.5): the highest score of a failure; 1 sends every scored session.
- `max_source_bytes` (15 MiB): the most bytes of the session files of one run; a session that does not fit is left out.
- `min_tasks` (8): a generation returns once so many new tasks downloaded, or when no run works.
- `stall_seconds` (7200), `poll_seconds` (30): when a running run with no progress is cancelled, and how often the
  generator reads the runs. A start refused by the workspace's run limit (429) waits and is tried at each look.
- `oracle_check` (true), `oracle_environment` (`docker`): Harbor's oracle and nop check of each task on this host.

The recipe file also sets the stage's keys in `recipe.samples`:

- `source-tag` (`source=traffic`).
- `source-records-per-round` and `min-source-records-per-round`, at the window size.
- `collect-interval-seconds`: start a round without a new window, so that the tasks that the runs made since the last
  round train.
- `generation-deadline-seconds`: the longest that one generation waits for `min_tasks`.
- The example also trains each task again in a training pool (`pool-capacity` and the `review-*` keys).

## Restarts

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

No measured results. The tests check the generator, its sessions and its client against stand-ins.

## Files

```text
continual_envs/
  __init__.py              exports TrafficTaskGenerator and TrafficGeneratorSettings
  generator.py             TrafficTaskGenerator: the failed sessions of a round to a run, and every run's new tasks back
  generation_service.py    the client of the Reef Platform's generation API
  sessions.py              the traffic sessions of a round's records, and the folders that a run reads
  examples/terminalworld/
    serve.yaml             Qwen3.5-9B on Slime, one node of 8 GPUs, on a replay of TerminalWorld traffic
    recipe.yaml            the generated-task recipe, which the scenario traffic mounts
```

The tests are in [`tests/recipes/continual_envs/`](../../../tests/recipes/continual_envs/).
