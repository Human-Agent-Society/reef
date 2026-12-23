# AutoEnvScaling

AutoEnvScaling generates the Harbor tasks that a model's weights train on. A coding agent, the Designer, rebuilds
recorded coding-agent sessions as tasks, or varies seed tasks such as TMax, and the policy trains on the tasks with
their verifier rewards. The method's preprint is forthcoming. The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422)).

The recipe has two forms. Choose by what the tasks come from:

| You have | Use | The Designer |
|---|---|---|
| Seed tasks, such as TMax | [The recipe directory](#train-with-the-recipe-directory), `recipe/`, whose script decides every round | None by default; Claude Code with [the variants](#turn-on-the-variants) |
| Recorded sessions to rebuild, or a need for pi, the one-reply baseline or the test review | [The recipe classes](#run-the-recipe-classes), which a scenario mounts with a recipe file | pi, or Claude Code on seed tasks |

The recipe directory's variants and calibration have run only against stand-ins. The measured [results](#results) are of
the recipe classes.

- **You will:** generate tasks from recorded sessions or TMax seeds, and train Qwen on them on Tinker or Slime.
- **You need:** an E2B or Modal sandbox for the Designer, `git` and the `harbor` command line, and Tinker or one
  8-GPU node. [Requirements](#requirements) lists each.
- **Time:** pi takes 10 to 25 minutes per session; Claude Code takes 6 to 20 minutes per seed variant.

## Requirements

- The `e2b` extra and `E2B_API_KEY`: the examples run the tasks in E2B. With the recipe classes, the Designer can use
  Modal: set `agent_sandbox: modal`, and have the `modal` extra and Modal's credentials.
- For the recipe classes, `git` on the Reef host. The `harbor` command line on the generator's host, and Docker there
  unless `sandbox.tasks.provider` is `e2b`, as in the examples.
- With pi: a Reef that serves `agent_model`, records its calls and holds the sessions, such as a record-only
  [`external-provider.yaml`](../../basic/external-provider.yaml) on another port. Its `inference.timeout-s` must
  allow one agent turn.
- With Claude Code: an OAuth token made with `claude setup-token`, in `CLAUDE_CODE_OAUTH_TOKEN`.
- On Tinker: the `tinker` extra and `TINKER_API_KEY`.
- On Slime: one Linux node with 8 GPUs of 80 GB, the [Reef image](../../../docker/README.md) and `Qwen/Qwen3.5-9B`.
  Nothing removes the weights of a step, about 18 GB in the artifact repository and as much in its cache.

## Run the example

### Train with the recipe directory

The recipe directory `recipe/` checks the seeds and trains on them, in rounds that its script `src/run.py` decides.

First convert the seeds: unzipped TMax-15K tasks, or extracted TMax v1.1 tasks with `--harbor` ([`tmax.py`](tmax.py)).
Of the 13,565 v1.1 tasks, 6,844 convert:

```bash
python -m recipes.beta.autoenvscaling.tmax --harbor --tasks tmax-v11-tasks --out /data/tmax-seeds
```

The deployment is that of the example ([`serve-tinker.yaml`](examples/tmax_seeds/serve-tinker.yaml) or
[`serve.yaml`](examples/tmax_seeds/serve.yaml)) without its `generator` section, with two more keys:

```yaml
reef:
  # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
  recipe-sources:
    module: reef.plugins.recipe_host:DirectorySources
    config:
      path: ${REEF_AUTOENVSCALING_STATE_DIR}/recipe-sources
  # An address of this Reef that the sandboxes of the rounds reach.
  recipe-api-url: https://reef.example.com
```

The rounds and the checks of the seeds run in the sandbox provider of `sandbox.tasks.provider`, which is `e2b` in the
example. An E2B sandbox needs a public address of Reef, such as a proxy in front of it. Everyone reaches that address, and
the service token opens the whole API: use a long random token, and never the `reef-local` of the other examples.

With `docker` on Docker Desktop, set `recipe-api-url` to `http://host.docker.internal:8900`. On Linux, add the two
flags of the [minimal recipe](../../minimal/README.md#run-the-example) to `reef serve`: an address that Reef binds to
and one that the containers reach.

Keep the token in a file that only you can read, then start Reef with it. A second start uses the same file. The
deployment file requires the token, so Reef does not start without one:

```bash
touch ~/.reef-autoenvscaling-token && chmod 600 ~/.reef-autoenvscaling-token
[ -s ~/.reef-autoenvscaling-token ] || openssl rand -hex 32 > ~/.reef-autoenvscaling-token
export REEF_TOKEN=$(cat ~/.reef-autoenvscaling-token)
export REEF_AUTOENVSCALING_STATE_DIR="$PWD/work/autoenvscaling"   # and TINKER_API_KEY, E2B_API_KEY
reef serve -c my-serve.yaml
```

In another shell, create the scenario with the model, upload the converted seeds as the benchmark `tmax-seeds`, at most
1000 in one request, and hold the benchmark in the split `train`. Nothing trains on it until a round does:

```bash
export REEF_TOKEN=$(cat ~/.reef-autoenvscaling-token) REEF_URL=http://127.0.0.1:8900
reef_api() { curl -sS --fail-with-body -H "Authorization: Bearer $REEF_TOKEN" "$@"; }
reef_api -H "Content-Type: application/json" -d '{"name": "autoenvscaling", "model": "Qwen/Qwen3.5-9B"}' \
  "$REEF_URL/reef/scenarios"
data="$REEF_URL/reef/namespaces/autoenvscaling"
metadata='%7B%22kind%22%3A%22task%22%2C%22benchmarks%22%3A%5B%22tmax-seeds%22%5D%7D'
parts=$(mktemp -d)
(cd /data/tmax-seeds && printf '%s\n' */ | split -l 1000 - "$parts/")
for part in "$parts"/*; do
  COPYFILE_DISABLE=1 tar -czf - -C /data/tmax-seeds -T "$part" |
    reef_api -H "Content-Type: application/gzip" --data-binary @- "$data/data/tasks?metadata=$metadata"
done
reef_api -X PUT -H "Content-Type: application/json" -d '{"split": "train"}' \
  "$data/scenarios/autoenvscaling/benchmarks/tmax-seeds"
```

Then start the recipe directory on Tinker:

```bash
reef recipe run autoenvscaling recipes/beta/autoenvscaling/recipe \
  --config @recipes/beta/autoenvscaling/examples/tmax_seeds/config-tinker.json
```

On Slime, create the scenario with the model of `REEF_AUTOENVSCALING_MODEL_PATH`. Copy `recipe/`, replace
`group_mean_baseline` with `slime_dataset` in its `recipe.yml`, and run the copy with
[`config.json`](examples/tmax_seeds/config.json).

#### How a round goes

A round is short: it looks at everything that is under way, does what it can, and names what the next round waits for.
In order:

1. When the running job ended, it places each task that trained for the first time against the pass-rate band, by the
   mean reward of its rollouts. A task above or below the band is a parent, of which [a variant](#turn-on-the-variants)
   can be made. Then the round proposes the trained artifact, which serves.
2. While the pool has room, it takes the next `count` seeds, in the order of their names.
3. It evaluates them with Harbor's `oracle` agent. A converted TMax task has a solution that does nothing, so it passes
   with a score below 1. A seed whose solution scores 1 also runs with `nop`, which must score below 1. A seed without a
   score is refused after three checks. While no seed of the batch gets a score, the check runs up to nine times, five
   minutes apart.
4. When no job runs, it trains the next tasks that wait.

The checks of the next seeds run while a job trains. The run ends when no seed is left for a job, or after three failed
jobs in a row. A new run starts from the first seed again.

#### Watch and stop a run

`reef recipe status autoenvscaling` shows the runs. The log of each round names each task with its result. The value
`progress` of the script's state holds the counts of the results and the last 256 parents.

`reef recipe stop autoenvscaling RUN_ID` stops a run, but not a training job that Reef accepted before. Find the last
request whose ID starts with `recipe:round:RUN_ID:`, with the ID of the stopped run, and cancel it, whether it waits or
its job runs. The list is oldest first, and also holds the run's earlier jobs and the requests of other callers:

```bash
reef_api "$REEF_URL/reef/scenarios/autoenvscaling/requests"
reef_api -X POST "$REEF_URL/reef/scenarios/autoenvscaling/requests/REQUEST_ID/cancel"
```

Reef removes old requests from the list. When the list no longer holds the one of a job that runs, find the job by its
`request.id` in `$REEF_URL/reef/scenarios/autoenvscaling/jobs`, and cancel it with a `POST` to `.../jobs/JOB_ID/cancel`.
An artifact that serves already stays.

### Turn on the variants

The recipe directory makes no variants by default, because they need two keys. To turn them on:

1. Copy `recipe/`, and set these two lines in the `src` section of its `recipe.yml`:

   ```yaml
     egress: [api.e2b.app, "*.e2b.app"]
     secrets: [CLAUDE_CODE_OAUTH_TOKEN, E2B_API_KEY]
   ```

2. Start Reef with both variables set. `claude setup-token` makes the token. Use one that you made for this alone, since
   [the agent can perhaps read it](#the-token-of-claude-code). A round fails when one of the two has no value.
3. Set `"variant_share": 0.5` in the config, and run the copy. The configs of the example also
   [calibrate](#calibrate-the-variants) each variant.

A batch then gives up to this share of its `count` slots to the newest parents. Claude Code writes one variant of each
parent, harder or simpler than it, in an E2B sandbox of its own that outlives the round. The first run builds the
sandbox's template. The agent gets the parent, the pass rate and the rules of the recipe classes. It asks for checks of
its task with a command, and the rounds run them: the reference solution must score 1, and doing nothing below 1.

- **A batch waits for its last variant.** Its seeds that passed train after that. The agent has 45 minutes
  (`agent_timeout_seconds`) without the time that it waits for a check, and a variant ends after 3 hours in any case.
  Then its last check can still run.
- **The end of a job is noticed up to 5 minutes late** while a variant is written. A round waits for one thing only,
  which is then its next look at the sandboxes, 1 to 5 minutes later. An answer to a check also takes that long.
- **After an outage**, such as a spent plan or a lost sandbox, the parent waits for another variant. No variant starts
  for 5 minutes, and longer after each further outage, up to an hour. The seeds go on. After 24 outages in a row, the run
  makes no more variants. A run that breaks down in its sandbox counts as an outage too: at once when it cannot
  start or says why, and after three and a half hours at the latest.

#### The token of Claude Code

Claude Code takes a `setup-token` token only from its environment. So the token is in the environment of its process, in
the same sandbox as the commands of the agent, which also have network. The recipe makes it harder to read:

- Claude Code removes the token from the environment of its Bash commands, and runs them in a process namespace of their
  own ([`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`](https://code.claude.com/docs/en/env-vars#what-the-subprocess-environment-scrub-removes)).
- Its tools that read files are denied `/proc`.

This is no guarantee: treat the token as one that the agent can read and send away. A parent task is data that a stranger
can have written, so use a token that you can revoke, and revoke it after the run.

A task that holds the token, in the name or the text of a file, is neither checked nor used, and the log says `make a
new token`. When the agent asked for a check of it, it may remove the token and go on. A finished task with the token ends
the variant with the result `variant_held_token`. This finds the token as it is. It finds no token that the agent encoded, split
or sent over the network.

The key of E2B and the round's token never enter the sandbox, and the log and the state have neither key.

A stopped run leaves its sandboxes: each ends at most an hour after the last round. The transcripts are not kept.

### Calibrate the variants

With `calibration: refuse`, as in the configs of the example, the policy that serves runs each variant that passed its
checks 4 times before it trains. When the mean reward is near an edge of the band, it runs the variant up to 8 times. The
variant trains only when the mean is inside the band and the rewards vary. `measure` only prints what it found.

- **Keep the agent the same.** The pass rate means something only for the agent of the training jobs. `calibration_agent`
  holds the options of [`terminus-2` in `evaluate`](../../../docs/reference/http-api-evaluation.rst#options-of-terminus-2).
  When you change the thinking or the reply length in `job_parameters`, change them there too.
- **A new version waits.** All rollouts of a calibration need the same version. So the artifact of a job that ends
  meanwhile is proposed once the calibrations that run have ended. The next job trains in any case. It starts from the
  artifact that waits, and when it ends too, its own artifact waits in that place. When a person activates another
  version, the calibration starts again, and the artifact that waited is not proposed.
- **You can activate another version during a calibration.** Reef names the version that the rollouts ran on. When it is
  another one than the calibration began with, their rewards do not count, and the calibration starts again on the
  version that serves. It keeps its time limit of 6 hours, so with many activations a variant can end as not measured.
- **A rollout without a score is no pass rate.** It runs once more. A variant with fewer than two scores is refused as not
  measured. So is one whose calibration takes more than 6 hours. With `calibration: measure`, each of them trains, and the
  log says what was found.

### Run the recipe classes

#### From recorded sessions, on Tinker

Import the sessions on the Designer's Reef (`POST /reef/records/batch`) and list them in a sources file
([`sources.py`](sources.py)). Then start the deployment, mount its recipe file, and create the scenario on the
Designer's Reef:

```bash
export REEF_TOKEN=reef-local REEF_AUTOENVSCALING_STATE_DIR="$PWD/work/autoenvscaling"   # and TINKER_API_KEY, E2B_API_KEY
export REEF_AUTOENVSCALING_SOURCES_PATH="$PWD/sources.json"
export REEF_AUTOENVSCALING_DESIGNER_URL=http://127.0.0.1:8901 REEF_AUTOENVSCALING_DESIGNER_TOKEN=<its token>
reef serve -c recipes/beta/autoenvscaling/examples/recorded_sessions/serve-tinker.yaml
reef scenario mount autoenvscaling recipes/beta/autoenvscaling/examples/recorded_sessions/recipe-tinker.yaml
curl -s -X POST -H "Authorization: Bearer $REEF_AUTOENVSCALING_DESIGNER_TOKEN" -H "Content-Type: application/json" \
  -d '{"name": "autoenvscaling"}' "$REEF_AUTOENVSCALING_DESIGNER_URL/reef/scenarios"
```

The Designer's Reef records the Designer's calls. Each generation's report is the state document `report/<n>` of the
task store `generated-tasks`, in the table `task_state_document` of the scenario's SQLite database. It gives each
session the stage where it stopped (`STAGE_*` in [`generator.py`](generator.py)).

#### From seed tasks

[Convert the seeds](#train-with-the-recipe-directory). Then start a deployment, with `REEF_TOKEN` and
`REEF_AUTOENVSCALING_STATE_DIR` set as above, and mount its recipe file on the scenario:

```bash
export REEF_AUTOENVSCALING_SEEDS_PATH=/data/tmax-seeds CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-...
reef serve -c recipes/beta/autoenvscaling/examples/tmax_seeds/serve-tinker.yaml
reef scenario mount autoenvscaling recipes/beta/autoenvscaling/examples/tmax_seeds/recipe-tinker.yaml
```

On Slime, run [`tmax_seeds/serve.yaml`](examples/tmax_seeds/serve.yaml) and its `recipe.yaml` as its header says, with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The first round trains seeds only. Later rounds give up to half
their slots to Claude Code's variants.

#### Train from saved tasks

1. Run the generations with no trainer, as
   [`test_autoenvscaling_generator.py`](../../../tests/recipes/autoenvscaling/test_autoenvscaling_generator.py) does:
   `run(GenerationJob(...))` of the stage of `GeneratedTaskSamples` for each generation, on the scenario's storage,
   with the generator service of a deployment that trains nothing.
2. Mount the example's recipe file with `recipe.samples.rounds` set to `<n>`. It trains the saved tasks and generates
   no more.

## What it trains

The served model's weights, on generated Harbor tasks, with their verifier rewards. The recipe reads no report: the
rewards come from the tasks' verifiers. [How a round goes](#how-a-round-goes) gives the steps of the recipe directory.

With the recipe classes, each round of the built-in generated-task method is one generation of `count` tasks:

1. The Designer, pi or Claude Code in a cloud sandbox, rebuilds one session as a task from the session and the
   repository at its base commit. It runs the task's oracle and nop check until it passes.
2. `validate` runs the task checks ([`checks.py`](checks.py)).
3. A pass-rate band marks the tasks that the solver can reach. With `adaptive`, a training task outside the band
   becomes a parent, and a later generation writes a harder or simpler variant of it.
4. Each rollout's advantage is its reward minus its task's mean reward ([`tinker.py`](tinker.py) on Tinker, GRPO
   without the std division on Slime).

The Designer is not trained. [`generator.py`](generator.py) and [`designer.py`](designer.py) give the details.

## When to use it

- Recorded coding-agent sessions on repositories that the sandbox can clone, to rebuild as tasks.
- Harbor seed tasks, such as TMax, to vary around the policy's pass rate.

For tasks that the policy writes from a description, use [SPADE](../spade/README.md). For tasks from the failures of
live traffic, use [continual environments](../continual_envs/README.md).

## Configuration

### Recipe directory

The keys of `config` in [`recipe.yml`](recipe/recipe.yml), into which `reef recipe run --config` merges. When a required
key is empty, the run ends in its first round, and its `reason` names the key:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `seeds` | string | required | The benchmark of the seed tasks. Keep it fixed during a run |
| `count` | integer | 8 | The tasks of one batch, 1 to 1000 |
| `check_concurrency` | integer | 8 | The most sandboxes of one check |
| `jobs_per_batch` | integer | 0 | The jobs that end after a batch starts before the next one does. With 1, as in the Tinker config, the next batch varies the parents of the last job. With 0, batches run ahead of the jobs |
| `band_low`, `band_high` | number or null | 0.25, 0.75 | The pass-rate band of the parents and of the pool reviews; null is no bound |
| `job_tasks` | integer | 8 | The most tasks of one job. On Slime, set it and `min_job_tasks` to `rollout-batch-size` |
| `min_job_tasks` | integer | 1 | The fewest tasks of one job |
| `refill_tasks` | integer | 1 | Without a pool, a new batch starts while fewer tasks than this wait for a job |
| `objective` | string | `group_mean_baseline` | The built-in algorithm, which `permissions.objectives` must list |
| `job_parameters` | object | `{}` | The other parameters of each job |

The [variants](#turn-on-the-variants), and their [calibration](#calibrate-the-variants):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `variant_share` | number | 0 | The most of a batch's slots that go to variants, 0 to 1; 0 makes none, and needs no key |
| `claude_model` | string | `opus` | The model of Claude Code |
| `designer_concurrency` | integer | 1 | The variants that are written at once, 1 to 8 |
| `max_checks` | integer | 6 | The most checks that one variant's agent asks for |
| `max_turns` | integer | 250 | The most turns of the agent |
| `agent_timeout_seconds` | integer | 2700 | The seconds of the agent, without the time that it waits for a check |
| `calibration` | string | `off` | Whether the policy runs each variant before it trains: `off`, `measure` or `refuse` |
| `calibration_agent` | object | `{enable_summarize: false, score_full_context: true}` | The options of that agent |
| `calibration_rollouts` | integer | 4 | The first runs of a variant, at least 2 |
| `calibration_max_rollouts` | integer | 8 | The most runs of a variant, at most 64 |
| `calibration_margin` | number | 0.15 | More runs follow while the mean reward is this close to an edge of the band |
| `calibration_min_reward_std` | number | 0.1 | The lowest standard deviation of the rewards of a variant that trains |

The training pool, and the contamination check:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `pool_capacity` | integer | 0 | Above 0, the tasks train again until a review retires them, and a new batch starts while the pool holds fewer tasks |
| `review_interval` | integer | 16 | The jobs between two reviews; 0 for no review |
| `review_window` | integer | 4 | The last rewards of a task that a review reads, at least 2 |
| `review_min_reward_std` | number | 0.1 | A review retires a task whose rewards have a lower standard deviation, or a mean outside the band |
| `contamination` | string | `off` | The n-gram check of each seed: `off`, `measure` or `refuse` |
| `contamination_tasks` | string | empty | The directory of the reference tasks, below `src/` |
| `contamination_ngram` | integer | 13 | A task is contaminated when it shares this many consecutive words with a reference task |

For the contamination check, copy the `instruction.md` of each reference task into a directory below `src/` of a copy of
the recipe directory, one directory for each task, and name that directory. A copy has at most 5 MiB compressed.

The recipe classes take the two files below. See
[generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

### Recipe file

The recipe file (`recipe.yaml` or `recipe-tinker.yaml`,
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)) sets the
generator's keys in `recipe.samples.generator.config`. A mode `off` may be a bare YAML `off`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `generator_url` | string | required | The generator of the deployment's `generator` section, `http://127.0.0.1:8910` at its default host and port |
| `sources_path` | string | one of the two | The [sources file](sources.py) of the sessions |
| `seed_tasks_path` | string | one of the two | The seed tasks; needs `adaptive`. Keep them fixed for a scenario. Without sessions, give enough seeds for the rounds before the first parents exist |
| `count` | integer | 8 | The tasks of a generation |
| `band_low`, `band_high` | number or null | 0.25, 0.75 | The pass-rate band; null is no bound |
| `adaptive` | boolean | `false` | Vary the tasks outside the band |
| `variant_share` | number | 0.5 | The most of a generation's slots that go to variants |

The Designer:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `designer` | string | `agent` | `agent`, or `prompt`, the one-reply baseline with `agent_api` `openai` or `responses`. Compare the baseline with both bounds null |
| `designer_harness` | string | `pi` | `pi` or `claude-code` |
| `designer_concurrency` | integer | 1 | The Designer runs at once |
| `agent_model`, `agent_reef_url` | string | required | The Designer's model and its Reef |
| `agent_token_env` | string | `REEF_TOKEN` | The variable of that Reef's token |
| `agent_api` | string | `openai` | `openai`, `responses` or `anthropic` |
| `claude_model`, `claude_token_env` | string | `opus`, `CLAUDE_CODE_OAUTH_TOKEN` | With `claude-code`: its model, and the variable of its token |
| `max_checks` | integer | 6 | The most checks of one Designer run |
| `max_model_calls` | integer | 250 | The most model calls of one Designer run |
| `agent_timeout_seconds` | number | 2700 | The seconds of one Designer run |
| `agent_sandbox` | string | `e2b` | `e2b` or `modal` |
| `agent_sandbox_options` | object | `{}` | The options of the sandbox provider |

The checks of a task:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `behaviour_rule` | boolean | `true` | Tests check only what the instruction states |
| `review` | string | `refuse` | The test review; it needs `agent_api` `openai` or `responses` |
| `review_model` | string | `agent_model` | The model of the review |
| `contamination` | string | `off` | The n-gram check against the instructions of reference tasks |
| `contamination_tasks_path` | string | none | The reference tasks |
| `contamination_ngram` | integer | 13 | The length of a shared n-gram, in words |
| `calibration` | string | `off` | The solver's rollouts in `validate`: `off`, `measure` or `refuse` |
| `calibration_rollouts`, `calibration_max_rollouts` | integer | 4, 8 | The first and the most rollouts of a task |
| `calibration_margin` | number | 0.15 | More rollouts follow while the mean reward is this close to an edge of the band |
| `calibration_min_std` | number | 0.1 | The lowest standard deviation of the rewards |
| `calibration_model` | string | the scenario's model | The solver |

The recipe file also sets, in `recipe.samples`:

- Leave `source-records-per-round` at 0.
- Raise `generation-deadline-seconds` (1800) to cover the Designer and the calibration; the examples set 21600.
  With the calibration on, raise `validation-concurrency` and the deployment file's `generator.concurrency`
  together.
- AutoEnvScaling's training pool: `pool-capacity: 32`, `review-interval: 16`, `review-window: 4`,
  `review-min-reward-std: 0.1`, and `review-band-low` and `review-band-high` equal to the generator's band.
- Keep `eval-fraction` and `split-seed` fixed for the life of a scenario.

### Deployment file

The deployment file (`serve.yaml` or `serve-tinker.yaml`, [the deployment file](../../../docs/reference/configuration.rst))
starts the generator process in its `generator` section: `tasks-root`, `concurrency` (the calibration rollouts in
flight) and the `agent` of the calibration rollouts. `sandbox.tasks.provider` sets where the tasks run.

The examples' YAML explains their agent settings. With compaction on, set `model_info.max_input_tokens` well under the
context window.

## Results

The full tables and methods, recorded nowhere else, are in the
[README at 50ac92fa1](https://github.com/Human-Agent-Society/reef/blob/50ac92fa12bd5c29ac939a066a2952fc5a3f5bc8/recipes/beta/autoenvscaling/README.md#results).
Tasks from sessions ([#791](https://github.com/Human-Agent-Society/reef/pull/791)): the Designer on `gpt-6-sol`,
`gpt-6-luna` as the strong solver; no model trained on them.

| 77 SWE-Together sessions, 3 rebuilds each | `prompt` | `agent` |
| --- | --- | --- |
| Valid: the oracle passes and nop fails | 30% | 100% |
| Faithful: the original fix passes the rebuilt tests, the rebuilt solution the original tests | 6% | 24% |

| Agent mode, SWE-chat sessions | Without checks (20) | Behaviour rule and `review: refuse` (84) |
| --- | --- | --- |
| Fair tasks: `gpt-6-luna` solves 1 or more of 2 rollouts | 6 of 19 | 41 of 51 |
| Qwen3.5-9B rollouts that solve a fair task | 3 of 23 | 36 of 91 |

Qwen3.5-9B on TMax seeds and Claude Code's variants, with paired bootstrap 95% intervals against the base model:

| Run | Step | 96 held-out seeds, avg@4 | Terminal-Bench 2.0, avg@5 |
| --- | --- | --- | --- |
| Tinker, LoRA ([#1214](https://github.com/Human-Agent-Society/reef/pull/1214)) | 50 | | 22.9 (+2.4 [-0.4, +5.4]) |
| Slime, seeds only, run 2 ([#1566](https://github.com/Human-Agent-Society/reef/pull/1566)) | 64 | 58.3 (+8.6 [+2.3, +15.1]) | 20.4 (+2.2 [-0.4, +5.2]) |
| Slime, seeds and variants | 64 | 57.0 (+7.3 [+0.5, +14.1]) | 21.1 (+2.9 [-0.2, +6.1]) |

The Slime base model scored 49.7 and 18.2, and moved up to 4.7 and 2.9 points when scored again. No Terminal-Bench
difference clears zero, nor does any difference between the run with variants and seeds only.

## Limits

- In the recipe directory, hold a seed out for evaluation before the run, not during it. The script leaves out a seed
  that is held out before it registers the seed's job. After that, the job trains on the seed, and its artifact serves.
- The recipe directory writes variants with Claude Code only, reads no sessions, and has no test review. pi and the
  one-reply `prompt` Designer exist only in the recipe classes.
- The variants and the calibration of the recipe directory have run only against stand-ins of E2B, Claude Code and the
  policy.
- Task names do not hold the scenario. Give each scenario, and each Designer that you compare, its own deployment.
- By default each train task trains once, before its pass rate is known. The training pool review or
  `calibration: refuse` keeps tasks outside the band from training.
- Unlike upstream, the pool review does not run the current model again and asks for no replacement tasks. A
  variant's prompt gives the parent's pass rate, not the solver's most common failure.
- A long outage, such as a spent Claude Code weekly limit, uses up the rounds within minutes. Restart the run after it.
- With `agent_reef_url` on the training deployment, the stage keeps the Designer's calls in memory. Use a separate
  Reef.
- After stage `credential`, a task held the Claude Code token: make a new token.
- Claude Code has run only in E2B, on seed variants.

## Files

```text
autoenvscaling/
  __init__.py              exports the generator, the Designers and the checks
  generator.py             AutoEnvScalingGenerator: the cursor, admission, checks, band, parents and seeds
  designer.py              the Designer contract, pi behind a recording gateway, the prompt Designer
  designer_tools.ts        pi's task_check tool
  claude_designer.py       Claude Code as the Designer
  designer_credentials.py  the checks and redaction of Claude Code's token
  check_gateway.py         the gateway that serves a Designer's task checks
  task_check.py            Claude Code's task_check command
  checks.py                the oracle, seed, contamination, review and calibration checks
  sources.py               the sources file and the session text
  tmax.py                  converts TMax tasks into seed tasks
  tmax_verifier.sh         a converted TMax task's verifier
  tinker.py                the Tinker algorithm of a task job
  recipe/
    recipe.yml             the manifest of the recipe directory: its config, permissions and limits
    environment/Dockerfile the image of its rounds
    src/run.py             one round: the ended job, the next batch, its checks and variants, the next job
    src/pool.py            the band, the tasks that train, and their reviews
    src/contamination.py   the contamination check
    src/limits.py          the bound of the script's state
    src/variants.py        one variant, from its parent to the task that passed
    src/calibration.py     how many rollouts of the policy measure a variant, and when it is kept
    src/claude.py          Claude Code in an E2B sandbox: the start, the looks, the answers, the end
    src/admission.py       the rules that the agent's files must meet to be a task
    src/prompts/           the agent's rules, and the text that names its parent
    src/sandbox/           what runs in the sandbox: the check command, and the limits of the agent's time
  examples/
    recorded_sessions/serve-tinker.yaml  pi rebuilds recorded sessions, on Tinker; its recipe is recipe-tinker.yaml
    tmax_seeds/serve-tinker.yaml         TMax seeds and Claude Code's variants, on Tinker; recipe-tinker.yaml
    tmax_seeds/serve.yaml                the same on Slime, one node of 8 GPUs; recipe.yaml
    tmax_seeds/config-tinker.json        the config of the recipe directory on Tinker
    tmax_seeds/config.json               the same on Slime
```

The tests are in [`tests/recipes/autoenvscaling/`](../../../tests/recipes/autoenvscaling/).
