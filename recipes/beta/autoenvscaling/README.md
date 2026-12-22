# AutoEnvScaling

AutoEnvScaling generates the Harbor tasks that a model's weights train on. A coding agent, the Designer, rebuilds
recorded coding-agent sessions as tasks, or varies seed tasks such as TMax, and the policy trains on the tasks with
their verifier rewards. The method's preprint is forthcoming. The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422)).

The recipe has two forms. The recipe directory, `recipe/`, trains on [seed tasks alone](#train-on-seed-tasks-alone), and
needs no Designer. The recipe classes also run the Designer, from recorded sessions or with variants of the seeds.

- **You will:** generate tasks from recorded sessions or TMax seeds, and train Qwen on them on Tinker or Slime.
- **You need:** an E2B or Modal sandbox for the Designer, `git` and the `harbor` command line, and Tinker or one
  8-GPU node. [Requirements](#requirements) lists each.
- **Time:** pi takes 10 to 25 minutes per session; Claude Code takes 6 to 20 minutes per seed variant.

## Requirements

- The `e2b` extra and `E2B_API_KEY`, or with `agent_sandbox: modal` the `modal` extra and Modal's credentials.
- `git` on the Reef host. The `harbor` command line on the generator's host, and Docker there unless
  `sandbox.tasks.provider` is `e2b`, as in the examples.
- With pi: a Reef that serves `agent_model`, records its calls and holds the sessions, such as a record-only
  [`external-provider.yaml`](../../basic/external-provider.yaml) on another port. Its `inference.timeout-s` must
  allow one agent turn.
- With Claude Code: an OAuth token made with `claude setup-token`, in `CLAUDE_CODE_OAUTH_TOKEN`.
- On Tinker: the `tinker` extra and `TINKER_API_KEY`.
- On Slime: one Linux node with 8 GPUs of 80 GB, the [Reef image](../../../docker/README.md) and `Qwen/Qwen3.5-9B`.
  Nothing removes the weights of a step, about 18 GB in the artifact repository and as much in its cache.

## Run the example

### From recorded sessions, on Tinker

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

### From seed tasks

Convert unzipped TMax-15K tasks, or extracted TMax v1.1 tasks with `--harbor` ([`tmax.py`](tmax.py)); 6,844 of the
13,565 v1.1 tasks convert. Then start a deployment, with `REEF_TOKEN` and `REEF_AUTOENVSCALING_STATE_DIR` set as above, and
mount its recipe file on the scenario:

```bash
python -m recipes.beta.autoenvscaling.tmax --harbor --tasks tmax-v11-tasks --out /data/tmax-seeds
export REEF_AUTOENVSCALING_SEEDS_PATH=/data/tmax-seeds CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-...
reef serve -c recipes/beta/autoenvscaling/examples/tmax_seeds/serve-tinker.yaml
reef scenario mount autoenvscaling recipes/beta/autoenvscaling/examples/tmax_seeds/recipe-tinker.yaml
```

On Slime, run [`tmax_seeds/serve.yaml`](examples/tmax_seeds/serve.yaml) and its `recipe.yaml` as its header says, with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The first round trains seeds only. Later rounds give up to half
their slots to Claude Code's variants.

### Train on seed tasks alone

The recipe directory `recipe/` checks the seeds and trains on them, in rounds that its script `src/run.py` decides. The
deployment is that of the example ([`serve-tinker.yaml`](examples/tmax_seeds/serve-tinker.yaml) or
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

With `docker` on Docker Desktop, set `recipe-api-url` to `http://host.docker.internal:8900`. Linux needs two other
settings, which the [minimal recipe](../../minimal/README.md#run-the-example) gives: an address that Reef binds to and
one that the containers reach.

Keep the token in a file that only you can read, then start Reef with it. A second start uses the same file. The
deployment file requires the token, so Reef does not start without one:

```bash
touch ~/.reef-autoenvscaling-token && chmod 600 ~/.reef-autoenvscaling-token
[ -s ~/.reef-autoenvscaling-token ] || openssl rand -hex 32 > ~/.reef-autoenvscaling-token
export REEF_TOKEN=$(cat ~/.reef-autoenvscaling-token)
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

A round is short: it looks at everything that is under way, does what it can, and names what the next round waits for.
In order:

1. When the running job ended, it places each seed that trained for the first time against the pass-rate band, by the
   mean reward of the seed's rollouts. A seed above or below the band is a parent, which a variant could make harder or
   simpler. The recipe directory only keeps the list of parents. Then the round proposes the trained artifact, which
   serves.
2. While the pool has room, it takes the next `count` seeds, in the order of their names.
3. It evaluates them with Harbor's `oracle` agent. A converted TMax task has a solution that does nothing, so it passes
   with a score below 1. A seed whose solution scores 1 also runs with `nop`, which must score below 1. A seed without a
   score is refused after three checks. While no seed of the batch gets a score, the check runs up to nine times, five
   minutes apart.
4. When no job runs, it trains the next tasks that wait.

The checks of the next seeds run while a job trains. The run ends when no seed is left for a job, or after three failed
jobs in a row. A new run starts from the first seed again.

`reef recipe status autoenvscaling` shows the runs. The log of each round names each seed with its result. The value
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

### Train from saved tasks

1. Run the generations with no trainer, as
   [`test_autoenvscaling_generator.py`](../../../tests/recipes/autoenvscaling/test_autoenvscaling_generator.py) does:
   `run(GenerationJob(...))` of the stage of `GeneratedTaskSamples` for each generation, on the scenario's storage,
   with the generator service of a deployment that trains nothing.
2. Mount the example's recipe file with `recipe.samples.rounds` set to `<n>`. It trains the saved tasks and generates
   no more.

## What it trains

The served model's weights, on generated Harbor tasks, with their verifier rewards. Each round of the built-in
generated-task method is one generation of `count` tasks:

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

The keys of `config` in [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` replaces:

- `seeds` (required): the benchmark of the seed tasks. Keep it fixed during a run.
- `count` (8), `check_concurrency` (8): the seeds of one batch, and the most sandboxes of one check.
- `band_low`, `band_high` (0.25, 0.75): the pass-rate band of the parents and of the pool reviews; null is no bound.
- `job_tasks` (8), `min_job_tasks` (1): the most and the fewest tasks of one job. On Slime, set both to
  `rollout-batch-size`.
- `refill_tasks` (1): without a pool, a new batch starts while fewer tasks than this wait for a job.
- `pool_capacity` (0): above 0, the tasks train again until a review retires them, and a new batch starts while the pool
  holds fewer tasks. `review_interval` (16), `review_window` (4) and `review_min_reward_std` (0.1) set the reviews.
- `contamination` (`off`), `contamination_tasks`, `contamination_ngram` (13): the n-gram check. Copy the `instruction.md`
  of each reference task into a directory below `src/` of a copy of the recipe directory, one directory for each task,
  and name that directory. A copy has at most 5 MiB compressed.
- `objective` (`group_mean_baseline`), `job_parameters`: the built-in algorithm, which `permissions.objectives` must list,
  and the other parameters of each job.

The recipe classes take the two files below. See
[generated tasks](../../../docs/user-guide/recipes/generated-tasks.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst#recipe).

### Recipe file

The recipe file (`recipe.yaml` or `recipe-tinker.yaml`,
[mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)) sets the
generator's keys in `recipe.samples.generator.config`. A mode `off` may be a bare YAML `off`.

- `generator_url` (required): the generator of the deployment's `generator` section, `http://127.0.0.1:8910` at its
  default host and port.
- `sources_path`, or `seed_tasks_path` (needs `adaptive`): the sessions or the seeds. Keep the seeds fixed for a
  scenario; without sessions, give enough seeds for the rounds before the first parents exist.
- `count` (8), `designer_concurrency` (1): the tasks of a generation, and the Designer runs at once.
- `band_low`, `band_high` (0.25, 0.75): the pass-rate band; null is no bound.
- `designer` (`agent`): or `prompt`, the one-reply baseline (`agent_api` `openai` or `responses`); compare it with
  both bounds null.
- `designer_harness` (`pi`): or `claude-code`, with `claude_model` (`opus`) and `claude_token_env`
  (`CLAUDE_CODE_OAUTH_TOKEN`).
- `agent_model`, `agent_reef_url` (required), `agent_token_env` (`REEF_TOKEN`), `agent_api` (`openai`, `responses` or
  `anthropic`): the Designer's model and its Reef.
- `max_checks` (6), `max_model_calls` (250), `agent_timeout_seconds` (2700): the limits of one Designer run.
- `agent_sandbox` (`e2b` or `modal`), `agent_sandbox_options`: the sandbox.
- `behaviour_rule` (true): tests check only what the instruction states.
- `review` (`refuse`), `review_model` (`agent_model`): the test review; it needs `agent_api` `openai` or `responses`.
- `contamination` (`off`), `contamination_tasks_path`, `contamination_ngram` (13): the n-gram check against the
  instructions of reference tasks.
- `calibration` (`off`, `measure` or `refuse`), `calibration_rollouts` (4), `calibration_max_rollouts` (8),
  `calibration_margin` (0.15), `calibration_min_std` (0.1), `calibration_model` (the scenario's model): the
  solver's rollouts in `validate`.
- `adaptive` (false), `variant_share` (0.5): vary tasks outside the band, in at most this share of the slots.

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
- The recipe directory runs no Designer: it makes no variants, reads no sessions, and has no test review and no
  calibration. The one-reply `prompt` Designer exists only in the recipe classes.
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
    src/run.py             one round: the ended job, the next seeds, their checks, the next job
    src/pool.py            the band, the tasks that train, and their reviews
    src/contamination.py   the contamination check
    src/limits.py          the bound of the script's state
  examples/
    recorded_sessions/serve-tinker.yaml  pi rebuilds recorded sessions, on Tinker; its recipe is recipe-tinker.yaml
    tmax_seeds/serve-tinker.yaml         TMax seeds and Claude Code's variants, on Tinker; recipe-tinker.yaml
    tmax_seeds/serve.yaml                the same on Slime, one node of 8 GPUs; recipe.yaml
    tmax_seeds/config-tinker.json        the config of the recipe directory on Tinker
    tmax_seeds/config.json               the same on Slime
```

The tests are in [`tests/recipes/autoenvscaling/`](../../../tests/recipes/autoenvscaling/).
