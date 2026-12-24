# AutoEnvScaling

AutoEnvScaling trains a model's weights on Harbor tasks that fit what the model can solve. It checks seed tasks such as
TMax, trains the model on them with their verifier rewards, and can vary the tasks that are too easy or too hard. A
coding agent, Claude Code, writes these variants. The method's preprint is forthcoming. The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422)).

- **You will:** convert TMax tasks into seeds, and train Qwen3.5-9B on them on Tinker or Slime.
- **You need:** an E2B account, a public address of Reef, and Tinker or one 8-GPU node. The variants also need a token
  of Claude Code. [Requirements](#requirements) lists each.
- **Time:** a check of a seed is one or two sandbox runs. By default, Claude Code gets 45 minutes for a variant, without
  the time of its checks.

## Requirements

- The `e2b` extra and `E2B_API_KEY`: the example runs the rounds, the checks and the training rollouts in E2B.
- An address of Reef that E2B reaches, such as a proxy in front of it. With `docker` in `sandbox.tasks.provider`, the
  rounds and the checks run on the host of Reef, and need Docker there instead. The training rollouts run in the
  `sandbox` of `job_parameters`.
- For [the variants](#turn-on-the-variants): `E2B_API_KEY` in any case, and in `CLAUDE_CODE_OAUTH_TOKEN` an OAuth
  token, which `claude setup-token` makes.
- On Tinker: the `tinker` extra and `TINKER_API_KEY`.
- On Slime: one Linux node with 8 GPUs of 80 GB, the [Reef image](../../../docker/README.md) and `Qwen/Qwen3.5-9B`.
  Nothing removes the weights of a step, about 18 GB in the artifact repository and as much in its cache.

## Run the example

First convert the seeds. The input is unzipped TMax-15K tasks, or extracted TMax v1.1 tasks with `--harbor`
([`tmax.py`](examples/tmax_seeds/tmax.py)). Of the 13,565 v1.1 tasks, 6,844 convert:

```bash
python -m recipes.beta.autoenvscaling.examples.tmax_seeds.tmax \
  --harbor --tasks tmax-v11-tasks --out /data/tmax-seeds
```

The rounds and the checks of the seeds run in the sandbox provider of `sandbox.tasks.provider`, which is `e2b` in the
example. An E2B sandbox needs a public address of Reef, such as a proxy in front of it. Everyone reaches that address,
and the service token opens the whole API: use a long random token, and never the `reef-local` of the other examples.

Keep the token in a file that only you can read, then start Reef with it and with your address in
`--reef.recipe-api-url`. A second start uses the same file. The deployment file requires the token, so Reef does not
start without one:

```bash
touch ~/.reef-autoenvscaling-token && chmod 600 ~/.reef-autoenvscaling-token
[ -s ~/.reef-autoenvscaling-token ] || openssl rand -hex 32 > ~/.reef-autoenvscaling-token
export REEF_TOKEN=$(cat ~/.reef-autoenvscaling-token)
export REEF_AUTOENVSCALING_STATE_DIR="$PWD/work/autoenvscaling"   # and TINKER_API_KEY, E2B_API_KEY
reef serve -c recipes/beta/autoenvscaling/examples/tmax_seeds/serve-tinker.yaml \
  --reef.recipe-api-url https://reef.example.com
```

With `docker` in `sandbox.tasks.provider` on Docker Desktop, the address is `http://host.docker.internal:8900`. On
Linux, give the two flags of the [minimal recipe](../../minimal/README.md#run-the-example): an address that Reef binds
to and one that the containers reach.

On Slime, start [`serve.yaml`](examples/tmax_seeds/serve.yaml) in the same way. Set `REEF_AUTOENVSCALING_MODEL_PATH` to
a local copy of `Qwen/Qwen3.5-9B`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without the second, the
trainer runs out of memory on a long sample.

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

### How a round goes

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

### Watch and stop a run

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

The recipe makes no variants by default, because they need two keys. To turn them on:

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
sandbox's template. The agent gets the parent, the pass rate and the rules in `src/prompts/`. It asks for checks of
its task with a command, and the rounds run them: the reference solution must score 1, and doing nothing below 1.

- **A batch waits for its last variant.** Its seeds that passed train after that. The agent has 45 minutes
  (`agent_timeout_seconds`) without the time that it waits for a check, and a variant ends after 3 hours in any case.
  Then its last check can still run.
- **The end of a job is noticed up to 5 minutes late** while a variant is written. A round waits for one thing only,
  which is then its next look at the sandboxes, 1 to 5 minutes later. An answer to a check also takes that long.
- **After an outage**, such as a spent plan or a lost sandbox, the parent waits for another variant. No variant starts
  for 5 minutes, and longer after each further outage, up to an hour. The seeds go on. After 24 outages in a row, the
  run makes no more variants. A run that breaks down in its sandbox counts as an outage too: at once when it cannot
  start or says why, and after three and a half hours at the latest.

#### The token of Claude Code

Claude Code takes a `setup-token` token only from its environment. So the token is in the environment of its process, in
the same sandbox as the commands of the agent, which also have network. The recipe makes it harder to read:

- Claude Code removes the token from the environment of its Bash commands, and runs them in a process namespace of their
  own
  ([`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB`](https://code.claude.com/docs/en/env-vars#what-the-subprocess-environment-scrub-removes)).
- Its tools that read files are denied `/proc`.

This is no guarantee: treat the token as one that the agent can read and send away. A parent task is data that a
stranger can have written, so use a token that you can revoke, and revoke it after the run.

A task that holds the token, in the name or the text of a file, is neither checked nor used, and the log says `make a
new token`. When the agent asked for a check of it, it may remove the token and go on. A finished task with the token
ends the variant with the result `variant_held_token`. This finds the token as it is. It finds no token that the agent
encoded, split or sent over the network.

The key of E2B and the round's token never enter the sandbox, and the log and the state have neither key.

A stopped run leaves its sandboxes: each ends at most an hour after the last round. The transcripts are not kept.

### Calibrate the variants

With `calibration: refuse`, as in the configs of the example, the policy that serves runs each variant that passed its
checks 4 times before it trains. When the mean reward is near an edge of the band, it runs the variant up to 8 times.
The variant trains only when the mean is inside the band and the rewards vary. `measure` only prints what it found.

- **Keep the agent the same.** The pass rate means something only for the agent of the training jobs.
  `calibration_agent` holds the options of [`terminus-2` in
  `evaluate`](../../../docs/reference/http-api-evaluation.rst#options-of-terminus-2). When you change the thinking or
  the reply length in `job_parameters`, change them there too.
- **A new version waits.** All rollouts of a calibration need the same version. So the artifact of a job that ends
  meanwhile is proposed once the calibrations that run have ended. The next job trains in any case. It starts from the
  artifact that waits, and when it ends too, its own artifact waits in that place. When a person activates another
  version, the calibration starts again, and the artifact that waited is not proposed.
- **You can activate another version during a calibration.** Reef names the version that the rollouts ran on. When it is
  another one than the calibration began with, their rewards do not count, and the calibration starts again on the
  version that serves. It keeps its time limit of 6 hours, so with many activations a variant can end as not measured.
- **A rollout without a score is no pass rate.** It runs once more. A variant with fewer than two scores is refused as
  not measured. So is one whose calibration takes more than 6 hours. With `calibration: measure`, each of them trains,
  and the log says what was found.

## What it trains

The served model's weights, on the seed tasks and their variants, with the rewards of the tasks' verifiers. The recipe
reads no report.

- **The objective.** `group_mean_baseline` gives each rollout its reward minus the mean reward of its task. On Slime,
  `slime_dataset` trains with Slime's own GRPO loop.
- **The band.** The first rollouts of a task in training give its pass rate. The recipe varies the tasks outside the
  band `band_low` to `band_high`.
- **The agent that writes the variants** is not trained.

[How a round goes](#how-a-round-goes) gives the steps.

## When to use it

- You have Harbor tasks, such as TMax, and want to train on those that pass the checks.
- Many of your tasks are too easy or too hard for the model, and you want variants near its pass rate.

For tasks that the policy writes from a description, use [SPADE](../spade/README.md). For tasks from the failures of
live traffic, use [continual environments](../continual_envs/README.md).

## Configuration

### Recipe config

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

### Deployment file

The examples are [`serve-tinker.yaml`](examples/tmax_seeds/serve-tinker.yaml) and
[`serve.yaml`](examples/tmax_seeds/serve.yaml) for Slime. The keys that matter for this recipe:

- `reef.recipe-sources` and `reef.recipe-api-url`: the two keys that run recipe directories.
- `sandbox.tasks.provider`: where the rounds, the checks and the calibration run. The training rollouts run in the
  `sandbox` of `job_parameters`.
- `training.options`: the options of the backend, such as Tinker's `batch-size`, the rollouts of one optimizer step.

See [the deployment file](../../../docs/reference/configuration.rst) and the
[settings reference](../../../docs/reference/configuration-settings.rst) for every key.

## Results

No measured results. The tests check the rounds, the variants and the calibration against stand-ins of E2B, Claude Code
and the policy.

## Limits

- Hold a seed out for evaluation before the run, not during it. The script leaves out a seed that is held out before it
  registers the seed's job. After that, the job trains on the seed, and its artifact serves.
- Claude Code writes variants of tasks. It writes no task without a parent.
- By default each task trains once, before its pass rate is known. The reviews of the training pool (`pool_capacity`) or
  `calibration: refuse` for the variants keep tasks outside the band from training.
- The pool review does not run the current model again, and asks for no replacement tasks. The prompt of a variant gives
  the parent's pass rate, not the solver's most common failure.

## Files

```text
autoenvscaling/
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
    tmax_seeds/tmax.py            converts TMax tasks into seed tasks
    tmax_seeds/tmax_verifier.sh   the verifier of a converted TMax-15K task
    tmax_seeds/serve-tinker.yaml  the deployment on Tinker
    tmax_seeds/serve.yaml         the deployment on Slime, one node of 8 GPUs
    tmax_seeds/config-tinker.json the config of the run on Tinker
    tmax_seeds/config.json        the config of the run on Slime
```

The tests are in [`tests/recipes/autoenvscaling/`](../../../tests/recipes/autoenvscaling/).
