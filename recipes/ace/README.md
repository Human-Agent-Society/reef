# ACE

ACE grows a playbook of short lessons in the agent's `rules.md` from its live sessions. After each reported session, a
Reflector model tags the playbook's lessons as helpful or harmful, and a Curator model writes new ones. The method
follows ACE, [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) (Zhang et al.), with its own prompts;
[ace-agent/ace](https://github.com/ace-agent/ace) is the upstream code, for reference only. The method is Reef's
built-in harness method `ace`; this directory holds its example, and a recipe directory, `recipe/`, that runs the same
method in rounds.

- **You will:** serve a pi agent whose `rules.md` gains a `## Playbook` block after each reported session.
- **You need:**
  - a Reef checkout for the example's files (`recipes/` is not in the wheel) and an OpenAI-compatible model
    endpoint, no GPU;
  - a harness whose tree has `rules.md`: pi (the example), opencode, claude, dsh, hermes or native. The method
    refuses codex and python. The example runs no task, so Reef installs no pi: it installs its pinned pi only for
    the task runs of a recipe that sets `evolution.evaluation.scorer`.

## Run the example

From the repository root, start Reef with the deployment file:

```bash
export REEF_UPSTREAM_URL=http://127.0.0.1:8000 ACE_MODEL=qwen3-8b
reef serve -c recipes/ace/examples/serve.yaml
```

In another terminal, mount the recipe file on a scenario, here `ace`:

```bash
reef scenario mount ace recipes/ace/examples/recipe.yaml
```

Then:

1. Connect pi to that scenario as [Evolve your harness](../../docs/user-guide/connect-an-agent.rst#a-coding-agent)
   describes.
2. After each session, post a report (`POST /reef/report`) with a `score` and the receipt of the session's last model
   call. Each report starts one job.

The new `rules.md` has a `## Playbook` block below the seed's base rules. The job's record is under
`recipes/ace/work/harness/<scenario>/harness/steps/<step>/`.

### Run the recipe directory

The recipe directory runs the method as a script in rounds, each in a Docker container. Start Reef with a token, and
run the directory on a scenario that mounts no recipe file:

```bash
export REEF_TOKEN=reef-local REEF_UPSTREAM_URL=http://127.0.0.1:8000
reef serve -c recipes/ace/examples/serve.yaml
```

```bash
export REEF_TOKEN=reef-local
reef recipe run ace-rounds recipes/ace/recipe --model qwen3-8b
```

Then connect pi to the scenario `ace-rounds` and report its sessions, as above. The first round gives the harness the
base rules. Each later round learns from the next `job_samples` reports, imports the new `rules.md` as a new version of
the harness, and serves it. `reef recipe status ace-rounds` shows the runs, and `reef recipe stop ace-rounds RUN_ID`
stops one. On Linux, change `reef.host` and `reef.recipe-api-url` in a copy of the deployment file, so that a container
reaches Reef, and start Reef with this copy and a long random token ([Run the
example](../minimal/README.md#run-the-example) of `minimal`).

## What it trains

The harness, and of its tree only the `rules` part: one marked block of the file `rules.md` holds the playbook. The
method keeps the text outside the block, and it writes no skill, command, extension or config file.

Each job reads the job's runs: the traces with a score or a reply. A score or feedback helps, but no correct answer is
needed.

1. For each run, the Reflector analyses the run and tags the playbook's lessons (bullets) as helpful or harmful.
2. The Curator writes new bullets.
3. Code merges them: it counts the tags, adds the new bullets, and removes harmful bullets and the bullets past the
   cap.

[`algorithm.py`](../../reef/train/harness_backend/methods/ace/algorithm.py) describes the job and the job's notes, and [`playbook.py`](../../reef/train/harness_backend/methods/ace/playbook.py) the
playbook.

## When to use it

- To learn from live agent sessions, with a plain done or not-done score, or with no score at all.
- When the lessons fit in one file that every session reads.

To keep each lesson as a separate skill that the agent opens on demand, use [ReasoningBank](../reasoning_bank/README.md).
To improve harness text on fixed tasks with a scorer, use [GEPA](../gepa/README.md).

For the native benchmark runner and a no-learning baseline, see the
[ServeLearnBench example](examples/servelearnbench/README.md).

## Configuration

`recipe.implementation: reef.plugins.recipe_host:HarnessEvolutionRecipe` selects Reef's harness recipe, and
`recipe.config.evolution.method.module: ace` the built-in method. The report, the samples and the jobs are the harness
recipe's defaults. The method refuses an adapter whose tree takes no `rules.md`. The
[settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/recipe.yaml),
[mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.config.evolution.method.config`: the fields of `ACESettings` in [`algorithm.py`](../../reef/train/harness_backend/methods/ace/algorithm.py):
  - `model`: the Reflector's and the Curator's model, `served` (the default, as in the paper) or a name in the
    deployment file's `harness.models`.
  - `sections`: the playbook's sections.
  - `max_bullets`: the most bullets that the playbook keeps (100).
  - `prune_margin`: remove a bullet when its harmful count exceeds its helpful count by this many or more (2).
  - `max_traces_per_step`: the most runs that one job reads; each costs up to two model calls (0, no limit).
- `recipe.config.evolution.evaluation.policy`: `none` in the example (publish each valid playbook). `floor` keeps a health
  check; `compare` publishes only a playbook that scores better on fixed tasks. Both need `tasks` and a `scorer`. A
  rejected job keeps its playbook in `state/`.
- `recipe.jobs.job-samples`: the reported runs of one job (1).
- `pipeline.samples.module: reef.plugins.samples:InferenceSamples`: learn from recorded traffic without reports.

Recipe directory (`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by
key):

- `job_samples` (1), `max_traces_per_step`, `sections`, `max_bullets` and `prune_margin`: as above.
- `base_rules`: the rules of a harness that has none; empty adds none. A harness whose rules a person removed gets them
  again with the next version of the run that serves.
- `model`: the model of the Reflector and the Curator, `served` or a name of `models`. `served_api` is the API of the
  served model: `openai`, `responses` or `anthropic`.
- `models`: models outside Reef, such as `{"strong": {"url": "https://api.example.com", "model": "big", "api_key_env":
  "STRONG_API_KEY"}}`. Copy the directory and add the host to `src.egress` and the key's name to `src.secrets` of its
  `recipe.yml`. `timeout_s`, the seconds of one call, is at most 750, so that the two calls of a run end before Reef
  stops the round. An `http://` address sends the key and the prompts unencrypted: use one only in a network that you
  trust.

Deployment file ([`serve.yaml`](examples/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):

- `harness.models`: a model for the Reflector and the Curator other than the served one, named in `model`.

## Results

One historical Qwen3-32B run on the first `banking_l1` window scored ACE **24/41** and Blind **27/41**.
The [results page](examples/servelearnbench/RESULTS.md) records the exact setup and limits; this is no improvement
or paper-reproduction claim. The [reproduction audit](AUDIT.md) tracks the remaining comparison work.

## Differences from the paper

- The served agent does not name the bullets that it used, so the Reflector tags every bullet that applies.
- The Reflector answers once per run. Reef does not run the agent again.
- Only a bullet with the text of another bullet, compared without case and spacing, is dropped (no embedding
  de-duplication). Counts and `max_bullets`, not a token budget, limit the playbook.
- Each playbook that passes the tree check is published. A recipe file that sets an evaluation policy selects the
  published playbook on its own tasks; no offline epochs run.
- Bullets with the shape of a credential or of an instruction override are refused.

## Differences of the recipe directory

The recipe directory has the prompts, the limits and the merge of the built-in method. It differs in these points:

- The playbook is that of the served `rules.md`. The built-in method keeps it in `state/playbook.json`, also when its
  version does not serve, and writes over a person's edit of the block.
- When a person activates another harness while a round learns from a job, that harness goes on serving, and the lessons
  of the job are lost. The next round learns from the next reports.
- A model that does not answer loses no run: the next round tries again after five minutes. After 12 rounds in a row
  without an answer, the job goes on without the run. Each round takes as long as its calls, up to `timeout_s` (600
  seconds) for each. A run is skipped at once when the model refuses it, such as one that is too long for it, or when a
  reply is empty or not the asked JSON.
- A model call follows no redirect, so its key goes to no other host. A redirect fails the round, with the reason.
- Reef imports a harness of at most 16 MiB. The lessons past that go as those past `max_bullets` do.
- A lesson with a credential across two lines is refused alone. The built-in method keeps the last playbook then, and
  loses the other lessons of the job.
- The Reflector reads each message once, as the last call of the session sent it, and no mark for an image.
- Settings that cannot run, such as an adapter without `rules.md`, fail the rounds and then the run, with the reason.
  The built-in method refuses them when the recipe file is mounted.
- A bullet does not keep the number of the job that added it. The built-in method keeps the number and does not read it.
- No task runs, so there is no evaluation policy.
- A report needs no score. A second report on a conversation teaches nothing more; the script remembers the last 2000
  model calls for this.
- A new run of the recipe reads every report that the scenario still keeps, also those that an earlier run learned from.

## Files

```text
ace/
  README.md              this page
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, its config and what it may do
    environment/Dockerfile  the image of each round
    src/run.py           one round: learn from the next runs, and propose the harness with the new playbook
    src/runs.py          what a report and its call say of a run
    src/algorithm.py     the Reflector and the Curator
    src/playbook.py      the playbook, the merge, and its block in rules.md
    src/models.py        the served model, or one outside Reef
    src/prompts/         the Reflector's and the Curator's prompts, the same as the built-in method's
  examples/serve.yaml    an online deployment on pi
  examples/recipe.yaml   its recipe file, which a scenario mounts: the method ace and the none policy
  examples/seed/rules.md the first tree: base rules
  examples/servelearnbench/ native benchmark driver and finite Volt campaign
  AUDIT.md               reproduction scope and component ownership
```

The method is in [`reef/train/harness_backend/methods/ace/`](../../reef/train/harness_backend/methods/ace/):

```text
ace/
  __init__.py            exports ACE and ACESettings
  algorithm.py           ACE.run, the steps of one job; the Reflector's and the Curator's calls; the recipe check
  playbook.py            the playbook, the merge, and its block in rules.md
  traces.py              which traces of a job are runs, and what the Reflector reads of one run
  prompts/reflector.md   the Reflector's instructions
  prompts/curator.md     the Curator's instructions
```

The method's tests are in [`tests/train/harness_backend/methods/ace/`](../../tests/train/harness_backend/methods/ace/),
and those of the recipe directory and the example in [`tests/recipes/ace/`](../../tests/recipes/ace/). The benchmark HTTP contract is in
[`test_servelearnbench_ace.py`](../../tests/api/harness/test_servelearnbench_ace.py).
