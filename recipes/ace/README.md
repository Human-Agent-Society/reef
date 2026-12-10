# ACE

ACE grows a playbook of short lessons in the agent's `rules.md` from its live sessions. After each reported session, a
Reflector model tags the playbook's lessons as helpful or harmful, and a Curator model writes new ones. The method
follows ACE, [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) (Zhang et al.), with its own prompts;
[ace-agent/ace](https://github.com/ace-agent/ace) is the upstream code, for reference only. The method is Reef's
built-in harness method `ace`; this directory holds its example.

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

`recipe.implementation: reef.control.recipe.harness:HarnessEvolutionRecipe` selects Reef's harness recipe, and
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
- `pipeline.samples.module: reef.samples.traces:InferenceSamples`: learn from recorded traffic without reports.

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

## Files

```text
ace/
  README.md              this page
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
and the example's in [`tests/recipes/ace/`](../../tests/recipes/ace/). The benchmark HTTP contract is in
[`test_servelearnbench_ace.py`](../../tests/api/harness/test_servelearnbench_ace.py).
