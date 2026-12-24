# ACE

ACE grows a playbook of short lessons in the agent's `rules.md` from its live sessions. After each reported session, a
Reflector model tags the playbook's lessons as helpful or harmful, and a Curator model writes new ones. The method
follows ACE, [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) (Zhang et al.), with its own prompts;
[ace-agent/ace](https://github.com/ace-agent/ace) is the upstream code, for reference only. It is a recipe directory,
`recipe/`, whose script runs the method in rounds. Reef's earlier built-in method `ace` is gone
([Move from the built-in method](#move-from-the-built-in-method)).

- **You will:** serve a pi agent whose `rules.md` gains a `## Playbook` block after each reported session.
- **You need:**
  - a Reef checkout (`recipes/` is not in the wheel), an OpenAI-compatible model endpoint, and Docker on the host of
    Reef for the rounds, no GPU;
  - a harness whose tree has `rules.md`: pi (the example), opencode, claude, dsh, hermes or native. The rounds fail on
    codex and python. The recipe runs no task, so Reef installs no pi.

## Run the example

The recipe directory runs the method as a script in rounds, each in a Docker container. From the repository root, start
Reef with a token:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token) REEF_UPSTREAM_URL=http://127.0.0.1:8000
reef serve -c recipes/ace/examples/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

The two flags are for Linux ([Run the example](../minimal/README.md#run-the-example) of `minimal`): with Docker
Desktop, leave them out. With them, other machines may reach Reef, so the first lines make a random token, in a file
that only you can read.

In another terminal, run the directory on a scenario that mounts no recipe file, here `ace`:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run ace recipes/ace/recipe --model qwen3-8b
```

Then:

1. Connect pi to that scenario as [Connect an agent](../../docs/user-guide/connect-an-agent.rst#a-coding-agent) describes.
2. After each session, post [a report](#the-report) with the receipt of the session's last model call.

The first round gives the harness the base rules. Each later round learns from the next `job_samples` reports, imports
the new `rules.md`, with its `## Playbook` block below the base rules, as a new version of the harness, and serves it.
`reef recipe status ace` shows the runs, and `reef recipe stop ace RUN_ID` stops one.

## What it trains

The harness, and of its tree only the `rules` part: one marked block of the file `rules.md` holds the playbook. The
method keeps the text outside the block, and it writes no skill, command, extension or config file.

Each round learns from the reported runs that wait, those with a score or a reply. A score or feedback helps, but no
correct answer is needed.

1. For each run, the Reflector analyses the run and tags the playbook's lessons (bullets) as helpful or harmful.
2. The Curator writes new bullets.
3. Code merges them: it counts the tags, adds the new bullets, and removes harmful bullets and the bullets past the
   cap.

### The report

`POST /reef/report`, with the header `x-reef-scenario: ace`:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `references` | list of strings | yes | The receipt of the last model call of each conversation of the session. The method learns from each call only once |
| `score` | number | no | How well the session went, such as 1 or 0. Without a score, the session must end with a reply of the model |
| `feedback` | string or object | no | What a person or a check says about the session. The Reflector reads it |

```json
{"references": ["<receipt>"], "score": 0, "feedback": "The test suite fails."}
```

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole route.

## When to use it

- To learn from live agent sessions, with a plain done or not-done score, or with no score at all.
- When the lessons fit in one file that every session reads.

To keep each lesson as a separate skill that the agent opens on demand, use [ReasoningBank](../reasoning_bank/README.md).
To improve harness text on fixed tasks with a scorer, use [GEPA](../gepa/README.md).

## Configuration

Recipe directory (`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by
key):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `job_samples` | integer | 1 | The reported runs of one round, 1 to 1000 |
| `max_traces_per_step` | integer | 0 | The most runs that one round learns from; each costs up to two model calls. 0 sets no limit. No later round reads the runs past it |
| `sections` | list of strings | four names | The playbook's sections: `Strategies and insights`, `Code and commands`, `Common mistakes to avoid` and `Others` |
| `max_bullets` | integer | 100 | The most bullets that the playbook keeps |
| `prune_margin` | integer | 2 | Remove a bullet when its harmful count exceeds its helpful count by this many or more |
| `base_rules` | string | one line of rules | The rules of a harness that has none; empty adds none. A harness whose rules a person removed gets them again with the next version of the run that serves |
| `model` | string | `active` | The model of the Reflector and the Curator: `active` is the model that the scenario serves, as in the paper. Another value is a [name of `inference.models`](#a-model-outside-reef) |
| `model_timeout_s` | number | 600 | The seconds of one call, at most 750, so that the two calls of a run end before Reef stops the round. The `timeout-s` of an entry of `inference.models`, 600 by default, also ends a call |

Deployment file ([`serve.yaml`](examples/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):
`harness.adapter`, and `reef.recipe-sources` and `reef.recipe-api-url`, which run recipe directories.
`inference.models` names models outside Reef.

### A model outside Reef

To use a model outside Reef, give it a name under `inference.models` in the
[deployment file](../../docs/reference/configuration.rst). Its `api` is `openai`
(the default), `responses` or `anthropic`. The recipe always sends Chat Completions to Reef, which converts the call.
A name starts with a letter or a digit, has only
letters, digits, `_` and `-`, and is not `active` or `served`. A deployment with `reef.routing-manifest` serves none of
these models. For example:

```yaml
inference:
  models:
    strong:
      url: https://api.example.com   # without /v1
      model: big
      api-key-env: STRONG_API_KEY
```

Set the key's variable in the environment of `reef serve`. Reef adds the address and the key to each call, so the recipe
directory needs no change. The rounds of every scenario of the deployment can call the model. An `http://` address sends
the key and the prompts unencrypted: use one only in a network that you trust. Then name the model, for
example with `--config`:

```json
{"model": "strong"}
```

## Results

No measured results of the recipe directory. The built-in method that it replaces ran once with Qwen3-32B on the first
`banking_l1` window of ServeLearnBench: 24 of 41 held-out tasks, against 27 of 41 without learning. One run shows no
effect either way. The
[record of that run](https://github.com/Human-Agent-Society/reef/blob/4f14e4653619b491477bdb95900e107a9ed45f0a/recipes/ace/examples/servelearnbench/RESULTS.md)
has its setup and limits.

## Differences from the paper

- The served agent does not name the bullets that it used, so the Reflector tags every bullet that applies.
- The Reflector answers once per run. Reef does not run the agent again.
- Only a bullet with the text of another bullet, compared without case and spacing, is dropped (no embedding
  de-duplication). Counts and `max_bullets`, not a token budget, limit the playbook.
- Each playbook that passes the tree check serves. No task runs and no offline epochs run, so there is no evaluation
  policy.
- Bullets with the shape of a credential or of an instruction override are refused.

## How a run goes on

- The playbook is that of the served `rules.md`, with a person's edits of the block.
- When a person activates another harness while a round learns from a job, that harness goes on serving, and the lessons
  of the job are lost. The next round learns from the next reports.
- A model that does not answer loses no run: the next round tries again after five minutes. After 12 rounds in a row
  without an answer, the job goes on without the run. Each round takes as long as its calls, up to `model_timeout_s` (600
  seconds) for each. A run is skipped at once when the model refuses it, such as one that is too long for it, or when a
  reply is empty or not the asked JSON.
- A model that Reef does not know by its name, or a key that is refused, fails the round, with the reason.
- Reef imports a harness of at most 16 MiB. The lessons past that go as those past `max_bullets` do.
- The Reflector reads each message once, as the last call of the session sent it, and no mark for an image.
- Settings that cannot run, such as an adapter without `rules.md`, fail the rounds and then the run, with the reason.
- A report needs no score. A second report on a conversation teaches nothing more; the script remembers the last 2000
  model calls for this.
- A new run of the recipe reads every report that the scenario still keeps, also those that an earlier run learned from.

## Move from the built-in method

Reef's built-in harness method `ace` is gone. A scenario whose recipe file names it does not load after the upgrade:
each request to the scenario returns 400 with `unknown evolution.method 'ace'`. The other scenarios of the deployment
are not affected. A training request with the objective `ace`, and a job of the method that waited for the upgrade,
fail with the same error.

1. Unmount the recipe from each such scenario, before or after the upgrade. The scenario keeps its records and its
   artifacts, and serves the same harness:

   ```bash
   export REEF_URL=http://127.0.0.1:8900    # the address of the deployment
   export REEF_TOKEN=reef-local             # its token
   curl -sS -f -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": null}' "$REEF_URL/reef/scenarios/SCENARIO/update"
   ```

2. Give the deployment file a token, `reef.recipe-sources` and `reef.recipe-api-url`, as in
   [`serve.yaml`](examples/serve.yaml), and Docker on the host of Reef. Keep its `harness` section.
3. Move the settings to `config` of the recipe directory, and start it on the same scenario:

   | Recipe file and deployment file | Recipe directory |
   |---|---|
   | `evolution.method.config.sections`, `max_bullets`, `prune_margin`, `max_traces_per_step` | the same names, with the same defaults |
   | `evolution.method.config.model`, and its `harness.models` entry | `model`, the same entry under `inference.models` of the deployment file, with a name that is valid there, and `model_timeout_s` |
   | `recipe.jobs.job-samples` | `job_samples` |
   | `evolution.seed` with a `rules.md` | `base_rules`, for a harness that has no rules |
   | `evolution.evaluation` with the policy `compare` or `floor` | no setting: each new playbook serves |
   | `pipeline.samples.module: reef.plugins.samples:InferenceSamples` | no setting: report each run, without a score if you have none |

The first round goes on from the playbook in the served `rules.md`, with its counts. A playbook that the built-in method
kept in its state, but did not serve, is lost. The run reads the reports that the scenario still keeps, so it learns
again from those that the built-in method learned from.

**ServeLearnBench has no replacement.** The example that ran this benchmark asked the built-in method for a job after
each block, and is gone with it.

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
    src/models.py        the calls to the model
    src/prompts/         the Reflector's and the Curator's prompts
  examples/serve.yaml    an online deployment on pi
```

The tests are in [`tests/recipes/ace/`](../../tests/recipes/ace/).
