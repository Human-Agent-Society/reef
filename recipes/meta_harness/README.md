# Meta-Harness

Meta-Harness searches over complete harness trees, code included, for a fixed model. In each iteration a proposer
model reads the whole search so far and writes one new tree; the tree serves when its mean score on fixed tasks beats
that of the harness that serves. The method follows [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness)
(Lee et al., [arXiv:2603.28052](https://arxiv.org/abs/2603.28052)). It is a recipe directory, `recipe/`, whose script runs
the search in rounds.

- **You will:** search for a better pi harness on your own tasks.
- **You need:**
  - Reef, [installed from a checkout](../../docs/getting-started/installation.rst#install-reef-on-a-laptop).
  - Docker on the host of Reef, for the rounds and the tasks. No GPU.
  - An endpoint of the model under test, and one of a separate proposer model.
  - Harbor task directories. The search runs each tree on all of them.

## Run the example

[`examples/pi/`](examples/pi/) holds the deployment file and the config of a search over a pi harness. The script runs
in rounds, each in a Docker container on the host of Reef.

From the repository root, make a token, set your two models and start Reef. Give each endpoint without `/v1`. The two
flags are for Linux: with Docker Desktop, leave them out. With them, other machines may reach Reef
([Run the example](../minimal/README.md#run-the-example) of `minimal` explains them).

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_UPSTREAM_URL=https://api.example.com REEF_UPSTREAM_API_KEY=sk-your-key
export PROPOSER_URL=https://api.example.com PROPOSER_MODEL=big-model PROPOSER_API_KEY=sk-your-key
reef serve -c recipes/meta_harness/examples/pi/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

In a second terminal, create the scenario with the model under test. Upload your Harbor tasks as the benchmark
`my-tasks`, the name in [`config.json`](examples/pi/config.json), and let the scenario use it in `train`:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
api=http://127.0.0.1:8900/reef auth="Authorization: Bearer $REEF_TOKEN" json="Content-Type: application/json"
curl -f -X POST "$api/scenarios" -H "$auth" -H "$json" -d '{"name": "my-agent", "model": "small-model"}'
COPYFILE_DISABLE=1 tar czf tasks.tar.gz task-a task-b   # COPYFILE_DISABLE: no macOS ._ files
metadata="%7B%22benchmarks%22%3A%5B%22my-tasks%22%5D%7D"  # {"benchmarks":["my-tasks"]}
curl -f -X POST "$api/namespaces/my-agent/data/tasks?metadata=$metadata" \
  -H "$auth" -H "Content-Type: application/gzip" --data-binary @tasks.tar.gz
curl -f -X PUT "$api/namespaces/my-agent/scenarios/my-agent/benchmarks/my-tasks" -H "$auth" -H "$json" \
  -d '{"split": "train"}'
```

Then start the search:

```bash
reef recipe run my-agent recipes/meta_harness/recipe --config @recipes/meta_harness/examples/pi/config.json
```

`reef recipe status my-agent` shows the run, and its reason when it ended. `reef recipe stop my-agent RUN_ID` stops it.

The search starts from the harness that serves. To start from another one, import and serve it first.

### The proposer

The proposer is a model outside Reef. The entry `proposer` of `inference.models` in
[`serve.yaml`](examples/pi/serve.yaml) names its endpoint, and `model` of the config names the entry. Reef adds the
address and the key to each call. The rounds of every scenario of the deployment can call the model.

- `api` of the entry is `openai` (the default), `responses` or `anthropic`. The recipe always sends Chat Completions
  to Reef, which converts the call.
- A name starts with a letter or a digit, has only letters, digits, `_` and `-`, and is not `active` or `served`.
- A deployment with `reef.routing-manifest` serves none of these models.
- An `http` address of the proposer sends the key and the search unencrypted: use one only in a network that you
  trust.

## What it trains

The recipe reads no report: Reef runs the tasks itself, and their verifiers give the scores.

The harness: the files of the parts of its tree that `components` names. With no `components`, a proposal may change
every part of the adapter's tree: on pi the rules, the skills, the commands, the extensions (code) and the config files.
Each proposal is one complete tree, and the script refuses a tree that changes a file of another part.

One iteration takes two or three rounds, because a round ends while its tasks run:

1. Show the proposer the search: every earlier tree with its files, parent, outcome and scores, and excerpts of its runs.
   The proposer branches from any tree and returns one complete tree. Store it, and run it on the benchmark. The harness
   that serves runs too, when it has no scores yet.
2. When the runs ended, propose the tree if its mean score is above that of the harness that serves. This round ends
   for a tree that is proposed; without one, it starts the next iteration.

## When to use it

- To search over complete harness trees, code included, on fixed Harbor tasks, whose verifiers score.
- With an adapter whose harness runs in the task's container, such as pi or opencode.

To rewrite only harness text, with GEPA's minibatch and Pareto rules, use [GEPA](../gepa/README.md).
To learn from live sessions, use [ACE](../ace/README.md) or [ReasoningBank](../reasoning_bank/README.md).

## Configuration

Recipe config: the keys of `config` in [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes
key by key:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `benchmark` | string | required | The tasks that every tree runs on, at most 1000, which the scenario uses in `train` alone |
| `rollouts_per_task` | integer | 1 | The runs of each task, at most 64. One tree runs at most 10,000 rollouts |
| `iterations` | integer | 4 | The run ends after this many proposals, also counting the refused ones. 0 sets no limit |
| `mode` | string | `full_history` | `full_history` branches from any tree of the search, `incumbent_only` from the one that serves |
| `components` | list of strings | `[]` | The parts that a proposal may change, such as `[extension]`; empty means every part |
| `max_files` | integer | 32 | The most files of one tree |
| `max_runs` | integer | 16 | The most runs that a prompt shows |
| `run_chars` | integer | 4000 | The most characters of each run in a prompt |
| `instruction` | string | empty | What you ask of the search, which each prompt shows |
| `model` | string | required | The proposer, a name of `inference.models` in the deployment file. The served model, `active`, never proposes |
| `model_timeout_s` | number | 1800 | The seconds that one proposal may take, at most 3000. The `timeout-s` of the model's entry also ends a call |

Deployment file ([`serve.yaml`](examples/pi/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):

- `harness.adapter`: the harness that the search evolves.
- `inference.models`: the proposer.
- `reef.recipe-sources` and `reef.recipe-api-url`: the two keys that run recipe directories.

## Results

No measured results.

## Differences from upstream

Upstream's proposer is a coding agent that reads the search as files. The recipe directory makes one model call for each
proposal, with an excerpt of the history.

## How a search goes on

- The proposer reads of each run the last conversation of the agent, with its tool calls, and the texts that the task's
  verifier writes to `/logs/verifier/judge/calls.jsonl`
  ([Read a rollout](../../docs/reference/http-api-recipe-runs.rst#read-a-rollout-of-an-evaluation)). A prompt shows
  `run_chars` characters of a run, its first and its last ones: raise `run_chars` with a proposer that reads long prompts.
- A failed run never helps the new tree: it counts as 0, or as the score of the harness that serves when that is lower.
  The code of the tree can cause such a failure itself. The comparison leaves out a run that failed for the harness that
  serves.
- A failed run does not run again. The mean score in a prompt leaves it out, as the prompt says.
- An evaluation that failed or was cancelled runs again, up to three times. Then the tree loses; for the harness that
  serves, the run ends.
- Each tree runs once, on the model that the scenario serves then, and all scores of a run must come from one model. When
  the scenario serves another model, the run ends with the reason, before it compares the new scores. Start a new run
  then: it scores the harness that serves again, and its search starts without the earlier trees. A round does not see a
  change of the serving settings, or another model behind the same name of a provider: keep those the same for the whole
  run.
- A tree replaces only the harness that it was compared with. When a person activates another harness before the round
  that proposes the tree is decided, that harness stays. The next iteration goes on from it, and the search keeps the
  tree.
- When a change of the tree needs a person's review
  ([Propose a candidate](../../docs/reference/http-api-recipe-runs.rst#propose-a-candidate)), the tree does not serve.
  It stays in the artifact list, where a person can activate it, and in the search.
- A proposer that does not answer loses no iteration: the next round asks again after five minutes. After 12 rounds in a
  row without an answer, the iteration ends without a tree.
- A proposer that refuses the request ends the run with the reason: a wrong key or model name, or a prompt that it
  does not take. For a prompt that is too long, lower `max_runs` or `run_chars`, and start a new run.
- While the scenario loads its model, an evaluation waits, and the next round asks again after five minutes. This loses
  no try. After 12 rounds in a row, the run ends with the reason.
- The state keeps at most 4000 characters of a hypothesis, of the changes and of an error.

## Files

```text
meta_harness/
  README.md            this page
  recipe/              the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml         the manifest: the script, its config and what it may do
    environment/Dockerfile  the image of each round
    src/run.py         one round: go on with the search until it waits for an evaluation
    src/population.py  the trees of the search, and what a prompt shows of them and of their runs
    src/proposal.py    the fields of the proposer's reply, and the checks of its tree
    src/evaluations.py  the evaluations of an iteration
    src/models.py      the calls to the proposer
    src/system_prompt.md, src/proposal_prompt.md  the prompts
  examples/pi/         a search over a pi harness
    serve.yaml         the deployment: the model under test, the proposer and the pi adapter
    config.json        the config of the run
  examples/terminus/   an example of a harness adapter in a Python package of its own. The recipe does not use it
```

The tests are in [`tests/recipes/meta_harness/`](../../tests/recipes/meta_harness/).

[`examples/terminus/`](examples/terminus/README.md) shows how to add a harness that Reef does not bundle: it registers
Harbor's Terminus 2 as the adapter `terminus`. This recipe cannot evolve that harness, since Terminus 2 does not run in
the task's container.
