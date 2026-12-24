# Meta-Harness

Meta-Harness searches over complete harness trees, code included, for a fixed model. In each iteration a proposer
model reads the whole search so far and writes one new tree; the tree serves when its mean score on fixed tasks beats
that of the harness that serves. The method follows [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness)
(Lee et al., [arXiv:2603.28052](https://arxiv.org/abs/2603.28052)). It is a recipe directory, `recipe/`, whose script runs
the search in rounds. Reef's earlier built-in method `meta_harness` is gone
([Move from the built-in method](#move-from-the-built-in-method)).

- **You will:** search for a better pi or opencode harness on your own tasks.
- **You need:** a Reef checkout, the model under test and a separate proposer model, Docker, and a benchmark of Harbor
  tasks. No GPU.

## Run the example

The recipe directory runs the search as a script in rounds, each in a Docker container. It evolves a harness that runs
in the task's container, such as pi or opencode. The deployment file has a `harness.adapter`, and the two keys that run
recipe directories, as in [Write a recipe](../../docs/developer-guide/write-a-recipe.rst#run-the-recipe).

The AIME example of GEPA has [a complete deployment file](../gepa/examples/aime/rounds/serve.yaml) for pi, and
[the commands](../gepa/examples/aime/rounds/README.md#run-it) that create a scenario and upload benchmarks.

First create the scenario with its model, and give it a benchmark to search on. The scenario mounts no recipe file and
uses the benchmark in `train`.
Upload the Harbor tasks as a benchmark
([Upload tasks](../../docs/reference/http-api-data-upload.rst#upload-tasks)), then hold it in `train` with
`PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}` and the body `{"split": "train"}`.

The proposer is a model outside Reef. Its `api` is `openai` (the default), `responses` or `anthropic`: the recipe always
sends Chat Completions to Reef, which converts the call. Give the model a name under `inference.models` in the deployment
file. A name starts with a letter or a digit, has only
letters, digits, `_` and `-`, and is not `active` or `served`. A deployment with `reef.routing-manifest` serves none of
these models. For example:

```yaml
inference:
  models:
    proposer:
      url: https://api.example.com   # without /v1
      model: big-model
      api-key-env: PROPOSER_API_KEY
      timeout-s: 1800
```

`reef serve` needs `PROPOSER_API_KEY` in its environment. Reef adds the address and the key to each call. The rounds of
every scenario of the deployment can call the model. Then start the search with the name:

```bash
reef recipe run my-agent recipes/meta_harness/recipe --config '{"benchmark": "my-tasks", "model": "proposer"}'
```

`reef recipe status my-agent` shows the run, and its reason when it ended; `reef recipe stop my-agent RUN_ID` stops it.
On Linux, start Reef with the two flags and the random token of [Run the example](../minimal/README.md#run-the-example) of `minimal`.

The search starts from the harness that serves. To start from another one, import and serve it first.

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

Recipe directory: the keys of `config` in [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes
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

An `http` address of the proposer sends the key and the search unencrypted: use one only in a network that you trust.

Deployment file ([the deployment file](../../docs/reference/configuration.rst)): `harness.adapter`, the harness that the
search evolves, `inference.models` with the proposer, and `reef.recipe-sources` and `reef.recipe-api-url`.

## Results

No measured results.

## Differences from upstream

Upstream's proposer is a coding agent that reads the search as files. The recipe directory makes one model call for each
proposal, with an excerpt of the history. [`agent/`](agent/README.md) runs the upstream form on the deployment's coding
agent, as a folder of prompts for Reef's `AgentMethod`.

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
- When a change of the tree waits for a person's review, such as with `review_kinds: [extension]`, the tree does not
  serve. It stays in the artifact list, where a person can activate it, and in the search.
- A proposer that does not answer loses no iteration: the next round asks again after five minutes. After 12 rounds in a
  row without an answer, the iteration ends without a tree.
- A proposer that refuses the request ends the run with the reason: a wrong key or model name, or a prompt that it
  does not take. For a prompt that is too long, lower `max_runs` or `run_chars`, and start a new run.
- While the scenario loads its model, an evaluation waits, and the next round asks again after five minutes. This loses
  no try. After 12 rounds in a row, the run ends with the reason.
- The state keeps at most 4000 characters of a hypothesis, of the changes and of an error.

## Move from the built-in method

Reef's built-in harness method `meta_harness` is gone. A scenario whose recipe file names it does not load after the
upgrade: each request to the scenario returns 400 with `unknown evolution.method 'meta_harness'`. The other scenarios of
the deployment are not affected. A training request with the objective `meta_harness`, and a job of the method that waited
for the upgrade, fail with the same error.

1. Unmount the recipe from each such scenario, before or after the upgrade. The scenario keeps its records and its
   artifacts, and serves the same harness:

   ```bash
   export REEF_URL=http://127.0.0.1:8900    # the address of the deployment
   export REEF_TOKEN=reef-local             # its token
   curl -sS -f -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": null}' "$REEF_URL/reef/scenarios/SCENARIO/update"
   ```

2. Give the deployment file `reef.recipe-sources` and `reef.recipe-api-url`, and Docker on the host of Reef. Keep its
   `harness.adapter`.
3. Make each evaluation task a Harbor task whose verifier gives the score of your `scorer`, and upload the tasks as a
   benchmark ([Run the example](#run-the-example)).
4. Move the settings to `config` of the recipe directory, and start it on the same scenario:

   | Recipe file and deployment file | Recipe directory |
   |---|---|
   | `evolution.method.config.mode`, `components`, `max_files`, `max_runs`, `run_chars` | the same names, with the same defaults |
   | `evolution.method.config.model`, and its `harness.models` entry | `model`, the same entry under `inference.models` of the deployment file, with a name that is valid there, and `model_timeout_s` (at most 3000) |
   | `evolution.evaluation.tasks`, `scorer` | `benchmark`: Harbor tasks with their own verifiers |
   | `evolution.evaluation.repeats` | `rollouts_per_task` |
   | `evolution.evaluation.policy: compare` with `statistic: mean` | no setting: the script always compares means |
   | the text of a training request | `instruction` |
   | the number of training requests | `iterations` |
   | `evolution.seed` | import the harness and serve it before the run |

The new search starts from the harness that serves. It does not read the earlier candidates of the built-in method, which
stay in the directory `harness.state_dir`. The proposer reads other texts of a run than before:
the conversation and the verifier's texts ([How a search goes on](#how-a-search-goes-on)), and not all files that the run
left. A failed run of a new tree now counts against it.

**Terminal-Bench with Terminus 2 has no replacement.** The example that evolved the code of Terminus 2 on
Terminal-Bench 2 ran on the built-in method, and is gone with it. The recipe directory cannot evolve Terminus 2, because
this agent does not run in the task's container. The adapter stays in [`terminus/`](terminus/README.md), for other methods.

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
  agent/               the same search with a coding agent as the proposer (AgentMethod prompts)
  terminus/            the terminus adapter: Harbor's Terminus 2 as a Reef harness, a Python package of its own
```

The tests are in [`tests/recipes/meta_harness/`](../../tests/recipes/meta_harness/).
