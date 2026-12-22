# Meta-Harness

Meta-Harness searches over complete harness trees, code included, for a fixed model. In each job a proposer model
reads the whole search so far and writes one new tree; Reef publishes it when its mean score on fixed evaluation tasks
beats the served tree's. The method follows [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness)
(Lee et al., [arXiv:2603.28052](https://arxiv.org/abs/2603.28052)). The method is Reef's built-in harness method
`meta_harness`; this directory holds its example, its results, and a recipe directory, `recipe/`, that runs the same
search in rounds.

- **You will:** search for a better Terminus 2 agent on Terminal-Bench 2, one training request per step, or for a
  better pi or opencode harness on your own tasks, with the recipe directory.
- **You need:** a Reef checkout, the model under test and a separate proposer model, no GPU. The Terminal-Bench
  example also needs Linux, Python 3.12+, Git LFS, bubblewrap, an E2B key and a
  [Terminal-Bench 2](https://github.com/harbor-framework/terminal-bench-2) checkout at the pinned revision. The recipe
  directory needs Docker and a benchmark of Harbor tasks.

## Run the example

Do the setup of the [Terminal-Bench example](examples/terminal_bench/README.md#set-up-and-run) first. Then, from the
repository root:

```bash
cd recipes/meta_harness/examples/terminal_bench
pip install -e .
./run.sh --tasks-root /opt/terminal-bench-2 --dry-run
./run.sh --task extract-elf --iterations 1 --repeats 1
```

`pip install -e .` installs the example's `terminus` adapter. The dry run checks the pinned tasks and renders the
seed, without model calls. A live run sends one training request per step and writes `work/<campaign-id>/summary.json`:
each candidate's parent, outcome and scores.

### Run the recipe directory

The recipe directory runs the search as a script in rounds, each in a Docker container. It evolves a harness that runs
in the task's container, such as pi or opencode, and not Terminus 2. The deployment file has a `harness.adapter`, and
the two keys that run recipe directories, as in [Write a recipe](../../docs/developer-guide/write-a-recipe.rst#run-the-recipe).

First give the scenario a benchmark to search on. The scenario mounts no recipe file and uses the benchmark in `train`.
Upload the Harbor tasks as a benchmark
([Upload tasks](../../docs/reference/http-api-data-upload.rst#upload-tasks)), then hold it in `train` with
`PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}` and the body `{"split": "train"}`.

Then name the proposer in a copy of the directory, because a round reaches only the hosts of its `recipe.yml`:

```bash
cp -R recipes/meta_harness/recipe my-search
# In my-search/recipe.yml: egress: [api.example.com] and secrets: [PROPOSER_API_KEY]
reef recipe run my-agent my-search --config '{"benchmark": "my-tasks", "model_url": "https://api.example.com",
  "model": "big-model", "model_api_key_env": "PROPOSER_API_KEY"}'
```

`reef serve` needs `PROPOSER_API_KEY` in its environment. `reef recipe status my-agent` shows the run, and its reason
when it ended; `reef recipe stop my-agent RUN_ID` stops it. On Linux, set `reef.recipe-api-url` to an address of the host
that a container reaches ([Run the example](../minimal/README.md#run-the-example) of `minimal`).

The search starts from the harness that serves. To start from another one, import and serve it first.

## What it trains

The harness: the files of the parts of its tree that `evolution.method.config.components` names. With no `components`,
a proposal may change every part of the adapter's tree: on pi the rules, the skills, the commands, the extensions
(code) and the config files.

Each proposal is one complete tree, and the job refuses a tree that changes a file of another part. The Terminal-Bench
example sets `components: [extension]`, so the search rewrites only the agent's code.

A training request starts each job:

1. The job shows a proposer model the search so far: every earlier candidate with its files, parent, outcome and
   scores, and excerpts of its evaluation runs.
2. The proposer branches from any candidate and returns one complete tree.
3. Reef evaluates that tree and publishes it when its mean score is above the served tree's.

[`algorithm.py`](../../reef/train/harness_backend/methods/meta_harness/algorithm.py) describes the job, the prompt and the refused replies.

The recipe directory runs one iteration in two or three rounds, because a round ends while its tasks run:

1. Show the proposer the search, store the tree of its reply, and run the tree on the benchmark. The harness that
   serves runs too, when it has no scores yet.
2. When the runs ended, propose the tree if its mean score is above that of the harness that serves. This round ends
   for a tree that is proposed; without one, it starts the next iteration.

## When to use it

- To search over complete harness trees, code included, on fixed tasks with a scorer.
- With any Reef adapter and any run scorer. The recipe directory takes an adapter whose harness runs in the task's
  container, and the verifier of the tasks scores.

To rewrite only harness text, with GEPA's minibatch and Pareto rules, use [GEPA](../gepa/README.md).
To learn from live sessions, use [ACE](../ace/README.md) or [ReasoningBank](../reasoning_bank/README.md).

## Configuration

`recipe.implementation: reef.plugins.recipe_host:HarnessEvolutionRecipe` selects Reef's harness recipe. The report,
the samples and the jobs are its defaults, and the recipe file sets three settings:

- `recipe.config.evolution.method.module: meta_harness`, the built-in method;
- `recipe.config.training-mode: manual`, so each `POST /reef/train` runs one job
  ([manual training](../../docs/reference/http-api-training.rst#post-reef-train));
- the evaluation policy `compare` with `statistic: mean`.

The [settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/terminal_bench/recipe.yaml),
[mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.config.evolution.method.config`: the fields of `MetaHarnessSettings` in [`algorithm.py`](../../reef/train/harness_backend/methods/meta_harness/algorithm.py):
  `mode`, `model`, `components`, `max_files`, `max_runs` and `run_chars`.
- `recipe.config.evolution.evaluation`: fixed `tasks` and a `scorer`. Keep the tasks fixed (no task collection), so
  that the scores of all candidates stay comparable.

Recipe directory (`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by
key):

- `benchmark`: the tasks, at most 1000, which the scenario uses in `train` alone. `rollouts_per_task` (1) sets the runs of
  each one. One tree runs at most 10,000 rollouts.
- `iterations` (4): the run ends after this many proposals, also counting the refused ones. 0 sets no limit.
- `model_url`, `model`, `model_api` (`openai`, `responses` or `anthropic`), `model_api_key_env` and `model_timeout_s`
  (1800, at most 3000): the proposer. The served model never proposes. An `http` address sends the key and the search
  unencrypted: use one only in a network that you trust.
- `mode`, `components`, `max_files`, `max_runs` and `run_chars`: as for the built-in method.
- `instruction`: what you ask of the search, which each prompt shows.

Deployment file ([`serve.yaml`](examples/terminal_bench/serve.yaml),
[the deployment file](../../docs/reference/configuration.rst)):

- `harness.models.proposer`: the proposer. The method refuses the served model, and a job fails when the
  deployment does not declare the proposer.
- `harness.adapter: terminus` and `sandbox.harness-runs.provider: host`: evolve Terminus 2 code, with `components: [extension]`
  in the recipe file, as the example does.

## Results

[Terminal-Bench 2](RESULTS.md), a matched search against upstream from vanilla Terminus 2: Reef's best selected score
is 23/60 (baseline 20/60), upstream's 24/60 (its baseline). The [example's results](examples/terminal_bench/README.md#results)
give the settings, and [`results/reef_harness.py`](results/reef_harness.py) is the selected harness.

## Differences from upstream

Upstream's proposer is a coding agent that reads the search as files. `MetaHarness` runs no coding agent: it makes one
model call per job with an excerpt of the history. [`agent/`](agent/README.md) runs the upstream form on the
deployment's coding agent, as a folder of prompts for Reef's `AgentMethod`.

## Differences of the recipe directory

The recipe directory shows the proposer the same search, refuses the same replies with the same words, and selects by
the same rule as the built-in method. It differs in these points:

- The proposer reads less of a run: the agent's last reply, and the texts that the task's verifier writes to
  `/logs/verifier/judge/calls.jsonl`
  ([Read a rollout](../../docs/reference/http-api-recipe-runs.rst#read-a-rollout-of-an-evaluation)). The built-in
  method shows an excerpt of all files that the run left. [Show the proposer more of a run](#show-the-proposer-more-of-a-run)
  says how a task gives more.
- A run without a score does not run again. The comparison leaves out its pair, as the built-in method's does.
- An evaluation that failed or was cancelled runs again, up to three times. Then the tree loses; for the harness that
  serves, the run ends.
- Each tree runs once, on the model that the scenario serves then, and a round does not learn which model that was. So
  keep that model, its serving settings and the endpoint behind it the same for the whole run. When one of them
  changes, start a new run: it scores the harness that serves again, and its search starts without the earlier trees.
  The built-in method runs the harness that serves again when the name of the served model changes.
- A tree replaces only the harness that it was compared with. When a person activates another harness before the round
  that proposes the tree is decided, that harness stays. The next iteration goes on from it, and the search keeps the
  tree.
- When a change of the tree waits for a person's review, such as with `review_kinds: [extension]`, the tree does not
  serve. It stays in the artifact list, where a person can activate it, and in the search.
- A proposer that does not answer loses no iteration: the next round asks again after five minutes. After 12 rounds in a
  row without an answer, the iteration ends without a tree.
- The state keeps at most 4000 characters of a hypothesis, of the changes and of an error.

### Show the proposer more of a run

The proposer learns most from what the agent did. When you can change the verifier of your tasks, and it runs in the
agent's container, let it add the agent's trajectory to its texts, for example with these lines in its Python code. An
agent whose sessions Reef cannot read leaves no trajectory:

```python
import json
from pathlib import Path

trajectory = Path("/logs/agent/trajectory.json")
if trajectory.is_file():
    message = {"role": "assistant", "content": trajectory.read_text()}
    line = {
        "label": "trajectory",
        "request": {},
        "response": {"choices": [{"message": message, "finish_reason": "stop"}]},
        "started_at": 0,
        "duration_s": 0,
    }
    calls = Path("/logs/verifier/judge/calls.jsonl")
    calls.parent.mkdir(parents=True, exist_ok=True)
    with calls.open("a") as file:
        file.write(json.dumps(line) + "\n")
```

A round reads the last 32,768 characters of each text, and a prompt shows `run_chars` characters of a run: its first and
its last ones. Raise `run_chars` with a proposer that reads long prompts.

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
    src/system_prompt.md, src/proposal_prompt.md  the prompts, the same as the built-in method's
  agent/               the same search with a coding agent as the proposer (AgentMethod prompts)
  examples/terminal_bench/
                       the Terminal-Bench search and its terminus adapter
  RESULTS.md           the Terminal-Bench comparison with upstream
  results/             the selected harness of that comparison
```

The method is in [`reef/train/harness_backend/methods/meta_harness/`](../../reef/train/harness_backend/methods/meta_harness/). Each file holds one part of a job:

```text
meta_harness/
  __init__.py          exports MetaHarness and MetaHarnessSettings
  algorithm.py         MetaHarness.run, one complete tree per job from the whole search history; the recipe check
  population.py        the candidates of the history that a proposal may branch from
  excerpts.py          what a prompt shows of the candidates' evaluation runs
  proposal.py          the fields of the proposer's reply, and the files that a proposal must keep
  system_prompt.md     the proposer's system prompt
  proposal_prompt.md   the instructions in front of the search state
```

The method's tests are in
[`tests/train/harness_backend/methods/meta_harness/`](../../tests/train/harness_backend/methods/meta_harness/), and
those of the example and of the recipe directory in [`tests/recipes/meta_harness/`](../../tests/recipes/meta_harness/).
