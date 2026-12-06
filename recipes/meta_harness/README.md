# Meta-Harness

A harness evolution method after [Meta-Harness](https://github.com/stanford-iris-lab/meta-harness)
(Lee et al., [arXiv:2603.28052](https://arxiv.org/abs/2603.28052)): full-history search over a fixed model's
harness, scored on fixed evaluation tasks.

## What it trains

The harness: the files of the parts of its tree that `evolution.method.config.components` names. With no
`components`, a proposal may change every part of the adapter's tree: on pi the rules, the skills, the commands, the
extensions (code) and the config files. Each proposal is one complete tree, and the job refuses a tree that changes
a file of another part. The Terminal-Bench example sets `components: [extension]`, so the search rewrites only the
agent's code.

A training request starts each job. The job shows a proposer model the search so far: every earlier candidate with
its files, parent, outcome and scores, and excerpts of its evaluation runs. The proposer branches from any candidate
and returns one complete tree. Reef evaluates that tree and publishes it when its mean score is above the served
tree's.
[`algorithm.py`](algorithm.py) describes the job, the prompt and the refused replies.

Difference from upstream: upstream's proposer is a coding agent that reads the search as files. `MetaHarness` runs
no coding agent: it makes one model call per job with an excerpt of the history. [`agent/`](agent/README.md) runs
the upstream form on the deployment's coding agent, as a recipe of Reef's `AgentMethod`.

## When to use it

- To search over complete harness trees, code included, on fixed tasks with a scorer.
- With any Reef adapter and any run scorer.

To rewrite only harness text, with GEPA's minibatch and Pareto rules, use [GEPA](../gepa/README.md).
To learn from live sessions, use [ACE](../ace/README.md) or [ReasoningBank](../reasoning_bank/README.md).

## Requirements

- A Reef checkout, the model under test, and a separate proposer model in `harness.models`. No GPU.
- The Terminal-Bench example needs Linux, Python 3.12+, Git LFS, bubblewrap, an E2B key, and a
  [Terminal-Bench 2](https://github.com/harbor-framework/terminal-bench-2) checkout at the pinned revision.
  `pip install -e examples/terminal_bench` installs its `terminus` adapter.

## Run the example

From the repository root, after the setup of the [Terminal-Bench example](examples/terminal_bench/README.md#setup-and-run):

```bash
cd recipes/meta_harness/examples/terminal_bench
pip install -e .
./run.sh --tasks-root /opt/terminal-bench-2 --dry-run
./run.sh --task extract-elf --iterations 1 --repeats 1
```

The dry run checks the pinned tasks and renders the seed, without model calls. A live run sends one training request
per step and writes `work/<campaign-id>/summary.json`: each candidate's parent, outcome and scores.

## Configuration

`recipe.implementation: recipes.meta_harness.recipe:MetaHarnessRecipe` selects the recipe.
[`MetaHarnessRecipe`](recipe.py) names the class of each service and fixes three settings, so a recipe file sets
none of them: the method class; `training_mode: manual`, so each `POST /reef/train` runs one job
([manual training](../../docs/reference/http-api-training.rst#post-reef-train)); and the evaluation policy
`compare` with `statistic: mean`. The
[settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/terminal_bench/recipe.yaml),
[mounted on a scenario](../../docs/reference/configuration-recipe.rst#mount-a-recipe-on-a-scenario)):

- `evolution.method.config`: the fields of `MetaHarnessSettings` in [`algorithm.py`](algorithm.py): `mode`,
  `model`, `components`, `max_files`, `max_runs` and `run_chars`.
- `evolution.evaluation`: fixed `tasks` and a `scorer`. Keep the tasks fixed (no task collection), so that the
  scores of all candidates stay comparable.

Deployment file ([`serve.yaml`](examples/terminal_bench/serve.yaml),
[the deployment file](../../docs/reference/configuration.rst)):

- `harness.models.proposer`: the proposer. The method refuses the served model, and the recipe refuses a
  deployment that does not declare the proposer.

To evolve Terminus 2 code, set `harness.adapter: terminus` and `harness.executor: sandbox` in the deployment file,
and `components: [extension]` in the recipe file, as the example does.

## Results

[Terminal-Bench 2](RESULTS.md), a matched search against upstream from vanilla Terminus 2: Reef's best selected score
is 23/60 (baseline 20/60), upstream's 24/60 (its baseline). The [example's results](examples/terminal_bench/README.md#results)
give the settings, and [`results/reef_harness.py`](results/reef_harness.py) is the selected harness.

## Files

Each file holds the part of the method that one service runs:

```text
meta_harness/
  __init__.py          exports MetaHarnessRecipe, MetaHarness and MetaHarnessSettings
  recipe.py            MetaHarnessRecipe: the class of each service, and the deployments that it refuses
  algorithm.py         training service: MetaHarness.run, one complete tree per job from the whole search history
  population.py        the candidates of the history that a proposal may branch from
  excerpts.py          what a prompt shows of the candidates' evaluation runs
  proposal.py          the fields of the proposer's reply, and the files that a proposal must keep
  evaluation.py        the evaluation step of a job: KeepHigherMean keeps a tree whose mean score is above the head's
  system_prompt.md     the proposer's system prompt
  proposal_prompt.md   the instructions in front of the search state
  agent/               the same search with a coding agent as the proposer (AgentMethod prompts)
  examples/terminal_bench/
                       the Terminal-Bench search and its terminus adapter
  RESULTS.md           the Terminal-Bench comparison with upstream
  results/             the selected harness of that comparison
```

The report, the samples and the jobs are Reef's shared classes of harness evolution, so the package has no
`samples.py` or `jobs.py`. The tests are in [`tests/recipes/meta_harness/`](../../tests/recipes/meta_harness/).
