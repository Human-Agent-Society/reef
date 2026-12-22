# Meta-Harness with a coding agent as the proposer

This folder runs the upstream form of Meta-Harness: a coding agent with the filesystem of the search proposes each
tree. It is a method made of prompts (`reef.plugins.training_backend:AgentMethod`), not Python code. The
[recipe directory](../README.md) runs the same search with one model call for each proposal, which sees an excerpt of the
history in its prompt.

It needs a deployment with a coding agent and a sandbox for it, a proposer model in `harness.models`, and evaluation tasks
with a scorer. A scenario mounts it with a recipe file; it does not run as a recipe directory.

## How a job runs

In each job, the deployment's coding agent:

1. reads the search's history as files;
2. branches from any candidate and writes one complete tree in `harness/`;
3. checks and scores the tree through Reef's tools.

`START.md` is the prompt of every job. The search keeps its state in the history, so the folder has no `RESUME.md`.

## Configure it

A training request starts each job, and the `compare` policy on means selects. Add your `tasks` and a `scorer` to
`evaluation`. The recipe file (`recipe.yaml`) sets these:

```yaml
# The recipe file: the recipe section that a scenario mounts.
recipe:
  implementation: reef.plugins.recipe_host:HarnessEvolutionRecipe
  config:
    training-mode: manual        # each POST /reef/train runs one job
    evolution:
      method:
        module: reef.plugins.training_backend:AgentMethod
        config:
          prompts: recipes/meta_harness/agent
          model: proposer          # a harness.models entry of the deployment file, never the model under test
      evaluation:
        policy: compare
        statistic: mean
```

The coding agent is the deployment's. Set it in the `harness` section of the deployment file (`serve.yaml`), and
its sandbox in the `sandbox` section:

```yaml
harness:
  agent:
    adapter: claude                # the coding agent that proposes
sandbox:
  harness-agent:
    provider: host                 # bubblewrap on Linux, Seatbelt on macOS
```
