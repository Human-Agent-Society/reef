# Coral

Test-time training of the served model on a [CORAL](https://github.com/Human-Agent-Society/CORAL) task. CORAL's
coding agents work on one problem in git worktrees, and every model call goes through Reef. The graded attempts train
the model, and later attempts run on the new weights. The recipe is beta
([issue #422](https://github.com/Human-Agent-Society/reef/issues/422));
[issue #3](https://github.com/Human-Agent-Society/reef/issues/3) tracks the experiment.

- **You will:** run two CORAL agents on a small coding task until 8 attempts are graded, and train a LoRA of Qwen3-8B
  on their scores.
- **You need:**
  - One node with 4 GPUs: 2 for the Slime actor and 2 for two SGLang engines.
  - Reef's Slime training environment ([Train model weights](../../../docs/user-guide/evolve-your-model.rst)).
  - CORAL at the pinned commit: `pip install -e .[coral]` in `examples/coral_demo`.
  - A CORAL runtime CLI on `PATH`, `opencode` by default (`npm install -g opencode-ai`). Any runtime that CORAL
    registers works (`--runtime claude_code`, `codex`), if it accepts an OpenAI-compatible endpoint for a local model.

## Run the example

```bash
cd recipes/beta/coral/examples/coral_demo
pip install -e .[coral]
npm install -g opencode-ai
./run.sh
```

`run.sh` does these steps:

1. It downloads `Qwen/Qwen3-8B` to `work/model` on the first run.
2. It starts `reef serve -c serve.yaml` and waits for `/healthz`.
3. It mounts `recipe.yaml` on the demo's scenario (`reef scenario mount coral-demo recipe.yaml`).
4. It runs `run.py`, which starts CORAL's `AgentManager` on the task in `task/`: implement a stable merge of two
   sorted lists, scored by the fraction of checks that pass. Two agents run until 8 attempts are graded (`--agents`,
   `--max-attempts`).

At the end, `run.py` prints the path of `work/coral-demo/bundle.json` and its token counts. The bundle holds the score
over time, the best attempt, the model revisions served and the token counts.

- Without GPUs, `smoke/run_smoke.sh` runs `run.py` against the Reef service with a canned model and a scripted CORAL
  runtime.
- `coral validate task/` checks the task package.

## What it trains

The served model's weights; the example trains a rank-32 LoRA of Qwen3-8B on Slime. The feedback is CORAL's grader
score of each attempt: a watcher reports each finalized attempt once, with the inference records of its calls.

The scored attempts that start from one parent commit form a group. When `group_size` of them have a score, the group
trains one step with the training backend's built-in `tttd` algorithm, TTT-Discover's (grouped leave-one-out
advantages), and later attempts run on the new weights. [`samples.py`](samples.py) gives the grouping, and
[`recipe.py`](recipe.py) names the algorithm (`algorithm = "tttd"`).

## When to use it

- A CORAL task: several coding agents, graded attempts on one problem, and a model that Reef serves and trains.

For one problem without CORAL's runtime, use [TTT-Discover](../../tttd/README.md).

Known limitations:

- A parent commit with fewer than `group_size` scored attempts never trains.
- The adapter puts its middleware inside CORAL's gateway ([`gateway_launcher.py`](gateway_launcher.py)). It is
  written against CORAL commit `0123dfb`, which the example pins.

## Configuration

Recipe file (`recipe.yaml`, [mounted on a scenario](../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.group-size`: the scored attempts of one parent that make a group; 4 by default,
  2 in the example ([`CoralSettings`](samples.py)).
- `recipe.samples.accept-multi-turn-policy-samples`: train all calls of an attempt as one sample;
  on by default in this recipe.
- `recipe.jobs.job-samples`: the samples of one job; 4 in the example, equal to `global-batch-size`.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job, such as `global-batch-size`
  (4) and `lr` (`4e-5`). Set `n-samples-per-prompt` to `group-size`.

Deployment file (`serve.yaml`, [the deployment file](../../../docs/reference/configuration.rst)):

- `training.options`: the other Slime options, such as the GPUs and the LoRA rank.

The example's `run.py` flags: `--agents`, `--max-attempts`, `--runtime` and `--model`.

See the [settings reference](../../../docs/reference/configuration-settings.rst) for the shared settings.

## Results

No measured results. The tests and the smoke run check the wiring, not learning.

## Files

```text
coral/
  __init__.py            exports the adapter and CoralRecipe
  recipe.py              CoralRecipe: the class of each step; the algorithm is the built-in tttd
  samples.py             samples service: CoralSamples and CoralGrouping, sibling groups of one parent commit
  jobs.py                samples, the data of a job: CoralJobData, complete sibling groups as one job
  middleware.py          ReefGatewayMiddleware: Reef scenario and tag headers on CORAL's gateway calls, and receipts
  gateway_launcher.py    puts the middleware inside CORAL's gateway
  journal.py             CallJournal: the append-only journal of the gateway's calls
  watcher.py             AttemptWatcher: reports each finalized attempt once
  reporter.py            AttemptReport: one attempt as a POST /reef/report
  bundle.py              the run's result bundle from the journal and the reports
  examples/coral_demo/
    serve.yaml           the Slime deployment: Qwen3-8B LoRA on 4 GPUs
    recipe.yaml          the CORAL recipe, which the demo's scenario mounts
    run.sh               downloads the model, starts Reef, mounts the recipe, runs run.py
    run.py               CORAL's AgentManager with the adapter and the watcher
    task/                the CORAL task: the seed, the grader and the LiteLLM gateway config
    smoke/               the run without GPUs: a canned Reef service and a scripted runtime
```

The tests are in [`tests/recipes/coral/`](../../../tests/recipes/coral/).
