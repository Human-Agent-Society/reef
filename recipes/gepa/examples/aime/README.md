# GEPA on AIME: validating the method

This example validates the [GEPA method](../../README.md) against upstream [GEPA](https://github.com/gepa-ai/gepa) on
the upstream AIME quickstart. It runs the search with Pi, then scores the seed tree and the selected tree on a sealed
test split.

[`rounds/`](rounds/README.md) runs the same problems with GEPA's recipe directory.

The benchmark is the quickstart's: 45 training problems, 45 validation problems, a sealed 150-problem AIME-2025 test
split, a 150-call search budget, and seed 0. Nothing here imports `gepa`. The two places that reproduce upstream text,
the scorer's feedback wording and the epoch-shuffled minibatch order, say so in `harness/aime.py`.

- **You will:** run one GEPA search on AIME and get the seed and selected scores on the test split in
  `work/summary.json`.
- **You need:**
  - Pi `0.84.2` (`REEF_PI_BINARY`);
  - an `OPENAI_API_KEY` for a live run. The dry run needs no key;
  - no GPU and no Git LFS: the embedded service keeps its artifacts under `./work`.

## Set up and run

```bash
pip install -e .                       # datasets, reef-client
REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
```

The dry run makes no model call. It:

- checks that the Pi binary is `0.84.2`;
- loads and hash-checks the pinned splits;
- boots the recipe from `recipe.yaml` with the validation set filled in, and prints the plan.

Then start a live run:

```bash
OPENAI_API_KEY=... REEF_PI_BINARY=/path/to/pi ./run.sh
```

A live run is roughly 150 search runs plus the evaluation's validation passes, then 300 test runs. Everything goes to
`./work`, and a rerun resumes from it.

The credential is read once and given to the embedded service as its upstream. It is never written into a candidate,
a checkpoint or a published tree; the Pi runs authenticate to the local service with a placeholder.

## How it maps to GEPA

GEPA is Reef's built-in harness method `gepa` (`reef/train/harness_backend/methods/gepa/`), which `recipe.yaml`
names in `evolution.method` of Reef's harness recipe, `reef.plugins.recipe_host:HarnessEvolutionRecipe`. The archive
is the method's `state/archive.json`, which Reef commits with each step.

| GEPA | Reef |
| --- | --- |
| Candidate prompt | a harness tree; the evolvable file here is `rules.md`, rendered into Pi's package as `plugin/rules.md` |
| Pareto-sample a parent from the archive | `Archive.select_parent` over per-problem fronts, dominated candidates pruned |
| Evaluate the parent on a train minibatch, with traces | the served tree's own recorded traffic: the driver runs the minibatch through the service, so the method gets the transcripts free; any other parent runs as runs through `services.evaluate` |
| Reflect on one component and propose a rewrite | `models["reflection"]` (gpt-5) with GEPA's own prompt, over `Inputs` / `Generated Outputs` / `Feedback` records |
| Accept the child iff it beats the parent on the minibatch | the method runs the child through `services.evaluate` and leaves `harness/` unchanged on a reject, so the step publishes nothing and commits the archive |
| Full validation pass, then Pareto update | `evolution.evaluation.tasks` is the validation set: the step's evaluation scores the child on it, and the next step reads the per-task scores from the history into the archive |
| Serve the argmax-mean candidate | the recipe's policy, `compare` with `statistic: mean`, publishes a strict mean improvement over the served tree's validation scores, which the score cache keeps, so the served tree stays the archive's best; it publishes the tree for `GET /reef/harness` |

Seed files, not a custom Pi command line, reproduce the upstream request. Neither is evolvable (`components: [rules]`):

- `seed/config/primary.json` sets `defaultTools: []`, which Reef's own extension applies.
- The extension `seed/extensions/reef-quickstart-system.ts` makes the rendered rules text Pi's entire system prompt at
  `before_agent_start`, and flattens a single-part user message to the plain string upstream sends. It reads the
  package's `rules.md` at startup, so `rules.md` can evolve freely.

### One round

1. Pull the served source tree (`GET /reef/harness?form=source`).
2. Read the archive from the latest commit and settle it from the history.
3. Draw the iteration's plan as the method will: its parent choice and its three training problems.
4. Render the tree with a model binding pointed back at the embedded service, and run each problem as a Pi run.
5. Score each run, find its recorded request by problem text, and report the score against it.

The third report fills the step's job data (the method's `minibatch_size: 3`) and schedules the training step. There
the method proposes, the evaluation validates, and a win publishes. Rounds stop when the archive reaches the
metric-call budget.

## Workers and executors

Runs are independent. `REEF_GEPA_WORKERS` (default 128) sets the runs at once everywhere: the evaluation's validation
pass (through `execution.evolution.workers`), the driver's minibatch and the test passes. It changes wall time only.

- 128 workers are 128 persistent Python worker processes. Reduce `REEF_GEPA_WORKERS` to fit host memory and provider
  rate limits, for example `REEF_GEPA_WORKERS=4 ./run.sh`.
- `REEF_GEPA_EXECUTOR` selects the validation pool. `auto` (the default) selects `uni` for one worker and `mp` for
  more (or Ray in an existing multi-worker placement group). `ray` runs Ray actors; `uni` with `REEF_GEPA_WORKERS=1`
  runs one in-process worker.
- `--budget` lowers the search budget for a shorter run.
- `REEF_GEPA_MULTI=1` adds an `aime-solver` skill to the seed tree and evolves it with `rules.md`. This is the
  extension case, not the comparison.

The driver gives every worker one `AIMEScorer` with a serializable snapshot of the answers. Labels stay in scorer
state, not in the task prompts or rendered harness files. A custom hook must carry its own serializable state to run
across processes.

### Run on Ray

For example, a two-worker local Ray run:

```bash
pip install 'ray[default]'
REEF_GEPA_EXECUTOR=ray REEF_GEPA_WORKERS=2 ./run.sh
```

- **An existing cluster:** also set `RAY_ADDRESS` (for example `ray://head-node:10001`). Every node needs compatible
  Python and Ray, the same Reef revision, Node.js, and Pi `0.84.2` at a path that `REEF_PI_BINARY` resolves.
- **What Ray gets:** only this example's `harness/` package, through Ray's runtime environment; not the work directory
  or credentials. In a Ray runtime that you started, provision that package yourself: the driver does not reconfigure
  or shut down a runtime it does not own.
- **What runs on Ray:** only the evaluation's worker pool: the validation passes, every child, and a parent that never
  served. The driver's minibatch and test passes use local threads.
- **Trust:** validation workers call the upstream model directly and receive the model credential in their run
  binding. Use only trusted Ray nodes. The embedded service stays bound to `127.0.0.1`.
- **Size:** each worker requests one logical CPU and no GPU, so 128 workers need 128 free logical CPUs. Change
  `execution.evolution.resources.cpus_per_worker` only when the workload needs it. The worker count does not
  autoscale.
- The driver forwards top-level `execution` and `executors`, including named profiles and Ray actor options such as
  `runtime_env`. `--dry-run` does not launch workers or check remote dependencies.

## What a run keeps

Everything under `./work`, and a rerun resumes from it:

- `reef-data/`: the scenario's records and commits. Each commit carries the method's `archive.json`: the candidates,
  their validation vectors, the metric-call count and the seeded generator's state. The generator draws parents and
  training problems in upstream's order, so seed 0 here shows the reflection model the same problems as the official
  seed-0 run.
- `harness/`: the scenario's history (every candidate tree, scored run and decision), which is the score cache, and
  the step records. Each step record's `calls.json` keeps the reflection's prompt and reply.
- `artifacts/`: the snapshot chain.
- `heldout/{frozen,selected}/example-NNNN.json`: one checkpoint per test run, keyed by the problem and the tree it ran
  on. A checkpoint written for a different tree is refused, never folded into the score.
- `seed/`, `served/`, `selected/`: the seed tree the recipe boots from (the scenario's root snapshot holds it), and the
  source trees that the last round and the test pass pulled.
- `summary.json`: the validation seed and selected means from the archive, both test scores, the candidate count, the
  metric calls, and the retained official numbers beside them.

## The validation contract

Four runs on 2026-09-02, two of the upstream optimizer and two of this method, across two seeds, with the models,
split, budget, scorer, and worker count held fixed. Every run produced four candidates and consumed 198 metric calls.

The runs pair by seed: at a given seed both arms reflect on the same training problems in the same order. The method's
two runs predate the current driver; a fresh run on it is pending.

| seed | arm | frozen | selected | improvement |
| ---: | --- | ---: | ---: | ---: |
| 0 | upstream GEPA | 31.33% | 42.67% | +11.33 pp |
| 0 | this method | 26.67% | 46.67% | +20.00 pp |
| 1 | upstream GEPA | 26.67% | 40.67% | +14.00 pp |
| 1 | this method | 24.00% | 36.00% | +12.00 pp |
| | upstream mean | | | +12.67 pp |
| | this method mean | | | +16.00 pp |

The means are across seeds because one run of this search has no stable number to report. GEPA is a stochastic
optimization: the reflection model writes a different prompt each time, and the task model scores a given prompt
differently from run to run.

This method is 8.67 points above upstream at seed 0 and 2.00 below it at seed 1, and a difference that changes sign
between seeds is sampling. The frozen column is the yardstick, being the same seed prompt in all four runs, and it
scores between 36 and 47 of 150. The records are in [`results/`](results/).

The deterministic half of the contract is `tests/recipes/gepa/test_gepa_aime_harness.py`, which runs with no model and
no Pi binary: the scorer, the feedback wording, the dataset drift refusal, and the driver's record lookup and report
against a real embedded service with a stubbed inference backend.

Where the upstream package is installed, `tests/train/harness_backend/methods/gepa/test_gepa_fidelity.py` drives `gepa.optimize` and this
method side by side on a synthetic task from the same seed, the method through whole steps on the real backend, and
requires the same candidates, parents, minibatches, and validation means at every iteration.

## Deviations

- **The score cache.** A (tree, problem) pair with a score in the history does not run again, except a run that
  could not run. So a parent reuses an earlier minibatch score where upstream would sample it again. The archive still
  charges every metric call that upstream charges, so the budget means the same.
- **A new cache.** A change of the evaluation context starts a new cache. The context is the served model and the
  named models, the adapter and its version, the harness binary (`harness.binary`), the scorer, the run settings
  (`task_timeout_s`, `forbid_residue`), and the run sandbox (`sandbox.harness-runs`).
- **The training minibatch** is recorded traffic through the service, not a direct evaluation call. The driver
  scores it once, and the method reads the score from the transcript.
- **The validation set.** `evolution.evaluation.tasks` is data, not configuration, so `recipe.yaml` ships it empty and
  `run.py` fills it from the pinned split before `build_recipe`.
