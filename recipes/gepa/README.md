# gepa

A harness evolution method that reproduces [GEPA](https://arxiv.org/abs/2507.19457), reflective prompt evolution,
after upstream GEPA v0.1.2. It does not depend on the `gepa` package.

## What it trains

The harness text: rules, skills and commands. Each job is one GEPA iteration. The method samples a parent from the
archive's Pareto front and reads the parent's traces on a minibatch with their feedback. A reflection model rewrites
one file. A child that beats its parent on the minibatch goes to the job's evaluation, and Reef publishes it when
its mean validation score is above the served tree's. [`method.py`](method.py) describes the iteration and the
metric-call budget, and [`archive.py`](archive.py) the Pareto fronts and parent sampling.

## When to use it

To improve harness text on fixed evaluation tasks with a scorer. To change the whole tree, code included, use
[Meta-Harness](../meta_harness/README.md). To learn from live sessions without fixed tasks, use
[ACE](../ace/README.md) or [ReasoningBank](../reasoning_bank/README.md).

## Requirements

- A Reef checkout and a model endpoint; no GPU. The example uses OpenAI models and needs `OPENAI_API_KEY`.
- The example needs Pi 0.84.2 (`REEF_PI_BINARY`).
- The reflection prompt is upstream's, word for word, so it holds trace text without a fence. Use traffic that you
  trust, or an [`activation`](../../docs/reference/configuration-settings.rst#recipe) rule that lets a person
  activate each tree.

## Run the example

```bash
cd recipes/gepa/examples/aime
uv pip install -e .
REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
export OPENAI_API_KEY=...
REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh
```

The dry run checks the Pi version and the pinned AIME splits, and makes no model calls. A live run searches with a
budget of 150 metric calls, then scores the first and the final tree on the held-out split. `--seed` and `--budget`
change the search; `REEF_GEPA_WORKERS` defaults to 128. The [AIME example](examples/aime/README.md) describes the
run and its output.

## Configuration

The [settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys. Start from the example's [`gepa.yaml`](examples/aime/gepa.yaml). A deployment sets:

- `evolution.method`: `recipes.gepa:GEPA`. Its `config` keys are the fields of `GEPASettings` in
  [`method.py`](method.py), such as `minibatch_size` (3), `max_metric_calls` and `components` (`[rules, skill]`).
- `evolution.models.reflection`: the reflection model. Without it, the served model reflects.
- `evolution.evaluation`: the validation `tasks`, a `scorer`, `policy: compare` and `statistic: mean`
  (the default statistic is `wins`).
- `pipeline.sample2job.config.job_samples`: equal to `minibatch_size`, so that a job reads one minibatch.

## Results

[GEPA on AIME 2025](examples/aime/README.md#the-validation-contract), two seeds against upstream GEPA: a mean
held-out gain of 16.00 points against 12.67 for upstream; the order changes between seeds. The records are in
[`examples/aime/results/`](examples/aime/results/).

## Files

```text
gepa/
  __init__.py           exports GEPA, GEPASettings, Feedback and ScoreFeedback
  method.py             GEPA: its settings, the Feedback hook and one iteration per job
  archive.py            the candidates, Pareto fronts, parent sampling and budget, in state/archive.json
  components.py         the tree's evolvable files as named texts
  reflection.py         the upstream reflection prompt's rendering and its reply extractor
  reflection_prompt.md  the upstream reflection prompt, verbatim
  examples/aime/        the AIME 2025 validation run: harness, seed tree, gepa.yaml and results
```

The tests are in [`tests/recipes/gepa/`](../../tests/recipes/gepa/).
