# GEPA

GEPA improves the text of an agent's harness by reflection. A reflection model reads a candidate's runs with their
feedback and rewrites one file; Reef keeps the new tree when its mean validation score beats the served tree's. The
method reproduces [GEPA](https://arxiv.org/abs/2507.19457), reflective prompt evolution, after upstream GEPA v0.1.2,
and does not depend on the `gepa` package. The method is Reef's built-in harness method `gepa`; this directory holds
its example, and a recipe directory, `recipe/`, that runs the same search in rounds.

- **You will:** evolve the rules of a Pi harness on AIME 2025 problems, then score the first and the final tree on a
  held-out split.
- **You need:** a Reef checkout and a model endpoint, no GPU. The example uses OpenAI models (`OPENAI_API_KEY`) and
  Pi 0.84.2 (`REEF_PI_BINARY`).

## Run the example

```bash
cd recipes/gepa/examples/aime
uv pip install -e .
REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
export OPENAI_API_KEY=...
REEF_PI_BINARY=/path/to/pi REEF_GEPA_WORKERS=4 ./run.sh
```

The dry run checks the Pi version and the pinned AIME splits, and makes no model calls. A live run searches with a
budget of 150 metric calls, then scores the first and the final tree on the held-out split.

- `--seed` and `--budget` change the search.
- `REEF_GEPA_WORKERS` sets the runs at once (default 128).

The [AIME example](examples/aime/README.md) describes the run and its output.

### Run the recipe directory

The recipe directory runs the search as a script in rounds, each in a Docker container, on two benchmarks of Harbor
tasks: one for the minibatches and one for the validation pass. The scenario mounts no recipe file and uses both
benchmarks in `train`:

```bash
reef recipe run my-agent recipes/gepa/recipe \
  --config '{"train_benchmark": "my-train", "validation_benchmark": "my-validation"}'
```

[AIME with the recipe directory](examples/aime/rounds/README.md) gives every command, from the tasks to the run. To
explain to the reflection model why a run scored what it did, replace `src/feedback.py` in a copy of the directory.
`reef recipe status my-agent` shows the runs, and `reef recipe stop my-agent RUN_ID` stops one. On Linux, change
`reef.host` and `reef.recipe-api-url` in a copy of the deployment file, so that a container reaches Reef, and start
Reef with this copy and a long random token ([Run the example](../minimal/README.md#run-the-example) of `minimal`).

## What it trains

The text files of the harness tree: the rules, the skills and the commands. GEPA on Reef does not change tool code,
config or any other file of the tree.

One GEPA iteration starts in each job:

1. The method samples a parent from the archive's Pareto front.
2. It reads the parent's runs on a minibatch, with their feedback.
3. A reflection model rewrites one file.
4. A child that beats its parent on the minibatch goes to the job's evaluation, GEPA's validation pass. Reef keeps the
   child when its mean validation score is above the served tree's.
5. The next job adds the validation scores to the archive.

The recipe directory runs one iteration in two to four rounds, because a round ends while its tasks run:

1. Evaluate the parent on the minibatch.
2. Rewrite one file, and evaluate the child on the same minibatch.
3. A child that lost ends the iteration here. Otherwise evaluate it on the validation benchmark, and also the first
   harness, once.
4. Propose the child when its mean is above that of the harness that serves. This round ends for a child that is
   proposed; without one, it starts the next iteration, as round 3 does after a child that lost.

The example's [`recipe.yaml`](examples/aime/recipe.yaml) names the method and the evaluation.
[`algorithm.py`](../../reef/train/harness_backend/methods/gepa/algorithm.py) describes the iteration and the metric-call budget, and
[`archive.py`](../../reef/train/harness_backend/methods/gepa/archive.py) the Pareto fronts and parent sampling.

## When to use it

To improve harness text on fixed evaluation tasks with a scorer. Use another method for other cases:

- To change the whole tree, code included: [Meta-Harness](../meta_harness/README.md).
- To learn from live sessions without fixed tasks: [ACE](../ace/README.md) or
  [ReasoningBank](../reasoning_bank/README.md).

## Configuration

The [settings reference](../../docs/reference/configuration-settings.rst#harness-evolution) describes the
`recipe.config.evolution` keys.

Recipe file ([`recipe.yaml`](examples/aime/recipe.yaml),
[mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.implementation`: `reef.plugins.recipe_host:HarnessEvolutionRecipe`, Reef's harness recipe.
- `recipe.config.evolution.method.module`: `gepa`, the built-in method.
- `recipe.config.evolution.method.config`: the fields of `GEPASettings` in [`algorithm.py`](../../reef/train/harness_backend/methods/gepa/algorithm.py), such
  as `minibatch_size` (3), `max_metric_calls` and `components` (`[rules, skill]`). A job starts when `minibatch_size`
  reported runs wait; the recipe refuses a `recipe.jobs.job-samples` of another size.
- `recipe.config.evolution.evaluation`: the validation `tasks`, a `scorer`, and GEPA's validation pass:
  `policy: compare` with `statistic: mean`. The method refuses another policy or statistic.

Recipe directory (`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by
key):

- `train_benchmark` and `validation_benchmark`: the benchmarks, whose tasks the scenario uses in `train` alone. The
  validation benchmark has at most 1000 tasks.
- `minibatch_size` (3), `seed` (0), `skip_perfect_score`, `perfect_score` and `components` (`[rules, skill]`): as above.
- `max_metric_calls`: the budget, 150 by default, which is this recipe's own choice; 0 sets no limit.
- `validation_rollouts`: the runs of each validation task (1).
- `base_rules`: the rules of a harness that has no file to rewrite when the run starts; empty adds none.
- `model_url`, `model`, `model_api` (`openai` or `anthropic`) and `model_api_key_env`: a reflection model outside Reef.
  Also add its host to `src.egress` and the variable of its key to `src.secrets` of a copy of the directory. Without a
  `model_url`, the model that the scenario serves reflects. An `http://` address sends the key and the prompts
  unencrypted: use one only in a network that you trust.

Deployment file ([`serve.yaml`](examples/aime/serve.yaml), [the deployment file](../../docs/reference/configuration.rst)):

- `harness.models.reflection`: the reflection model. Without it, the served model reflects.

## Results

[GEPA on AIME 2025](examples/aime/README.md#the-validation-contract), two seeds against upstream GEPA: a mean
held-out gain of 16.00 points against 12.67 for upstream; the order changes between seeds. The records are in
[`examples/aime/results/`](examples/aime/results/).

## Limits

- GEPA's merge of two candidates is not implemented: each child comes from one parent.
- The reflection prompt is upstream's, word for word, so it holds trace text without a fence. Use traffic that you
  trust, or an [`activation`](../../docs/user-guide/recipes/recipe-file.rst#the-activation-section) rule that lets a person activate
  each tree.

## Differences of the recipe directory

The recipe directory draws the same parents, components and minibatches as the built-in method, sends the same prompts,
and accepts and archives by the same rules. It differs in these points:

- The tasks are Harbor tasks, and their verifier gives the score. The built-in method takes prompts and a scorer.
- Reef runs the parent on the minibatch also when the parent serves. The built-in method reads the reported traffic of
  the harness that serves.
- No score is reused: a parent runs again on a task that it ran before. Both count the same metric calls.
- The archive keeps each score for the whole run, so all of them must come from one model. When the scenario serves
  another model, the run ends with the reason, before it compares the new scores. Start a new run then: its search
  starts with the harness that serves, and scores it again. A round does not see a change of the serving settings, or
  another model behind the same name of a provider: keep those the same for the whole run.
- The minibatches always follow GEPA's epoch order over the training benchmark, whose tasks are sorted by name.
- A new version that a person serves is a new seed also when only a config or code file changed. A version of the
  archive that a person serves again keeps its scores, and is no new seed. When its validation gave no score at all, the
  validation runs again with the next child that goes to validation.
- The child serves when its mean is higher over the validation runs that have a score of the harness that serves. A
  failed run counts as 0, or as the lowest score that a version has for the same run when that is lower. This holds
  for the child in this comparison and on the minibatch, and for each version in the draw of the parents. The version
  itself can cause such a failure, for example with work that keeps the verifier busy until its time is over. The
  built-in method takes 0 on the minibatch and in the draw. In this comparison, it leaves out every pair with a failed
  run, so a child can win there on the runs that are left.
- An evaluation that failed or was cancelled runs again, up to three times. Then a child loses; for the harness that
  serves or a parent, the run ends.
- A model that does not answer loses no iteration: the next round asks again after five minutes. After 12 such rounds,
  the iteration ends without a child. It ends so at once when the model refuses the request, or when its reply holds no
  text.
- While the scenario loads its model, an evaluation waits, and the next round asks again after five minutes. This loses
  no try, no iteration and no metric call. After 12 rounds in a row, the run ends with the reason.
- A model call follows no redirect, so its key goes to no other host. A redirect ends the run, with the reason.

## Files

```text
gepa/
  README.md             this page
  recipe/               the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml          the manifest: the script, its config and what it may do
    environment/Dockerfile  the image of each round
    src/run.py          one round: go on with the open iteration until it waits for an evaluation
    src/archive.py      the candidates, Pareto fronts, draws and budget
    src/evaluations.py  the evaluations of an iteration, and what their runs left
    src/harness.py      the files of a harness that GEPA rewrites
    src/feedback.py     the feedback on one run; replace it for your benchmark
    src/example.py      what feedback.py gets of a run
    src/reflection.py   the rendering of the reflection prompt and the new text in the reply
    src/reflection_prompt.md  the upstream reflection prompt, verbatim
    src/model.py        the calls to the reflection model
  examples/aime/        the AIME 2025 validation run: harness, seed tree, serve.yaml, recipe.yaml and results
    rounds/             the same problems for the recipe directory: tasks, feedback, config and deployment
```

The method is in [`reef/train/harness_backend/methods/gepa/`](../../reef/train/harness_backend/methods/gepa/):

```text
gepa/
  __init__.py           exports GEPA, GEPASettings, Feedback and ScoreFeedback
  algorithm.py          GEPA, its settings, its recipe checks, one proposal per job, and the archive update of the next job
  feedback.py           the minibatch examples and the Feedback hook that reflection reads
  archive.py            the candidates, Pareto fronts, parent sampling and budget, in state/archive.json
  components.py         the tree's evolvable files as named texts
  reflection.py         the upstream reflection prompt's rendering and its reply extractor
  reflection_prompt.md  the upstream reflection prompt, verbatim
```

The method's tests are in [`tests/train/harness_backend/methods/gepa/`](../../tests/train/harness_backend/methods/gepa/),
and those of the recipe directory and the example in [`tests/recipes/gepa/`](../../tests/recipes/gepa/).
