# GEPA

GEPA improves the text of an agent's harness by reflection. A reflection model reads a candidate's runs with their
feedback and rewrites one file; the new harness serves when its mean validation score beats that of the harness that
serves. The method reproduces [GEPA](https://arxiv.org/abs/2507.19457), reflective prompt evolution, after upstream
GEPA v0.1.2, and does not depend on the `gepa` package. It is a recipe directory, `recipe/`, whose script runs the search
in rounds. Reef's earlier built-in method `gepa` is gone ([Move from the built-in method](#move-from-the-built-in-method)).

- **You will:** evolve the rules of a pi harness on AIME problems, and see each version that scores higher serve.
- **You need:** a Reef checkout (`recipes/` is not in the wheel), an OpenAI-compatible model endpoint, and Docker on the
  host of Reef for the rounds and the tasks, no GPU.

## Run the example

[AIME with GEPA](examples/aime/rounds/README.md) gives every command, from the tasks to the run.

For your own tasks, the recipe directory needs two benchmarks of Harbor tasks: one for the minibatches and one for the
validation pass. The scenario mounts no recipe file and uses both benchmarks in `train`:

```bash
reef recipe run my-agent recipes/gepa/recipe \
  --config '{"train_benchmark": "my-train", "validation_benchmark": "my-validation"}'
```

To explain to the reflection model why a run scored what it did, replace `src/feedback.py` in a copy of the directory.
`reef recipe status my-agent` shows the runs, and `reef recipe stop my-agent RUN_ID` stops one. On Linux, start Reef
with the two flags and the random token of [Run the example](../minimal/README.md#run-the-example) of `minimal`.

## What it trains

The recipe reads no report: Reef runs the tasks itself, and their verifiers give the scores.

The text files of the harness tree: the rules, the skills and the commands. GEPA on Reef does not change tool code,
config or any other file of the tree.

One iteration takes two to four rounds, because a round ends while its tasks run:

1. Sample a parent from the archive's Pareto front, and evaluate it on a minibatch.
2. A reflection model reads the parent's runs with their feedback, and rewrites one file. Evaluate this child on the same
   minibatch.
3. A child that did not beat its parent ends the iteration here. Otherwise evaluate it on the validation benchmark, and
   also the first harness, once.
4. Propose the child when its mean is above that of the harness that serves. This round ends for a child that is
   proposed; without one, it starts the next iteration, as round 3 does after a child that lost.

[Evolve a harness](../../docs/user-guide/evolve-your-harness.rst) explains each step with its code.

## When to use it

To improve harness text on fixed evaluation tasks with a scorer. Use another method for other cases:

- To change the whole tree, code included: [Meta-Harness](../meta_harness/README.md).
- To learn from live sessions without fixed tasks: [ACE](../ace/README.md) or
  [ReasoningBank](../reasoning_bank/README.md).

## Configuration

Recipe directory (`config` of [`recipe.yml`](recipe/recipe.yml), which `--config` of `reef recipe run` changes key by
key):

| Key | Type | Default | Meaning |
|---|---|---|---|
| `train_benchmark` | string | required | The benchmark of the minibatches, whose tasks the scenario uses in `train` alone |
| `validation_benchmark` | string | required | The benchmark of the validation pass, also in `train` alone; at most 1000 tasks |
| `minibatch_size` | integer | 3 | The tasks on which a parent and its child are compared |
| `validation_rollouts` | integer | 1 | The runs of each validation task; a task's score is their mean |
| `max_metric_calls` | integer | 150 | The budget: the run ends after this many scored rollouts. 0 sets no limit. The default is this recipe's own choice |
| `seed` | integer | 0 | The seed of the draws of parents and minibatches |
| `skip_perfect_score` | boolean | `true` | Skip an iteration whose parent scored at least `perfect_score` on each task of the minibatch |
| `perfect_score` | number | 1.0 | The score of a solved task |
| `components` | list of strings | `[rules, skill]` | The parts of the harness that GEPA rewrites: `rules`, `skill` or `command` |
| `base_rules` | string | empty | The rules of a harness that has no file to rewrite when the run starts; empty adds none |
| `model` | string | `active` | The reflection model: `active` is the model that the scenario serves. Another value is a [name of `inference.models`](#a-reflection-model-outside-reef) |
| `model_timeout_s` | number | 600 | The seconds of one call, at most 900, so that the repeats of a call end before Reef stops the round. The `timeout-s` of an entry of `inference.models`, 600 by default, also ends a call |

Deployment file ([`serve.yaml`](examples/aime/rounds/serve.yaml),
[the deployment file](../../docs/reference/configuration.rst)): `harness.adapter`, and `reef.recipe-sources` and
`reef.recipe-api-url`, which run recipe directories. `inference.models` names models outside Reef.

### A reflection model outside Reef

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
the key and the prompts unencrypted: use one only in a network that you trust. Then add the name to
the config of the run:

```json
{"train_benchmark": "my-train", "validation_benchmark": "my-validation", "model": "strong"}
```

## Results

No measured results of the recipe directory. The built-in method that it replaces ran on AIME 2025 with two seeds
against upstream GEPA: a mean held-out gain of 16.00 points against 12.67 for upstream; the order changes between seeds.
The [record of those runs](https://github.com/Human-Agent-Society/reef/blob/4f14e4653619b491477bdb95900e107a9ed45f0a/recipes/gepa/examples/aime/README.md#the-validation-contract) has their setup and scores.

The recipe directory draws the same parents, components and minibatches as the built-in method, sends the same prompts,
and accepts and archives by the same rules. The tests compare it with a recorded search of that method.

## Limits

- GEPA's merge of two candidates is not implemented: each child comes from one parent.
- The reflection prompt is upstream's, word for word, so it holds the texts of the runs without a fence. Use tasks that
  you trust, or an [`activation`](../../docs/user-guide/recipes/recipe-file.rst#the-activation-section) rule with
  `review_kinds`, which lets a person activate each change of those kinds.
  The version that adds `base_rules` waits too, and the run then ends: activate that version, then start the run again.

## How a search goes on

- No score is reused: a parent runs again on a task that it ran before. The budget counts each of these metric calls, as
  upstream does.
- The archive keeps each score for the whole run, so all of them must come from one model. When the scenario serves
  another model, the run ends with the reason, before it compares the new scores. Start a new run then: its search
  starts with the harness that serves, and scores it again. A round does not see a change of the serving settings, or
  another model behind the same name of a provider: keep those the same for the whole run.
- The minibatches follow GEPA's epoch order over the training benchmark, whose tasks are sorted by name.
- A new version that a person serves is a new seed also when only a config or code file changed. A version of the
  archive that a person serves again keeps its scores, and is no new seed. When its validation gave no score at all, the
  validation runs again with the next child that goes to validation.
- The child serves when its mean is higher over the validation runs that have a score of the harness that serves. A
  failed run counts as 0, or as the lowest score that a version has for the same run when that is lower. This holds
  for the child in this comparison and on the minibatch, and for each version in the draw of the parents. The version
  itself can cause such a failure, for example with work that keeps the verifier busy until its time is over.
- An evaluation that failed or was cancelled runs again, up to three times. Then a child loses; for the harness that
  serves or a parent, the run ends.
- A model that does not answer loses no iteration: the next round asks again after five minutes. After 12 such rounds,
  the iteration ends without a child. It ends so at once when the model refuses the request, or when its reply holds no
  text.
- While the scenario loads its model, an evaluation waits, and the next round asks again after five minutes. This loses
  no try, no iteration and no metric call. After 12 rounds in a row, the run ends with the reason.
- A model that Reef does not know by its name, or a key that is refused, ends the run, with the reason.

## Move from the built-in method

Reef's built-in harness method `gepa` is gone. A scenario whose recipe file names it does not load after the upgrade:
each request to the scenario returns 400 with `unknown evolution.method 'gepa'`. The other scenarios of the deployment
are not affected. A training request with the objective `gepa`, and a job of the method that waited for the upgrade, fail
with the same error.

1. Unmount the recipe from each such scenario, before or after the upgrade. The scenario keeps its records and its
   artifacts, and serves the same harness:

   ```bash
   export REEF_URL=http://127.0.0.1:8900    # the address of the deployment
   export REEF_TOKEN=reef-local             # its token
   curl -sS -f -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"recipe": null}' "$REEF_URL/reef/scenarios/SCENARIO/update"
   ```

2. Give the deployment file a token, `reef.recipe-sources` and `reef.recipe-api-url`, as in
   [`serve.yaml`](examples/aime/rounds/serve.yaml), and Docker on the host of Reef. Keep its `harness.adapter`.
3. Make each task a Harbor task whose verifier gives the score of your `scorer`, and upload them as two benchmarks: the
   tasks that your client ran and reported, and those of `evolution.evaluation.tasks`.
4. Move the settings to `config` of the recipe directory, and start it on the same scenario:

   | Recipe file and deployment file | Recipe directory |
   |---|---|
   | `evolution.method.config.minibatch_size`, `seed`, `skip_perfect_score`, `perfect_score`, `components` | the same names, with the same defaults |
   | `evolution.method.config.max_metric_calls` | the same name; the default is 150, not no limit |
   | `evolution.method.config.trainset_size` | no setting: the search always follows the order of the training benchmark |
   | `evolution.method.config.feedback`, a `Feedback` class | the function `feedback` of `src/feedback.py` |
   | `evolution.method.config.reflection_model`, and its `harness.models` entry | `model`, the same entry under `inference.models` of the deployment file, with a name that is valid there, and `model_timeout_s` |
   | the runs that a client reports | `train_benchmark`: Reef runs each parent itself |
   | `evolution.evaluation.tasks` and `scorer` | `validation_benchmark` |
   | `evolution.evaluation.repeats` | `validation_rollouts` |
   | `evolution.evaluation.policy: compare` with `statistic: mean` | no setting: the script always compares means |
   | `evolution.seed` with a `rules.md` | `base_rules`, for a harness that has no file to rewrite |

The new search starts from the harness that serves. It does not read the archive of the built-in method. A failed run of a
child now counts against it on the validation tasks; the built-in method left out every pair with a failed run.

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
  examples/aime/rounds/  the AIME problems as Harbor tasks, their feedback, the config of the run and the deployment
```

The tests are in [`tests/recipes/gepa/`](../../tests/recipes/gepa/).
