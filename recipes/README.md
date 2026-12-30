# Recipes and examples

This directory is Reef's cookbook: recipes, with examples that run them. A **recipe** decides how a scenario learns:
which runs train, when a job starts, and which version serves ([How Reef
works](../docs/getting-started/concepts.rst)). One command starts a recipe on a scenario of a running Reef:

```bash
reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
  --config @recipes/minimal/examples/slime/config.json
```

[minimal](minimal/README.md) gives the whole run. The recipes and the examples do not ship in the Reef wheel: run them
from a Reef checkout.

## What a recipe holds

Every recipe has the same layout, however simple it is:

```text
recipes/<name>/
  README.md             what the recipe trains, how to run it, its settings and its results
  recipe/               the recipe directory: what reef recipe run uploads
    recipe.yml          the manifest: the script, its config and its permissions
    environment/
      Dockerfile        the image of each round
    src/
      run.py            the script of each round
    tests/              optional: a script that decides which candidate serves
    report.schema.json  optional: what Reef requires of a report
  examples/<example>/
    serve.yaml          the deployment file, which reef serve reads
    config.json         optional: the config of the recipe's run
    run.sh              optional: starts Reef and the recipe, and runs the loop
```

A recipe with one small example puts the files of the example directly in `examples/`. `examples/` also holds the code
that runs on the side of the agent, such as CORAL TTT's adapter: Reef uploads `recipe/` alone.

A recipe is a [recipe directory](../docs/user-guide/recipes/recipe-directory.rst): a manifest, an image and a script,
which Reef runs in rounds. It can also have `tests/`, a script that decides which candidate serves.

## Run an example

Set up an example that has a `run.sh` once, then run it:

```bash
cd recipes/sao/examples/imo_answerbench
pip install -e .     # the example's harness and its dependencies, such as reef-client and reef-eval
./run.sh
```

Most `run.sh` scripts keep their state and logs in `./work`. Each example's README says what it needs (GPUs, a model
key, Docker) and what it prints.

To run an example without `run.sh`, start Reef, then start the recipe in a second terminal:

```bash
reef serve -c recipes/<directory>/examples/<example>/serve.yaml
# In the second terminal:
reef recipe run <scenario> recipes/<directory>/recipe --model <model> \
  --config @recipes/<directory>/examples/<example>/config.json
```

A recipe directory needs Docker on the host of Reef, unless `sandbox.tasks.provider` names another sandbox, and a
deployment file that sets `reef.recipe-sources` and `reef.recipe-api-url` ([Run the
recipe](../docs/developer-guide/write-a-recipe.rst#run-the-recipe)).

## The catalog

Recipes that train weights need the GPU training stack or Tinker. Harness recipes need a model endpoint and no GPU.
The [recipes guide](../docs/user-guide/recipes.rst) shows the same catalog, with what each recipe needs in
`serve.yaml`.

### Recipes

Beta recipes are marked (beta). They stay under `recipes/beta/` until they publish complete, reproducible learning
results. Their integration and smoke tests check the wiring, not the learning performance. SAO, SDFT, SDPO and OPD
have the name of their algorithm: find them under [Algorithms](#algorithms).

| Recipe | Task type | What the recipe decides | Algorithm | Example |
|---|---|---|---|---|
| [minimal](minimal/README.md) | Every task type; the template for a new recipe | Each round trains on the reported runs that pass your check. The next round serves the new version. | `sft` | [Slime and Tinker](minimal/examples/) |
| [TTT-Discover](tttd/README.md) | Open-ended discovery | The scored attempts of one step form a grid of groups. One complete grid is one job. | `tttd` | [Circle packing and Erdős minimum overlap](tttd/examples/tttd/README.md); [Guidance-TTT](tttd/examples/guidance_ttt/README.md) on TriMul, where a guidance model trains and the executor stays frozen |
| [OpenClaw-RL](openclawrl/README.md) | Online learning from usage | A judge model scores each turn of a session from what follows it. Each judged turn is one sample. The agent sends no report. | `openclawrl` | [GSM8K homework stream](openclawrl/examples/openclawrl/README.md) |
| [Meta-Harness](meta_harness/README.md) | Offline tasks with a known answer | In each iteration, a proposer model reads the whole search so far and writes one new harness tree, code included. The tree serves when its mean score on a benchmark is higher. | None: its script runs the search | [pi](meta_harness/examples/pi/) |
| [GEPA](gepa/README.md) | Offline tasks with a known answer | In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness serves when its mean score on a benchmark is higher. | None: its script runs the search | [AIME](gepa/examples/aime/README.md) |
| [ACE](ace/README.md) | Online learning from usage | Each round learns from reported sessions, with or without a score, and writes short lessons into a playbook in the harness rules. | None: its script learns | [pi](ace/examples/) |
| [ReasoningBank](reasoning_bank/README.md) | Online learning from usage | Each round labels the agent's finished runs by a score or a judge model, and writes memory items from them, served as skills. | None: its script learns | [pi](reasoning_bank/examples/) |
| [SkillLibrary](skill_library/README.md) | Online learning from usage | A scored report can teach one procedural skill. A skill from a failure must improve a replay of that task. Replays also identify harmful skills. | None, its script learns | [pi](skill_library/examples/) |
| [CORAL TTT](beta/coral/README.md) (beta) | Open-ended discovery | [CORAL](https://github.com/Human-Agent-Society/CORAL) agents make graded attempts in git worktrees. The sibling attempts of one parent commit form one group. | `tttd` | [Your CORAL run](beta/coral/README.md#run-the-example) |
| [Reefine](beta/reefine/README.md) (beta) | Requests in plain language | Each request starts one job. A person activates the new tree, unless the config lets some changes serve by themselves. | `reefine` | [Example](beta/reefine/examples/README.md) |
| [AutoEnvScaling](beta/autoenvscaling/README.md) (beta) | Generated tasks | Seed tasks that pass the oracle and nop checks train. A coding agent can write variants of the tasks that are too easy or too hard. | `slime_dataset` on Slime, `group_mean_baseline` on Tinker | [TMax seeds](beta/autoenvscaling/examples/tmax_seeds/) |
| [Continual environments](beta/continual_envs/README.md) (beta) | Generated tasks | The failed sessions of each window of live traffic become Harbor tasks. The next window is the traffic of the trained policy. | `slime_dataset` | [TerminalWorld](beta/continual_envs/examples/terminalworld/) |
| [SPADE](beta/spade/README.md) (beta) | Generated tasks | One policy writes Harbor tasks and learns in them ([arXiv:2608.19197](https://arxiv.org/abs/2608.19197)). | `group_mean_baseline` | [Tinker](beta/spade/examples/tinker/) |

AutoEnvScaling, Continual environments and SPADE generate tasks: their scripts register Harbor tasks on the scenario as
a benchmark, and train on them.

### Algorithms

A training algorithm, such as a loss on Slime or Tinker, trains each job of a recipe. It is a built-in of its training
backend and ships with `reef-infra`. A recipe names it by the name in the first column: `permissions.objectives` of
`recipe.yml` lists it, and the script passes it to `reef.train` as `objective`. A recipe that changes a harness needs no
algorithm: its script makes the new harness.

| Algorithm | Backend | Task type | What it trains | Example |
|---|---|---|---|---|
| `sft` | Slime, Tinker | Every task type | Weights: cross-entropy on demonstrations, responses or conversations | The [minimal](minimal/README.md) recipe names it |
| `sao` | Slime | Offline tasks with a known answer | Weights: one scored rollout per prompt, with a critic as the baseline | [SAO](sao/README.md): IMOAnswerBench, CEO-Bench |
| `sdft` | Slime | Offline tasks with a known answer | Weights: the model with a demonstration in its prompt teaches the model without it | [SDFT](sdft/README.md): a skill stream |
| `sdpo` | Slime | Offline tasks with a known answer | Weights: the correct attempts at a question teach the other attempts | [SDPO](sdpo/README.md): SciKnowEval Chemistry |
| `opd` | Slime | Offline tasks with a known answer | Weights: a frozen teacher model scores each token of the student's own response | [OPD](opd/README.md): mathematical reasoning |
| `tttd` | Slime, Tinker | Open-ended discovery | Weights (LoRA): an adaptive-entropic advantage in each group, with a KL penalty to the base model | The [TTT-Discover](tttd/README.md) and [CORAL TTT](beta/coral/README.md) recipes name it |
| `group_mean_baseline` | Tinker | Every task type with scored attempts in groups | Weights (LoRA): the reward minus the mean reward of the group is the advantage, with no division by the standard deviation | The [SPADE](beta/spade/README.md) and [AutoEnvScaling](beta/autoenvscaling/README.md) recipes name it |
| `openclawrl` | Slime | Online learning from usage | Weights: the judge's reward, and distillation toward a frozen teacher that reads a hint | The [OpenClaw-RL](openclawrl/README.md) recipe names it |
| `slime_dataset` | Slime | Generated tasks | Weights: Slime's own rollouts and loss on a prompt dataset | The [Continual environments](beta/continual_envs/README.md) and [AutoEnvScaling](beta/autoenvscaling/README.md) recipes name it |
| `reefine` (beta) | Harness | Requests in plain language | Changes to the harness tree: skills, rules, agent commands or pi extensions | The [Reefine](beta/reefine/README.md) recipe names it |

### Task types

- **Open-ended discovery**: one hard problem with a measurable objective and no known answer. The recipe makes
  repeated attempts and trains on them at test time.
- **Offline tasks with a known answer**: independent tasks from a fixed set, each with a reference answer.
- **Online learning from usage**: sessions with a user, where the interaction itself is the signal. ACE and
  ReasoningBank learn without ground truth and run no evaluation rollout. SkillLibrary reads scored reports and can
  replay matching training tasks.
- **Generated tasks**: Harbor tasks that a model writes or varies. The recipe runs them and trains on their verifier
  scores.
- **Requests in plain language**: a person asks for a change to the harness, and each request starts one job.

## Add a recipe or an algorithm

- **A new recipe** gives a method its own control: which runs train, how they make a job, or when a version serves.
  Copy [`minimal/`](minimal/) and read [Write a recipe](../docs/developer-guide/write-a-recipe.rst). The recipe names
  a built-in algorithm by its name.
- **A new training algorithm** is a loss. Add it to its backend as a built-in, under
  `reef/train/<backend>/`, and register its name ([Write an
  algorithm](../docs/developer-guide/write-an-algorithm.rst)). Then add `recipes/<algorithm>/` with a README and the
  examples that run it. Do not put the algorithm's code in `recipes/`: the Reef wheel does not hold it, so a
  deployment that installs the wheel cannot train it.

[`test_recipe_layout.py`](../tests/contributing/test_recipe_layout.py) checks the layout of a recipe, its README and
its examples.

## Start from a small example

- [`minimal/`](minimal/) is the smallest complete weight recipe. Copy it to write a recipe.
- [`basic/`](basic/) is the simplest recipe, with the smallest example. The recipe reads the reports and trains nothing.
  The example has one Harbor task (`harbor/`), a harness that calls the model through Reef and reports the verifier's
  reward (`harness/`), `run.py` and `run.sh`. It has two deployment files:
  - `serve.yaml`: no GPU and no local model. Reef proxies to an HTTP provider.
  - `serve-sglang.yaml`: a local SGLang engine, and no training.

Copy a deployment file and adapt it. A flag overrides one key of the file, for example
`reef serve -c recipes/basic/examples/arithmetic/serve.yaml --reef.port 9000`
([The deployment file](../docs/reference/configuration.rst)).

[`tests/recipes/sao/test_sao_configs.py`](../tests/recipes/sao/test_sao_configs.py) resolves every deployment file of
the cookbook, with the job parameters of its recipe. Add a new deployment file to the
expected set of `test_user_facing_example_deployments_are_discovered`, or the test fails. The module skips where
`torch` is not installed, so run it where torch is, as CI does.
