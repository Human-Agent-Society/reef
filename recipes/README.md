# Recipes and examples

This directory is Reef's cookbook. It holds two kinds of directory:

- **A recipe**: a package with a recipe class. A recipe is control's part of learning: what a report becomes, when a
  job starts, and which version serves. It names the training algorithm that trains each job
  ([How Reef works](../docs/getting-started/concepts.rst)).
- **The examples of an algorithm**: a README and the examples that run one training algorithm. A training algorithm,
  such as a loss on Slime or Tinker, or a harness evolution method, belongs to its training backend. It is a built-in
  of the backend and ships with `reef-infra`. Each example's recipe file names Reef's generic recipe and the algorithm
  by its name.

The recipe packages and the examples do not ship in the Reef wheel: run them from a Reef checkout.

## Run an example

Each example directory holds two files, and optionally a launcher:

- `serve.yaml`: the deployment file, which `reef serve` reads.
- `recipe.yaml`: the recipe file, which the example's scenario mounts. An example of a recipe directory, such as
  OPD's, has `config.json` instead: the config of its run, for `reef recipe run`.
- `run.sh` (optional): starts Reef from `serve.yaml`, starts the recipe on the scenario, and runs the loop
  (`run.py`). An example without one, such as `minimal/`, has a client script or a README that gives the commands.

Set up an example that has a `run.sh` once, then run it:

```bash
cd recipes/sao/examples/imo_answerbench
pip install -e .     # the example's harness and its dependencies, such as reef-client and reef-eval
./run.sh
```

Most `run.sh` scripts keep their state and logs in `./work`. Each example's README says what it needs (GPUs, a model
key, Docker) and what it prints.

To run the two files by hand:

```bash
reef serve -c recipes/<directory>/examples/<example>/serve.yaml
# With a recipe file:
reef scenario mount <scenario> recipes/<directory>/examples/<example>/recipe.yaml
# With a recipe directory:
reef recipe run <scenario> recipes/<directory>/recipe --model <model> \
  --config @recipes/<directory>/examples/<example>/config.json
```

## The catalog

A recipe file names the algorithm of each job: `recipe.config.job-parameters.objective` for weights, and
`recipe.config.evolution.method` for a harness. A recipe class can name the algorithm instead. Weight algorithms need
the GPU training stack or Tinker. Harness methods need only a model endpoint. The root
[README](../README.md#-recipes-and-examples) and the [recipes guide](../docs/user-guide/recipes.rst) show the same
catalog.

### Recipes

Beta recipes are marked (beta). They stay under `recipes/beta/` until they publish complete, reproducible learning
results. Their integration and smoke tests check the wiring, not the learning performance.

| Recipe | Task type | What the recipe decides | Algorithm | Example |
|---|---|---|---|---|
| [minimal](minimal/README.md) | Every task type; the template for a new recipe | A reported run that passes your check is one sample. Each new version serves at once. | `sft` | [Slime and Tinker](minimal/examples/) |
| [TTT-Discover](tttd/README.md) | Open-ended discovery | The scored attempts of one step form a grid of groups. One complete grid is one job. | `tttd` | [Circle packing and Erdős minimum overlap](tttd/examples/tttd/README.md); [Guidance-TTT](tttd/examples/guidance_ttt/README.md) on TriMul, where a guidance model trains and the executor stays frozen |
| [OpenClaw-RL](openclawrl/README.md) | Online learning from usage | A judge model scores each turn of a session from what follows it. Each judged turn is one sample. The agent sends no report. | `openclawrl` | [GSM8K homework stream](openclawrl/examples/openclawrl/README.md) |
| [Meta-Harness](meta_harness/README.md) | Offline tasks with a known answer | A recipe directory for a harness. In each iteration, a proposer model reads the whole search so far and writes one new harness tree, code included. The tree serves when its mean score on a benchmark is higher. | None: its script runs the search | No example: [how to run it](meta_harness/README.md#run-the-example) |
| [GEPA](gepa/README.md) | Offline tasks with a known answer | A recipe directory for a harness. In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness serves when its mean score on a benchmark is higher. | None: its script runs the search | [AIME](gepa/examples/aime/rounds/README.md) |
| [ACE](ace/README.md) | Online learning from usage | A recipe directory for a harness. Each round learns from reported sessions, with or without a score, and writes short lessons into a playbook in the harness rules. | None: its script learns | [pi](ace/examples/) |
| [ReasoningBank](reasoning_bank/README.md) | Online learning from usage | A recipe directory for a harness. Each round labels the agent's finished runs by a score or a judge model, and writes memory items from them, served as skills. | None: its script learns | [pi](reasoning_bank/examples/) |
| [CORAL TTT](beta/coral/README.md) (beta) | Open-ended discovery | [CORAL](https://github.com/Human-Agent-Society/CORAL) agents make graded attempts in git worktrees. The sibling attempts of one parent commit form one group. | `tttd` | No example: [how to connect a CORAL run](beta/coral/README.md#run-the-example) |
| [Reefine](beta/reefine/README.md) (beta) | Requests in plain language | Each request starts one job. A person activates a tree that changes a code extension. | `reefine` | [Example](beta/reefine/examples/README.md) |
| [AutoEnvScaling](beta/autoenvscaling/README.md) (beta) | Generated tasks | A pi coding agent rebuilds recorded coding-agent sessions as Harbor tasks, and revises each task until its oracle and nop checks pass. | `slime_dataset` on Slime; its own algorithm on Tinker | [Recorded sessions and TMax seeds](beta/autoenvscaling/examples/) |
| [Continual environments](beta/continual_envs/README.md) (beta) | Generated tasks | The failed sessions of each window of live traffic become Harbor tasks. The next window is the traffic of the trained policy. | `slime_dataset` | [TerminalWorld](beta/continual_envs/examples/terminalworld/) |
| [SPADE](beta/spade/README.md) (beta) | Generated tasks | One policy writes Harbor tasks and learns in them ([arXiv:2608.19197](https://arxiv.org/abs/2608.19197)). | The recipe directory trains `group_mean_baseline`; the example needs a Tinker algorithm of your own | [Tinker](beta/spade/examples/tinker/) |

AutoEnvScaling, Continual environments and SPADE are task generators: each names Reef's generated-task classes and its
generator in `recipe.samples.generator` ([Generated tasks](../docs/user-guide/recipes/generated-tasks.rst)).

### Algorithms

Each algorithm is a built-in of its backend. A recipe file names it by the name in the first column.

| Algorithm | Backend | Task type | What it trains | Example |
|---|---|---|---|---|
| `sft` | Slime, Tinker | Every task type | Weights: cross-entropy on demonstrations, responses or conversations | [SFT](../docs/user-guide/recipes/sft.rst); the [minimal](minimal/README.md) recipe names it |
| `sao` | Slime | Offline tasks with a known answer | Weights: one scored rollout per prompt, with a critic as the baseline | [SAO](sao/README.md): IMOAnswerBench, CEO-Bench |
| `sdft` | Slime | Offline tasks with a known answer | Weights: the model with a demonstration in its prompt teaches the model without it | [SDFT](sdft/README.md): a skill stream |
| `sdpo` | Slime | Offline tasks with a known answer | Weights: the correct attempts at a question teach the other attempts | [SDPO](sdpo/README.md): SciKnowEval Chemistry |
| `opd` | Slime | Offline tasks with a known answer | Weights: a frozen teacher model scores each token of the student's own response | [OPD](opd/README.md): mathematical reasoning |
| `tttd` | Slime, Tinker | Open-ended discovery | Weights (LoRA): an adaptive-entropic advantage in each group, with a KL penalty to the base model | The [TTT-Discover](tttd/README.md) and [CORAL TTT](beta/coral/README.md) recipes name it |
| `group_mean_baseline` | Tinker | Every task type with scored attempts in groups | Weights (LoRA): the reward minus the mean reward of the group is the advantage, with no division by the standard deviation | The [AutoEnvScaling](beta/autoenvscaling/README.md) recipe trains it under its own name on Tinker |
| `openclawrl` | Slime | Online learning from usage | Weights: the judge's reward, and distillation toward a frozen teacher that reads a hint | The [OpenClaw-RL](openclawrl/README.md) recipe names it |
| `slime_dataset` | Slime | Generated tasks | Weights: Slime's own rollouts and loss on a prompt dataset | The [Continual environments](beta/continual_envs/README.md) and [AutoEnvScaling](beta/autoenvscaling/README.md) recipes name it |
| `reefine` (beta) | Harness | Requests in plain language | Changes to the harness tree: skills, rules, agent commands or pi extensions | The [Reefine](beta/reefine/README.md) recipe names it |

The examples of a weight algorithm name `reef.plugins.samples:WeightTrainingRecipe` and the stages that the algorithm
reads. The examples of a harness method name `reef.plugins.recipe_host:HarnessEvolutionRecipe`.

### Task types

- **Open-ended discovery**: one hard problem with a measurable objective and no known answer. The recipe makes
  repeated attempts and trains on them at test time.
- **Offline tasks with a known answer**: independent tasks from a fixed set, each with a reference answer.
- **Online learning from usage**: sessions with a user, where the interaction itself is the signal. ACE and
  ReasoningBank learn without ground truth and run no evaluation rollout.
- **Generated tasks**: Harbor tasks that a task generator writes. The recipe runs them and trains on their verifier
  scores.
- **Requests in plain language**: a person asks for a change to the harness, and each request starts one job.

## Add a recipe or an algorithm

- **A new recipe** gives a method its own control: its report type, how a report becomes samples, how samples make a
  job, or when a version serves. Copy [`minimal/`](minimal/) and read
  [Write a recipe](../docs/developer-guide/write-a-recipe.rst). The recipe names a built-in algorithm by its name.
- **A new training algorithm** is a loss or a harness evolution method. Add it to its backend as a built-in, under
  `reef/train/<backend>/`, and register its name ([Write an algorithm](../docs/developer-guide/write-an-algorithm.rst)).
  Then add `recipes/<algorithm>/` with a README and the examples that run it. Its recipe files name Reef's generic
  recipe and the algorithm. Do not put the algorithm's code in `recipes/`: the Reef wheel does not hold it, so a
  deployment that installs the wheel cannot train it.

[`recipes/AGENTS.md`](AGENTS.md) gives the README template and the layout of an example.

## Start from a small example

- [`minimal/`](minimal/) is the smallest complete weight recipe. Copy it to write a recipe.
- [`basic/`](basic/) is the smallest complete loop, with no recipe: one Harbor task (`harbor/`), a harness that
  calls the model through Reef and reports the verifier's reward (`harness/`), `run.py` and `run.sh`. Its scenario
  mounts no recipe, so Reef records the traffic and trains nothing. It has two deployment files:
  - `external-provider.yaml`: no GPU and no local model. Reef proxies to an HTTP provider.
  - `local-sglang.yaml`: a local SGLang engine, and no training.

Copy a deployment file and adapt it. A flag overrides one key of the file, for example
`reef serve -c recipes/basic/external-provider.yaml --reef.port 9000`
([The deployment file](../docs/reference/configuration.rst)).

[`tests/recipes/sao/test_sao_configs.py`](../tests/recipes/sao/test_sao_configs.py) resolves every deployment file
of the cookbook and loads its recipe file. Add a new deployment file to the expected set of
`test_user_facing_example_deployments_are_discovered`, or the test fails. The module skips where `torch` is not
installed, so run it where torch is, as CI does.
