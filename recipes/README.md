# Recipes and examples

This directory is Reef's cookbook: training methods (recipes) and the examples that run them. Pick a recipe from the
table, run its example, or copy one to write your own. A recipe is how a scenario learns
([How Reef works](../docs/getting-started/concepts.rst)).

[SFT](../docs/user-guide/recipes/sft.rst) ships with `reef-infra`. Every other recipe here is a package of this
repository, and does not ship in the Reef wheel: run it from a Reef checkout.

## Run an example

Each example directory holds two files, and optionally a launcher:

- `serve.yaml`: the deployment file, which `reef serve` reads.
- `recipe.yaml`: the recipe file, which the example's scenario mounts.
- `run.sh` (optional): starts Reef from `serve.yaml`, mounts `recipe.yaml` on the scenario, and runs the loop
  (`run.py`). An example without one, such as `minimal/`, has a client script or a README that gives the commands.

Set up an example that has a `run.sh` once, then run it:

```bash
cd recipes/sao/examples/imo_answerbench
pip install -e .     # the example's harness and its dependencies, such as reef-client and reef-eval
./run.sh
```

`run.sh` keeps its state and logs in `./work`. Each example's README says what it needs (GPUs, a model key,
Docker) and what it prints. A few drivers, such as GEPA's and Meta-Harness's, run the Reef server inside `run.py`.

To run the two files by hand:

```bash
reef serve -c recipes/<method>/examples/<example>/serve.yaml
reef scenario mount <scenario> recipes/<method>/examples/<example>/recipe.yaml
```

## The catalog

Weight recipes need the GPU training stack. Harness recipes need only a model endpoint. The root
[README](../README.md#-recipes-and-examples) and the [recipes guide](../docs/user-guide/recipes.rst) show the
same catalog.

| Recipe | Task type | Evolves | Example |
|---|---|---|---|
| [SFT](../docs/user-guide/recipes/sft.rst) | Every task type: demonstrations or imported examples | model weights | Ships with `reef-infra` |
| [TTT-Discover](tttd/README.md) | Open-ended discovery | model weights | [Circle packing and Erdős minimum overlap](tttd/examples/tttd/README.md) |
| [Guidance-TTT](tttd/examples/guidance_ttt/README.md) | Open-ended discovery | guidance-model weights; the executor stays frozen | [TriMul](tttd/examples/guidance_ttt/README.md) |
| [SAO](sao/README.md) | Offline tasks with a known answer | model weights | [IMOAnswerBench](sao/examples/imo_answerbench/README.md), [CEO-Bench](sao/examples/ceobench/README.md) |
| [SDFT](sdft/README.md) | Offline tasks with a known answer | model weights | [A skill stream](sdft/examples/skill_stream/README.md) |
| [SDPO](sdpo/README.md) | Offline tasks with a known answer | model weights | [SciKnowEval Chemistry](sdpo/examples/sciknoweval/README.md) |
| [OPD](opd/README.md) | Offline tasks with a known answer | model weights | [Mathematical reasoning](opd/examples/math/README.md) |
| [GEPA](gepa/README.md) | Offline tasks with a known answer | harness tree: rules, skills and agent commands | [AIME 2025](gepa/examples/aime/README.md) |
| [Meta-Harness](meta_harness/README.md) | Offline tasks with a known answer | harness: complete trees | [Terminal-Bench](meta_harness/examples/terminal_bench/README.md) ([results](meta_harness/RESULTS.md)) |
| [OpenClaw-RL](openclawrl/README.md) | Online learning from usage | model weights | [GSM8K homework stream](openclawrl/examples/openclawrl/README.md) |
| [ACE](ace/README.md) | Online learning from usage | harness rules: a playbook of lessons | [`serve.yaml` and `recipe.yaml`](ace/examples/) |
| [ReasoningBank](reasoning_bank/README.md) | Online learning from usage | harness skills: memory items | [`serve.yaml` and `recipe.yaml`](reasoning_bank/examples/) |

The task types:

- **Open-ended discovery**: one hard problem with a measurable objective and no known answer. The recipe makes
  repeated attempts and trains on them at test time.
- **Offline tasks with a known answer**: independent tasks from a fixed set, each with a reference answer.
- **Online learning from usage**: sessions with a user, where the interaction itself is the signal. ACE and
  ReasoningBank learn without ground truth and run no evaluation rollout (`policy: none`).

## Start from a small example

- [`minimal/`](minimal/) is the smallest complete weight recipe. Copy it to write a recipe, and read
  [Write a recipe](../docs/developer-guide/write-a-recipe.rst).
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

## Beta recipes

Beta recipes live under `recipes/beta/` until they publish complete, reproducible learning results. Their
integration and smoke tests check the wiring, not the learning performance.

| Recipe | What it does |
|---|---|
| [CORAL TTT](beta/coral/README.md) | Runs a [CORAL](https://github.com/Human-Agent-Society/CORAL) discovery task (parallel coding agents in git worktrees, graded attempts on one problem) with every agent call served through Reef. Sibling attempts of one parent commit train as one grouped step. Example: [`coral_demo`](beta/coral/examples/coral_demo/), with a no-GPU smoke run. |
| [SPADE](beta/spade/README.md) | Self play in adaptive synthetic executable environments ([arXiv:2608.19197](https://arxiv.org/abs/2608.19197)). One policy is an Environment Designer that writes Harbor tasks and a Reasoning Agent that learns in them. A task generator (`recipe.samples.generator`). |
| [AutoEnvScaling](beta/autoenvscaling/README.md) | A task generator: a pi coding agent in an E2B sandbox rebuilds recorded coding-agent sessions as Harbor tasks. It runs each task's oracle and nop check, and revises the task until the check passes. |
| [Continual environments](beta/continual_envs/README.md) | A task generator that turns the failed sessions of each window of live traffic into Harbor tasks. The next window is the traffic of the trained policy. |
| [Reefine](beta/reefine/README.md) | Turns a plain-language request into a harness update: skills, rules, agent commands or pi extensions. Code extensions wait for a promote before they serve. [Example](beta/reefine/examples/README.md). |

For SPADE, AutoEnvScaling and Continual environments, the built-in generated-task recipe runs the generated tasks
and trains on them. See each recipe's README to run it.
