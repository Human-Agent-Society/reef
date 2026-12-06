# Recipes and examples

Setup, once per example directory (installs the example's harness and its
declared dependencies, including `reef-client` and, where used,
[reef-eval](https://github.com/Human-Agent-Society/reef-eval)):

```bash
pip install -e .
```

Then `./run.sh`. It starts Reef from the example's deployment file
(`serve.yaml`), mounts the example's recipe file (`recipe.yaml`) on the
example's scenario, and runs the loop (`run.py`).

The catalog below groups recipes by the **task type** they serve and by
**what they evolve**, model weights or the agent harness. Weight recipes need
the GPU training stack, while harness recipes need only a model endpoint.
[SFT](../docs/user-guide/recipes/sft.rst) ships with `reef-infra`, and every
other recipe here is a cookbook package. [Basic](#basic) is the
record-only starting stack and stays outside the catalog, and
[beta recipes](#beta-recipes) join it once they publish learning results. The
root [README](../README.md#-recipes-and-examples) and the
[recipes guide](../docs/user-guide/recipes.rst) show the same catalog.
To write a recipe, copy [minimal](minimal/), the smallest complete weight
recipe, and read [Write a recipe](../docs/developer-guide/write-a-recipe.rst).

## Open-ended discovery

One hard problem with a measurable objective and no known answer, where the
recipe makes repeated attempts and trains on those attempts at test time.

| Recipe | Evolves | Code | Docs | Example |
|---|---|---|---|---|
| TTT-Discover | model weights | [`recipes/tttd/`](tttd/) | [TTT-Discover](tttd/README.md) | [TTT-Discover on circle packing and Erdős minimum overlap](tttd/examples/tttd/README.md) |
| Guidance-TTT | guidance-model weights; the executor stays frozen | [`recipes/tttd/`](tttd/) | [Guidance-TTT](tttd/examples/guidance_ttt/README.md) | [Guidance-TTT on TriMul](tttd/examples/guidance_ttt/README.md) |

[TTT-Discover](tttd/examples/tttd/README.md) separates a normal, service-agnostic rollout
harness from its Reef adapter. It demonstrates grouped discovery rollouts,
continuous evaluation, exact inference-to-report references, and
paper-faithful PUCT state reuse. Its README keeps the formal circle-packing
runs and an Erdős run, with the stored W&B history.

[Guidance-TTT](tttd/examples/guidance_ttt/README.md) trains a summary-only Qwen guidance
policy while a frozen external execution model writes verifier-scored
programs. It demonstrates how to attach an execution model without adding it
to Reef's training or inference-token capture path.

## Offline tasks with a known answer

Independent tasks from a fixed set, each with a reference answer. The recipe
samples one job's responses through Reef, trains on them, and serves the next
responses from the update.

| Recipe | Evolves | Code | Docs | Example |
|---|---|---|---|---|
| SAO | model weights | [`recipes/sao/`](sao/) | [SAO](sao/README.md) | [SAO on IMOAnswerBench](sao/examples/imo_answerbench/README.md), [SAO on CEO-Bench](sao/examples/ceobench/README.md) |
| SDFT | model weights | [`recipes/sdft/`](sdft/) | [SDFT](sdft/README.md) | [SDFT on a skill stream](sdft/examples/skill_stream/README.md) |
| SDPO | model weights | [`recipes/sdpo/`](sdpo/) | [SDPO](sdpo/README.md) | [SDPO on SciKnowEval Chemistry](sdpo/examples/sciknoweval/README.md) |
| OPD | model weights | [`recipes/opd/`](opd/) | [OPD](opd/README.md) | [OPD on mathematical reasoning](opd/examples/math/README.md) |
| GEPA | harness tree: rules, skills, and agent commands | [`recipes/gepa/`](gepa/) | [GEPA](gepa/README.md) | [GEPA on AIME 2025](gepa/examples/aime/README.md) |
| Meta-Harness | harness: complete trees | [`recipes/meta_harness/`](meta_harness/) | [Meta-Harness](meta_harness/README.md) | Meta-Harness on Terminal-Bench: [example](meta_harness/examples/terminal_bench/README.md), [results](meta_harness/RESULTS.md) |

[SAO](sao/examples/imo_answerbench/README.md) is the functional smoke for the cookbook
SAO recipe, the smallest weight-updating loop. Three IMOAnswerBench problems
run in order by `run.py`, each driving six scored rollouts through Reef with a
verifiable binary reward, and every scored rollout is one training step.

[SAO on CEO-Bench](sao/examples/ceobench/README.md) runs
[CEO-Bench](https://ceobench.com), a 500-day simulated startup, as one Harbor
task. The harness is the benchmark's own bash agent, run from the host
with its prompt, tools, and tool executor taken from the pinned checkout in
the task image and its model calls served by Reef; the two simulator roles
stay outside Reef, the verifier scores the run from its `world.nmdb`, and
each finished week's change in company value is reported against the
week's decision turns while the rollout runs. It demonstrates how to adopt
a benchmark's agent as a Reef harness and how to shape an online,
per-period reward for one long rollout.

[GEPA](gepa/examples/aime/README.md) rebuilds reflective prompt evolution as a
method on the same mechanism: each step is one GEPA iteration - Pareto
sample a parent from the method's own archive, reflect on one component with a
stronger model over the parent's run of the minibatch (the recorded traffic
when the parent is the served tree, new rollouts on the same tasks for any
other parent), and accept the child only if it beats its parent on the
minibatch - and the `compare` policy
with `statistic: mean` publishes only on a strict mean improvement over the
validation runs that both trees scored. Nothing in it
imports the upstream package. Its AIME example is the validation: the driver
embeds the Reef server, runs the quickstart's 45 training problems through it
three at a time, and seals the two 150-problem test passes against the retained
official record (26.67% to 38.67% on AIME 2025, seed 0); the method's own seed-0
run reflected from the same parents on the same problems and reached 46.67%, and
its seed-1 run gained the official 12 points.

[Meta-Harness](meta_harness/README.md) searches complete harness trees
using all retained candidates and their scores on fixed evaluation tasks. A
training request starts each step. Its population is the scenario's history
of candidates, scores and run records, and the `compare` policy with
`statistic: mean` publishes a strict mean-score improvement. See the
[Terminal-Bench example](meta_harness/examples/terminal_bench/README.md),
[results](meta_harness/RESULTS.md), and selected harness.

## Online learning from usage

Sessions with a user, where the interaction itself is the signal, so the
recipe reads it out of the traffic it already serves.

| Recipe | Evolves | Code | Docs | Example |
|---|---|---|---|---|
| OpenClaw-RL | model weights | [`recipes/openclawrl/`](openclawrl/) | [OpenClaw-RL](openclawrl/README.md) | [OpenClaw-RL on the GSM8K homework stream](openclawrl/examples/openclawrl/README.md) |
| ACE | harness rules: a playbook of lessons | [`recipes/ace/`](ace/) | [ACE](ace/README.md) | [online example](ace/examples/): `serve.yaml` and `recipe.yaml` |
| ReasoningBank | harness skills: memory items | [`recipes/reasoning_bank/`](reasoning_bank/) | [ReasoningBank](reasoning_bank/README.md) | [online example](reasoning_bank/examples/): `serve.yaml` and `recipe.yaml` |

[OpenClaw-RL](openclawrl/examples/openclawrl/README.md) runs the paper's
personal-agent experiment as a reef-eval task stream: a simulated student brings
72 GSM8K homework problems to a Hermes agent whose model calls go through
reef, and the metric is the number of sessions before the agent's answers
match the student's taste. The method (session correlation, PRM judging, the
hint-conditioned teacher) is the `openclawrl` cookbook package, so the example
contains only the harness side.

[ACE](ace/README.md) and [ReasoningBank](reasoning_bank/README.md) learn from
traffic without ground truth and run no evaluation rollout (`policy: none`).
ACE grows a playbook of lessons in `rules.md` from a reflector and a curator
model; ReasoningBank distills strategies and lessons from judged runs into one
Agent Skill per memory item, which the harness's skill list retrieves.

## Basic

[Basic](basic/) is the smallest complete loop around a scenario that mounts
no recipe: Reef records its traffic and trains nothing. Its two deployment
files are where a deployment starts before it picks a method, and what the
quickstart serves:

- `external-provider.yaml` — no GPU, no local model: one Reef process
  proxying to an HTTP provider (`reef serve -c recipes/basic/external-provider.yaml`).
- `local-sglang.yaml` — local inference: an SGLang server plus Reef, no
  training.

Each is complete and runnable: a `reef:` section (translated into the
frozen `ServiceSettings` by
[`reef/config/parsing.py`](../reef/config/parsing.py)) plus
component sections such as `inference:`, with `${VAR}` environment
interpolation. `reef serve` derives the processes from the components and
starts them in dependency order. Copy one and adapt it;
`reef serve -c <stack> --<section.field> <value>` overrides the matching YAML setting,
for example `--inference.model-path /models/demo` or `--reef.port 9000`. A
deployment file holds no recipe: a scenario that mounts none runs the
record-only `recipe`, the base contract in
[`reef/recipe/base.py`](../reef/recipe/base.py). A method's example lives with
that method as a deployment file and a recipe file
(`recipes/<method>/examples/<example>/serve.yaml` and `recipe.yaml`; the
smallest weight-training one is
[`recipes/sao/examples/imo_answerbench/`](sao/examples/imo_answerbench/)).
Start the deployment with `reef serve -c serve.yaml`, then mount the recipe on
a scenario with `reef scenario mount <scenario> recipe.yaml`.
Two contracts hold the set honest:
[`test_training_server.py`](../tests/api/test_training_server.py)
boots the Reef server from every cookbook stack, and
[`docs/site/scripts/check-doc-contracts.mjs`](../docs/site/scripts/check-doc-contracts.mjs)
derives the documented port and health route from `local-sglang.yaml`.

Around those stacks, the loop on the Harbor task standard: a
[Harbor](https://github.com/laude-institute/harbor) task (`harbor/`), a
Harbor agent harness that records its model call through Reef and reports
the verifier reward back at trial end (`harness/`), the loop written out
(`run.py` — [reef-eval](https://github.com/Human-Agent-Society/reef-eval)'s
`Lab.run`, one rollout), and a launcher (`run.sh`) that starts Reef from
`external-provider.yaml` with local overrides and runs it.

## Beta recipes

[CORAL TTT](beta/coral/README.md) and its
[`coral_demo`](beta/coral/examples/coral_demo/) example are beta. They live
under `recipes/beta/coral/` until complete, reproducible learning results are
published. Integration and smoke tests validate the wiring but do not
establish learning performance. See the recipe's
[validation instructions](beta/coral/README.md#run-the-example).

[CORAL TTT](beta/coral/README.md) runs a
[CORAL](https://github.com/Human-Agent-Society/CORAL) discovery task — parallel
coding agents in git worktrees, graded attempts on one problem — with every
agent call served and attributed through Reef. CORAL's gateway traffic carries
Reef receipts into an append-only call journal; a watcher reports each
finalized attempt exactly once with its exact inference references, and
sibling attempts of one parent commit train as one grouped relative-reward
step (reusing the TTT-Discover algorithm). Its example is a
real CORAL task driven by CORAL's own runtime, plus a no-GPU smoke lane that
runs the whole loop against the production Reef server with a canned model.

[SPADE](beta/spade/README.md) (self play in adaptive synthetic executable
environments, [arXiv:2608.19197](https://arxiv.org/abs/2608.19197)) is beta
under `recipes/beta/spade/`: one policy plays an Environment Designer that
writes executable environments and a Reasoning Agent that learns in them.
Reef knows one task format, Harbor, and the Designer writes it directly: an
instruction, a container, a verifier and a reference solution, a task any
Harbor agent can run. SPADE is a task generator. The recipe file selects it as
the generator of the generated-task stage (`recipe.samples.generator`), and the
built-in generated-task recipe runs the tasks and trains on them. Writing, checking and running tasks is Reef's
(`reef.samples.generator`, the generator `reef serve` starts beside the
Reef server). The package holds the method: the Designer's adversarial
experience section, the hint arm each task asks for, and the hint based regret
reported against the Designer's receipt. The Designer's own training follows.

[AutoEnvScaling](beta/autoenvscaling/README.md) (preprint forthcoming) is beta
under `recipes/beta/autoenvscaling/`. It is a task generator: a coding agent
rebuilds recorded coding-agent sessions as Harbor tasks. The agent, pi in an
E2B sandbox, writes one task in its workspace from one session and the
repository the session changed. It runs the task's oracle and nop check itself
through the generator, and revises until the check passes. A model call
reviews each task's tests and refuses a task whose tests check what its
instruction does not state. A pass-rate band marks the tasks the Reasoning Agent
can reach. The recipe file selects it as the generator of the generated-task
stage (`recipe.samples.generator`), and the built-in generated-task recipe runs
the tasks and trains on them. With `designer: prompt`, the generator's
one-reply prompt Designer rebuilds the same sessions as the baseline.

[Continual environments](beta/continual_envs/README.md) are beta under
`recipes/beta/continual_envs/`. A task generator sends the failed sessions of
each window of live traffic to a generation service. The service mines
environments from them, builds and reviews Harbor tasks, and keeps what its
reviews learn about building tasks. The built-in generated-task recipe trains
the policy on the tasks, and the next window is the traffic of the trained
policy. A round starts only when a whole window of sessions waits
(`min_source_records_per_round`).

[Reefine](beta/reefine/README.md) is beta under `recipes/beta/reefine/`. It
turns a plain-language request into a harness update: skills, rules, agent
commands, or pi extensions. The served model, or a pi coding agent where the
host can isolate it, proposes the change. The evaluation checks only that the
changed harness still works on a health task, and code extensions wait for a
promote before they are served. Reefine does not ship with `reef-infra`; start
it from a checkout with
`reef serve -c recipes/beta/reefine/examples/configs/serve.yaml`, then mount
`recipes/beta/reefine/examples/configs/recipe.yaml` on a scenario with
`reef scenario mount`. Its
[example](beta/reefine/examples/README.md) records a bug-fix flow, a research
loop, and which requests passed the checks.
