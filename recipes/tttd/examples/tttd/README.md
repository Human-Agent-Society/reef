# TTT-Discover on Reef

This example runs [Learning to Discover at Test Time](https://arxiv.org/abs/2601.16175) on Reef with the
[TTT-Discover recipe](../../README.md). A PUCT search makes many programs for one problem. Reef trains the model on
their scores after each search step, and the next step samples from the new weights. The page also gives the
paper fidelity and the reproduction results.

- **You will:** run one search and training step of Erdős minimum overlap on the paper grid: 8 groups of 64 rollouts
  with Qwen3-8B, thinking on, then one LoRA update.
- **You need:** four GPUs (two train, two serve) with the [Reef GPU
  image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the [command for recipe rounds](../../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image), Docker, and at
  least 256 GiB of host memory. Or a Tinker account instead of the GPUs.

## Setup (once)

From the root of the Reef checkout:

```bash
git submodule update --init third_party/reef-client
pip install -e ./third_party/reef-client
pip install -e recipes/tttd/examples/tttd
```

## Run

```bash
cd recipes/tttd/examples/tttd
./run.sh
```

The other commands of this page run from this directory too.

`run.sh` starts Reef. After Reef answers, it runs the recipe directory `recipes/tttd/recipe` on the task's scenario,
`tttd-<task>`, with `config.json` ([`start_recipe.py`](../start_recipe.py) does what `reef recipe run` does). It then
runs `run.py`, which prints `rollout reward: ...` when the weights of the step serve. You do not need to export any
variable first.

- **GPUs.** `run.sh` sets the local GPU pool to `CUDA_VISIBLE_DEVICES=0,1,2,3` by default; set it at launch to use
  other GPUs. `training.config.num_gpus` sets the actor's GPUs and `inference.num-gpus` the engines'. Training and
  serving never share a GPU.
- **Ray.** Reef starts and stops the Ray runtime: you need no `ray start` and no fixed Ray port. To use an existing
  cluster, set `RAY_ADDRESS`. Its nodes then control GPU visibility, and Reef leaves it running on exit.
- **Docker.** Each round of the recipe runs in a container on this host. The container calls Reef at the host's IP, so
  Reef listens on every address of the host, with a random token that `run.sh` keeps in `work/<task>/token`. Run the
  example on a network that you trust.
- **Memory.** With less than 256 GiB of host memory for the 8 × 64 grid, reduce the evaluator concurrency, or the
  run can stall or stop.

### Another problem, more steps, or a smaller grid

`harbor/circle_packing_26` and `harbor/circle_packing_32` are bundled as well. `TTTD_TASK` selects one:

```bash
TTTD_TASK=circle_packing_26 ./run.sh
```

`run.sh` gives each task its own scenario and `work/<task>/` state directory, and sizes the memory limits for it. The
packing tasks need a longer context (`32768`) on the same GPUs, so they get a smaller token budget per GPU.

The run trains one step. For more, set the same number in two places: `training.config.steps` in `serve.yaml`, which the
harness reads, and `num-rollout` under `job_parameters.options` in `config.json`. A run keeps the config that it started
with, so change `config.json` before the first start, or [start again](#restart-and-resume) with fresh state. The
harness stops before its first model call when the two numbers differ.

The step grid has one source: `groups_per_step` and `rollouts_per_group` in `config.json`.
`harness/config.py` reads them, so the harness sends exactly the coordinates that the recipe waits for. Under `job_parameters.options` of the same file, Slime's
`rollout-batch-size` must equal the groups, `n-samples-per-prompt` the rollouts per group, and `global-batch-size`
their product. The harness stops before its first model call when `global-batch-size` is another number, and when the
recipe does not accept the grid.

A one-step plumbing smoke sets the grid to 2 x 3, and `enable_thinking: false` in the stack's `training.config`, so
that a short completion is not spent in the reasoning channel before it writes a program. Give the training
component the same value, so that it renders each rollout as the engine served it:

- on Slime, `apply-chat-template-kwargs: '{"enable_thinking": false}'` in `training.options`;
- on Tinker, `chat-template-kwargs: {enable_thinking: false}` in `training.options`.

> **Note:** The recipe requires at least three rollouts per group. With two rollouts of different scores, the winner's
> advantage can approach one trillion. Three rollouts test the path but do not train well: a step that must mean
> something needs several per group.

### Train on Tinker

`serve-tinker.yaml` runs the same method with Tinker, which trains and samples the model remotely (see the
[Tinker guide](../../../../docs/user-guide/production.rst#train-with-tinker)). It needs Docker, and no GPU, Ray, or
model download on this machine. It keeps the paper's LoRA, Adam, KL and sampling settings, with the reduced 2 x 3 grid
for one step.

1. Set the variables, with a random token in a file that only you can read. The harness reads `TTTD_STACK`:

   ```bash
   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token) TTTD_STACK=serve-tinker.yaml
   export TINKER_API_KEY="..." TTTD_STATE_DIR="$PWD/work/tinker"    # an absolute path
   ```

2. Start Reef. The two flags are for Linux: with Docker Desktop, leave them out.

   ```bash
   python -m reef serve -c serve-tinker.yaml --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
   ```

3. In a second terminal, set the same variables again, and start the recipe directory:

   ```bash
   python ../start_recipe.py tttd-erdos-min-overlap --model Qwen/Qwen3-8B --config config-tinker.json
   ```

4. Run `python run.py`.

`serve-tinker.yaml` gives the rounds' containers the address `http://host.docker.internal:8900`, a name that only
Docker Desktop knows. On Linux, the flags make Reef listen on every address of the host, and give the containers the
usual address of Docker's bridge. Other machines may then reach Reef, and the token opens every route: keep it secret.

Raise `rollouts_per_group` before you read the update. Tinker's `batch-size` is the rollouts in one
optimizer step. It must not be more than the rollouts of the grid, which the harness checks at its start; equal to the
grid, it trains one step per grid.

### Restart and resume

`work/erdos_min_overlap/` holds this problem's checkpoints, artifacts, scenario records, and PUCT state. A second
problem needs its own directory, so the two cannot mix.

`work/erdos_min_overlap/tttd-search-state.json` records a pending archive right after a search step. It marks the
archive committed only after Reef's durable training transaction advances the scenario and serves a new artifact.

- A restart with the same scenario, task instruction, and sampling settings resumes that paired state. The run of the
  recipe goes on too, with the config that it started with. `start_recipe.py` stops when the config file changed.
- `start_recipe.py` does not start a second run after one that ended, because a new run would train the steps of the
  scenario again. Start with fresh state then.
- A missing or mismatched step fails: PUCT does not restart silently against a later model checkpoint.
- Reef's scenario step is the check. When a correctly restored step serves another artifact (for example, after an
  operator activated one), the controller records that artifact.
- The controller refuses a state file of an older format. Start a fresh scenario. A state directory of an earlier
  version of this example, which mounted a recipe file, does not go on either.

**Start with fresh state.** `run.sh` always uses `work/<task>/`, also when you set `TTTD_STATE_DIR`. To start a problem
again from the base model, stop `run.sh` and move its directory aside:

```bash
export TTTD_TASK=erdos_min_overlap   # the task that you start again
mv "work/$TTTD_TASK" "work/$TTTD_TASK-$(date +%Y%m%d-%H%M%S)"
./run.sh
```

On Tinker, move the same directory aside, which holds the PUCT state, and set a new `TTTD_STATE_DIR` before you start
Reef.

Use a fresh scenario for each discovery problem: TTT-Discover fine-tunes on one test problem; it does not learn a
general task policy.

### Add a problem

Create a sibling under `harbor/` and write a `score.py` with a `grade(artifact)` function. Add the task to the
`TTTD_TASK` cases of `run.sh`, which set its sequence length and token budgets, and select it with `TTTD_TASK`. The
harness scores every generated solution with a POST to the task's judge, so no task-specific imports enter the
shared harness.

## How it works

The code is split so that the Reef integration is visible and can be removed.

### The ordinary harness

`TTTDiscoverHarness` accepts the model call that an ordinary harness already has. Evaluation stays local:

```python
from recipes.tttd.examples.tttd.harness.search import TTTDiscoverHarness

harness = TTTDiscoverHarness(call_model, MyProblem(), "task instruction", model="my-model")
best = harness.run(steps=50)
```

Its single-rollout path is:

```python
response = self.generate(self._request_payload(parent))
return self._evaluate_response(parent, response)
```

The ordinary harness has no report hook, transport protocol, receipt wrapper, or other Reef-shaped abstraction.

### The changes needed for Reef

Use the Reef harness instead:

```python
from reef_client import ReefClient
from recipes.tttd.examples.tttd.harness.agent import ReefTTTDiscoverHarness

harness = ReefTTTDiscoverHarness(
    ReefClient("http://reef-host:8900", token="secret"),
    MyProblem(),
    "task instruction",
    scenario="my-single-discovery-problem",
    artifact_id="artifact:example",  # optional artifact already served by the scenario
    model="reef",
    groups_per_step=8,  # the grid of the recipe's run
    rollouts_per_group=64,
)
best = harness.run(steps=50)
```

`ReefTTTDiscoverHarness` reuses the request construction, evaluation, archive, and PUCT mechanics. Its `_rollout`
method holds the four integration changes in one place:

1. Send inference through a scenario-scoped Reef endpoint. An optional `artifact_id` selects an artifact that the
   scenario already serves. Omit it to use the active artifact.
2. Keep the returned `agent_record_id` as the receipt of the generation.
3. After the evaluator computes a reward, send a Reef report that references that exact receipt.
4. Give the rollout's place in the step's grid as the report's metadata, so that the recipe can train each group as a
   comparison set.

The runtime flow is:

```text
PUCT chooses G parents
  -> harness submits G × R OpenAI-compatible chat requests
  -> Reef's SGLang chat backend renders each prompt once and calls SGLang /generate
  -> Reef records each provider exchange and the adapter that answered, without tokens
  -> sandbox executes each generated program; the official verifier gives rewards
  -> harness reports every reward against its exact inference receipt
  -> a round of the recipe waits for the complete G × R step, removes constant groups and starts the training job
  -> the training component renders each rollout with the model's chat template
  -> Slime prepares adaptive-beta entropic leave-one-out advantages from the reserved job data
  -> Slime applies frozen-base token KL and un-clipped importance sampling
  -> Megatron performs one optimizer step and synchronizes weights to SGLang
  -> valid children update the local PUCT archive
  -> the next round of the recipe serves the job's artifact
  -> the Harbor controller waits for the durable scenario commit and the new served artifact
  -> the post-step PUCT archive is atomically paired with that committed artifact
```

### The included problems

`harbor/erdos_min_overlap/environment/score.py` adapts the [official Erdős minimum-overlap
environment](https://github.com/test-time-training/discover/tree/main/examples/erdos_min_overlap), one of the paper's
mathematics tasks. It keeps the same:

- step-function representation using samples over `[0, 2]`;
- constraints `0 ≤ h[i] ≤ 1` and `sum(h) = n/2`;
- full-correlation calculation of the upper bound `C₅`;
- continuous reward `1 / (1e-8 + C₅)`.

As in the reference implementation, the model writes a Python search program whose `run()` function returns
`(h_values, c5_bound, n_points)`. The program runs in a subprocess with a wall-clock timeout, CPU and thread limits,
network access set by the deployment, and an isolated temporary working directory.

The task prompt, seed construction, program contract, normalization semantics, verifier, continuous reward, and PUCT
search value are ported from
[`test-time-training/discover@6c40e82`](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed).

Acknowledgement: this task is adapted from the MIT-licensed TTT-Discover implementation by Mert Yuksekgonul and
collaborators. [Attribution and license](#attribution-and-license) gives the full terms.

`harbor/circle_packing_26/` and `harbor/circle_packing_32/` adapt the two circle-packing tasks of the same paper.
The model writes `run_packing()`, which returns circle centers, radii, and a reported sum. The judge never trusts the
reported sum:

- it requires the selected number of circles;
- it checks the square boundaries and pairwise non-overlap, and rejects non-finite values;
- it computes the reward directly as `sum(radii)`.

Both task prompts keep the initial TTT-Discover prompt of their task byte for byte.

## Paper fidelity and training ownership

The integration reproduces:

- 8 comparison groups per training step and 64 rollouts per group by default;
  both cardinalities are configurable and the reference setting uses 8 × 64;
- one PUCT-selected initial state shared by each group;
- rank-prior PUCT with maximum-child `Q`, ancestor visit backpropagation, and
  full-lineage diversity blocking;
- the top 2 children per expansion and a top-1000 archive that retains seeds;
- invalid-action reward 0 by default;
- the complete-step barrier and post-barrier removal of constant-reward groups;
- adaptive-beta entropic leave-one-out advantages, using the reference Torch
  float32 bisection procedure;
- frozen-base centered token KL in Slime;
- Tinker's full-batch, token-sum, un-clipped importance-sampling policy loss
  rather than PPO clipping or per-trajectory token averaging;
- Tinker's sampling defaults (`temperature=1`, `top_p=1`, `top_k=-1`)
  explicitly, rather than SGLang's model-specific defaults;
- the reference Adam settings (`lr=4e-5`, betas `0.9/0.95`, `eps=1e-8`,
  zero weight decay, and no gradient clipping);
- raw continuous rewards linked to exact inference receipts;
- Megatron Bridge LoRA with the paper configuration (`rank=32`, `alpha=32`)
  on QKV, attention output, and both MLP projections. The base parameters remain
  frozen in both runtimes. Reef synchronizes the serving-native `lora_A` and
  `lora_B` adapter tensors to SGLang.

The deployment uses Reef's token-native SGLang chat backend. The harness route stays `/v1/chat/completions`; inside
the inference backend, Reef renders the prompt once and calls SGLang `/generate`.

- Serving records no tokens or log-probabilities. The training component renders each rollout with the model's chat
  template.
- The actor computes the old-policy log-probabilities with the weights at the start of the step. The recipe is
  on-policy, so these are the weights that sampled the grid. Slime refuses `--use-rollout-logprobs`.
- Reef routes every request to the scenario's own adapter revision. The harness never selects one, and the backend
  never adds a fallback.
- The recipe names the Slime backend's built-in `tttd` algorithm, whose class names its worker functions in
  `reef.train.slime_backend.objectives.tttd.worker`.

## Earlier Erdős 50-step experiment

We ran a result-level reproduction of the Qwen3-8B Erdős experiment from [Learning to Discover at Test
Time](https://test-time-training.github.io/discover.pdf).

The run used 50 optimizer steps, Qwen3-8B thinking, the two-phase completion policy, a 26,000-token phase-one budget,
the grouped entropic objective, rank-32 LoRA, and the paper's Adam learning rate. It used eight groups of 32 rollouts
on one four-B200 node. The paper's experiment used 64 rollouts per group, so this run used half of its rollout budget.

### Setup

| Setting | Value |
| --- | --- |
| Task | Erdős minimum-overlap program discovery |
| Model | `Qwen/Qwen3-8B`, thinking enabled |
| Runtime | Reef, Slime, Megatron, and SGLang LoRA serving |
| Hardware | `4 × NVIDIA B200`, using TP2 × DP2 |
| Search grid | 8 groups × 32 rollouts |
| Training | 50 steps, LoRA rank and alpha 32, Adam learning rate `4e-5` |
| Sequence policy | 30,000-token window, 26,000-token phase-one budget, and two-phase completion |
| Evaluation | 1,000-second program budget and 1,100-second timeout |
| Checkpointing | One checkpoint per step, retaining the latest checkpoint |

### Results

| Completed steps | Runtime | Best certified C₅ upper bound | Best reward |
| ---: | ---: | ---: | ---: |
| 50/50 | approximately 22.6 hours | `0.380916` | `2.625249` |

Table 2 of the paper reports `0.380932` for TTT-Discover with Qwen3-8B on the
same Erdős task. The verifier minimizes this bound. Search outcomes depend on
sampling, so the two numbers describe separate trajectories with different
rollout counts.

## Formal 8x64 results

The three trajectories used `Qwen/Qwen3-8B` with thinking enabled on two NVIDIA
B200 GPUs. Each search step contained eight groups of 64 rollouts, followed by
one rank-32 LoRA update. Each task has one trajectory, so these results do not
estimate variance across seeds.

### Erdős minimum overlap

| Steps shown | Certified result | TTT-Discover | Target |
| ---: | ---: | ---: | ---: |
| 25 | `0.38094` | `0.38093` | `0.38080` |

The certified result is the `C₅` upper bound, so lower values are better. The
curve uses the first 25 committed archive states.

![Best certified Erdős solution found by iteration](results/formal-8x64-v3-erdos/best_solution_history.png)

[Erdős result details](results/formal-8x64-v3-erdos/README.md)

### Packing 26

| Steps shown | Certified result | TTT-Discover | Target |
| ---: | ---: | ---: | ---: |
| 50 | `2.635983` | `2.635983` | `2.636` |

The certified result is the verified sum of radii, so higher values are better.

![Best certified Packing 26 solution found by iteration](results/formal-8x64-v3-packing/packing26/best_solution_history.png)

[Packing 26 result details](results/formal-8x64-v3-packing/packing26/README.md)

### Packing 32

| Steps shown | Certified result | TTT-Discover | Target |
| ---: | ---: | ---: | ---: |
| 50 | `2.939573` | `2.939572` | `2.940` |

The certified result is the verified sum of radii. It differs from the value
reported by TTT-Discover by less than `8e-7`.

![Best certified Packing 32 solution found by iteration](results/formal-8x64-v3-packing/packing32/best_solution_history.png)

[Packing 32 result details](results/formal-8x64-v3-packing/packing32/README.md)

### Circle-packing configurations and training metrics

The final programs were executed again before their configurations were
plotted. The replay checked the circle count, finite values, square boundaries,
and pairwise non-overlap.

![Verified circle-packing configurations](results/formal-8x64-v3-packing/packing_configurations.png)

W&B recorded 50 committed rows for each packing task. The mean rollout reward reached its maximum at step 18 for
Packing 26 and step 17 for Packing 32. The best archived Packing 26 result was found at iteration 13.

Packing 32 reached `2.9395727712072386` at iteration 18 and its final value at iteration 24. The last change was about
`2.5e-13`. Sampled-policy KL increased from about `0.0006` at step 20 to `0.0491` for Packing 26 and `0.0430` for
Packing 32 at step 50.

![W&B metrics from the two packing runs](results/formal-8x64-v3-packing/wandb_training_metrics.png)

Each `tttd_step_committed` event of a new run includes the archive size and best
reward. These fields were added after the two formal packing runs and are not
present in their stored W&B history.

The [circle-packing overview](results/formal-8x64-v3-packing/README.md) contains
the combined W&B history, verified configurations, generated programs,
milestone summaries, and records of how the results were produced.

## Files

```text
harbor/               self-contained reef-eval/Harbor task definitions
  erdos_min_overlap/
  circle_packing_26/
  circle_packing_32/
    task.toml            metadata, timeouts, resource limits
    instruction.md       exact task prompt shown to the model
    environment/         container, judge service, canonical verifier
    tests/test.sh        asks the judge for the final result, writes reward
harness/              agent harness (PUCT search + Reef adapter)
  search.py             Scorer callable + PUCT archive + search algorithm
  scorer.py             JudgeScorer (HTTP) + ProgramScorer (direct sandbox)
  sandbox.py             isolated subprocess execution for generated programs
  agent.py              ReefTTTDiscoverHarness rollout/report adapter
  run_controller.py     training barrier + paired PUCT resume state
  config.py             reads the grid and the steps, and checks that serve.yaml and config.json agree
  harbor_agent.py       Harbor BaseAgent (imports harbor package)
serve.yaml            Reef + Ray + Slime/Megatron + SGLang stack config
config.json           the step grid and Slime's job options, with which run.sh runs ../../recipe
serve-tinker.yaml     the same method on Tinker's hosted LoRA training, no local GPU
config-tinker.json    its step grid, the reduced one
run.py                one reef-eval rollout owning the complete TTT trajectory
run.sh                starts the reef training stack, then runs run.py
pyproject.toml        makes the harness importable
results/              formal result data, generated programs, and plots
```

## Attribution and license

Parts of this example are adapted from
[`test-time-training/discover@6c40e82`](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed),
including the TTT-Discover search procedure, adaptive-entropic objective, two-phase completion behavior, Erdős
minimum-overlap task, and circle-packing tasks for `n=26` and `n=32`.

<details>
<summary>Upstream MIT license</summary>

> MIT License
>
> Copyright (c) 2025 Mert Yuksekgonul
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

</details>
