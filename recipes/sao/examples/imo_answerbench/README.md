# SAO on IMOAnswerBench

This example trains a model with the [`sao` algorithm](../../README.md) on IMOAnswerBench problems. Each prompt gets
one scored rollout, and each scored rollout trains at once. The page gives a two-GPU smoke run, the paper-scale
configurations, and a completed comparison with GRPO(+DIS).

- **You will:** solve three IMOAnswerBench problems in order with Qwen2.5-1.5B-Instruct. Each problem is served by
  the weights that the previous problem trained.
- **You need:** the [Reef GPU image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training), two
  GPUs, and Docker.

## Setup (once)

In a shell of the GPU image, which the command below starts at the root of the checkout, go to this example's directory.
Run every command of this page there:

```bash
cd recipes/sao/examples/imo_answerbench
pip install -e .
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
```

Harbor runs the verifier of each task, and Reef runs each round of the recipe, in containers of the host's Docker. So
start the image's shell with the command of
[Run recipe rounds from the image](../../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image).
It mounts the Docker socket, and the checkout at its host path. That page also says what to do when
`docker compose version` fails in the shell.

> **Warning:** The Docker socket gives every process of the shell full control of the host's Docker. Run nothing in it
> that you do not trust.

## Run

```bash
./run.sh
```

`run.sh` does these steps:

1. It makes a random token in `work/token`, starts `reef serve -c serve.yaml`, with its state under `./work`, and waits
   for `/healthz`. It stops waiting if Reef exits.
2. It starts the [recipe directory](../../recipe/recipe.yml) with `reef recipe run` on the drivers' scenario,
   `sao-smoke`, with [`config.json`](config.json).
3. It runs `run.py`. For each task in order, reef-eval's `Lab.run` runs one rollout: the agent makes six rollouts
   and reports each one when it has a score. Then Harbor's verifier scores the last completion.

For each task, `run.py` prints `[N] imo-K: reward ...` and then `trained: N/M steps served`. Each rollout is one job.
The round after the job proposes its version, which then serves. `run.py` waits until the versions of the task's
rollouts served, so the next task gets the newest weights. It stops with an error when a job fails or the recipe run
ends.

A rollout whose reply reaches the 2048-token limit does not train. It makes no job, and `run.py` does not wait for it.
`M` counts the rollouts that train since the start.

Exiting or interrupting the script also stops its Reef process.

A second `./run.sh` goes on with the scenario, the versions and the recipe run in `./work`. It refuses another
config, and a run of another version of the recipe directory, such as one from before an update of the checkout.
To start anew, move `./work` away.

> **Limit:** Rollouts that the start before reported, and that did not train before it stopped, train first in the next
> start. The drivers count the versions of the whole scenario, so they count the versions of those rollouts too. After a
> stop in the middle of training, `run.py` may start a task before all rollouts of the task before it trained.
> `stream.py` may start rollouts earlier than its limit allows, and may end before its last batches trained.

Ray, Slime, Megatron, and SGLang take minutes to start. If startup fails, read `work/reef.log`. Set the startup
limits with `training.ready-timeout` and `reef.ready-timeout` in `serve.yaml`. On the first start, Reef loads the
Hugging Face weights directly and writes the Megatron checkpoint that later starts load.

Nothing has to be exported. The service URL, scenario, rollout count, and generation window are constants in
`harness/agent.py`, and match the settings of the stack. The task list is `TASKS` in `run.py`.

Reef listens on every address of the host, so that the rounds' containers reach it. They use
`http://172.17.0.1:8900`, the bridge of Docker on Linux. When your bridge has another address, export
`SAO_RECIPE_API_URL`. The random token protects the port; your firewall must let the containers through.

> **Note:** The run trains with a batch of one rollout. This is a smoke test of the loop, not the paper's
> setup. Read [Batch size is not group size](#batch-size-is-not-group-size) before you read its numbers.

### The GPUs

`serve.yaml` describes a two-GPU stack:

- One GPU holds the Megatron actor and the critic, which shares the actor's GPU.
- One GPU holds the SGLang engine, which serves `Qwen2.5-1.5B-Instruct`.

Training and serving never share a GPU. `reef serve` starts the training and the inference component on one Ray
cluster, and starts and stops that Ray runtime: you need no `ray start` and no fixed Ray port.

`run.sh` sets the GPU pool to
`CUDA_VISIBLE_DEVICES=0,1` by default; set it at launch to use other GPUs. To use an existing cluster, set
`RAY_ADDRESS`. Then the cluster's node configuration controls GPU visibility, and Reef leaves the cluster running
on exit.

### Change the settings

`training.options` in `serve.yaml` holds the model, GPU and parallelism settings of Slime. The training hyperparameters,
such as `lr` and `global-batch-size`, belong to each job: they are in `config.json`. `run.sh` passes the config beside
its deployment file, such as `config-30b.json` for `serve-30b.yaml`; `SAO_CONFIG_JSON` names another file. When
`SAO_BATCH` is set, `run_config.py` writes it to `job_samples`, `global-batch-size` and `rollout-batch-size` of the
config that `run.sh` passes, `work/config.json`.

Command-line overrides of `reef serve` use the paths of `serve.yaml`, for example
`--training.options.seq-length 8192`. They do not change a training hyperparameter: `reef serve` refuses it in
`training.options`.

For a larger model, set `SAO_MODEL_PATH`, and change `rollout-max-response-len` in `config.json` and the GPU counts, the
parallelism flags and `seq-length` in `serve.yaml`. The objective flags are the paper's values for
reasoning tasks and do not change with model size. `global-batch-size` is the batch size. Set
`rollout-batch-size` and `job_samples` to the same value. Each rollout sample is its own data-parallel unit.

### Read the versions and the metrics

Each scored rollout publishes one `training` entry to the scenario's versions. `activated` says whether it served:

```bash
curl -s -H "Authorization: Bearer $(cat work/token)" \
    http://127.0.0.1:8900/reef/scenarios/sao-smoke/artifacts
```

The training reports these metrics:

- `pg_clipfrac`: the fraction of tokens that the DIS mask removed.
- `critic/explained_variance`: meaningful only with more than one sample per step.
- `grad_norm` of the actor and of the critic.
- The asynchrony metrics `sao/producing_artifacts`, `sao/queue_age_s_*`, and `sao/effective_token_rate`.

To keep them for each committed step, set `observability.wandb.enabled: true` in `serve.yaml` and export
`WANDB_API_KEY`. `observability.wandb.directory` is where the run files go.

## How it works

### The harness

`HarborAgent` gets one problem per Harbor trial as its `instruction`, looks up the gold answer, and makes six attempts
(`ROLLOUTS`). Each attempt is one chat request at `temperature=1.0, top_p=1.0` with a 2048-token generation window.

The agent extracts the last `\boxed{}` of the completion and compares it with the gold answer. The reward is 1.0 for a
correct answer and 0.0 otherwise.

The comparison uses the strict rule of the Harbor verifier: an exact match after whitespace and `$` are removed, or
a numeric evaluation of simple LaTeX (fractions, roots, π) within a relative tolerance of `1e-6`.

The rule is copied
into `harness/grader.py`, not imported from the task, because the harness installs on its own into reef-eval's
environment. `stream.py` and `evaluate.py` grade with the same module.

The agent writes the last completion to `/workspace/answer.txt`. The Harbor verifier
(`harbor/imo-*/tests/grade.py`) scores it on its own and records the reward of the trial.

### The changes needed for Reef

The rollout loop in `HarborAgent.run` holds the two integration points:

```python
response, agent_record_id = await asyncio.to_thread(self._ask_reef, instruction)
completion = response["choices"][0]["message"]["content"]
predicted = extract_answer(completion)
score = 1.0 if answers_equal(gold, predicted) else 0.0
self._client.report(SCENARIO, {"score": score, "references": [agent_record_id]})
```

1. Send inference through a scenario-scoped Reef endpoint (`inference_with_record`). Keep the returned
   `agent_record_id` as the receipt of the generation.
2. After the local grader computes the reward, report it against that exact receipt. A round of the recipe takes
   the reports of one job, and Slime trains `global-batch-size` of them in one optimizer step. The smoke run sets both
   numbers to 1, so each report is one step.

A third part runs after the trial. Harbor writes `result.json` when the verifier finishes. A watcher thread then
posts the verifier's reward as one more report, which references all six receipts (`harness/report.py`). The report
ID comes from the trial ID, so a repeated post changes nothing.

That report does not train: the recipe takes only a report with one reference. It records the result of the trial
against the same receipts.

The runtime flow is:

```text
reef-eval starts one Harbor trial for the next problem
  -> the agent sends one OpenAI-compatible chat request through Reef
  -> the SGLang backend renders the prompt once and calls /generate
  -> Reef records the provider exchange and the artifact that answered, without tokens
  -> the agent extracts \boxed{} and scores it against the gold answer
  -> the agent reports the score against that rollout's receipt
  -> a round of the recipe registers the scored rollout as one training sample, and starts a job
  -> the training component renders the sample with the model's chat template
  -> the sao training objective hands Slime a batch of one
  -> the critic computes values; skip-observation GAE builds the advantages
  -> Slime runs policy_loss with SAO's per-token DIS primitive, after two critic steps
  -> Megatron performs one optimizer step and saves a checkpoint
  -> the next round of the recipe proposes the new version
  -> Reef loads the checkpoint into SGLang as weight files
  -> the next task is served by the updated weights
```

### The included problems

The three tasks are IMOAnswerBench (`Hwilner/imo-answerbench`) problems `problem_idx` 4, 8, and 12. Under the strict
grader, the untrained model neither always solves nor always fails them, so the rewards carry a signal. Each
`instruction.md` is the problem text and the instruction to put the final answer in `\boxed{}`. No LLM judge is in
the loop.

## Paper fidelity

The integration reproduces:

- single-rollout sampling: one rollout per prompt, with no comparison group and no barrier on the slowest sample, and
  the global batch size of such rollouts per optimizer step (the paper uses 128; this smoke run sets
  `global-batch-size: 1`, see below);
- a value model that shares the actor's GPUs and two critic steps per actor step
  (`--critic-steps-per-actor=2`), trained at the paper's value learning rate of `5e-6` (`--critic-lr=5e-6`) with the
  paper's 10-step value warmup (`--num-critic-only-steps=10`: the first ten optimizer steps fit the zero-initialized
  value head before any policy update);
- value targets from Monte-Carlo returns (λ = 1) and policy advantages from the length-adaptive λ with α = 1.5,
  built by skip-observation GAE in the training backend, so the Reef payload carries no advantages;
- the DIS per-token loss with the reasoning-domain mask bounds 0.3 and 5.0. The ratio is computed against the
  old-policy log-probabilities that the actor computes with the weights at the start of the job, not against the
  engine's log-probabilities: Slime refuses `--use-rollout-logprobs`.

  When no rollout may lag behind the served artifact, the two policies are the same weights. Else, the ratio does not
  measure the gap to the weights that sampled the rollout;
- sampling at `temperature=1.0, top_p=1.0`, a constant policy learning rate of `1e-6`, and no entropy bonus.

### Batch size is not group size

The paper trains with "a batch size of 128, a group size of 1" (§4.1): one rollout per prompt, 128 prompts per
optimizer step. "Single rollout" is a statement about the group, not about the step.

The smoke run sets `global-batch-size: 1`, which is a different estimator: each optimizer step is one
REINFORCE sample with a critic baseline. It is the smallest instance of the paper's loop and a good smoke test. But
it is not the paper's setup:

- At the paper's learning rate, the gradient of one rollout is mostly noise.
- The critic gets one sample per step, so it cannot learn a baseline. The paper's argument for single-rollout
  training rests on the value model doing that job.
- `critic/explained_variance` is `1 - Var(R - V) / Var(R)` over the batch, which is always 0 for one sample.
- The reward of each step is a coin flip.

The smoke config also serves Qwen2.5-1.5B-Instruct with a 2048-token window, trains on the benchmark's own problems,
and starts from the public instruction-tuned checkpoint. For a run whose numbers you will read, use the paper's
batch of 128 (`SAO_BATCH` in the paper-scale configs). The runs in [Results](#results) use the paper's model and
batch shape, and list their remaining differences.

## Run at paper scale

### The streaming protocol

`stream.py` keeps `SAO_IN_FLIGHT` requests open at all times, each on a problem from a training pool. It grades each
completion with the verifier's rule and reports it against its receipt. Held-out problem indices are never served.
`evaluate.py` then scores the base and the trained weights on them, with fresh samples.

- `SAO_BATCH` is the size of an optimizer step and the size of a job, in rollouts. The default is the number of the
  config file: 8 for `serve-30b.yaml`, 128 for `serve-30b-multi.yaml`.
- `run.sh` reads the model from `~/models/Qwen3-30B-A3B-Thinking-2507`. `SAO_MODEL_PATH` names another directory.
- Reef writes the files of each recipe round below `SAO_CKPT_DIR`, and the host's Docker reads them there. So mount
  `SAO_CKPT_DIR` in the image's container at its host path.
- When its budget is spent, `stream.py` waits until each full batch of rollouts that train has a new version that
  served. It does not count a rollout whose reply reached the token limit. A rollout that is too old does not train
  either, so the wait can end with a `TimeoutError` after `SAO_TRAIN_DRAIN_TIMEOUT_S`.
- `stream.py` generates at most `SAO_AHEAD` batches, 3 by default, beyond the one that trains next. Rollouts in flight
  count. When no new version serves for `SAO_STALL_S` seconds, 2700 by default, it goes on by one batch. That must be
  longer than a step takes.
- `stream.py` stops with an error when a job fails, when the recipe run ends, when Reef is gone for a minute, or when
  Reef gives no full answer for 20 minutes. It first waits for the rollouts in flight.
- `serve-30b.yaml` needs two 8-GPU nodes in one Ray cluster. Set `RAY_ADDRESS` to that cluster's head.
- The host-side scripts need `aiohttp`, `datasets` and `matplotlib`. Install them with `pip install -e ".[stream]"`
  from this directory.

```bash
python export_problems.py work/imo_answerbench.jsonl          # problem_idx, problem, gold
export RAY_ADDRESS=<head>:6379 SAO_CKPT_DIR=<checkpoint dir>
SAO_BATCH=8 SAO_SERVE_YAML=serve-30b.yaml SAO_DRIVER=stream.py \
SAO_PROBLEMS=work/imo_answerbench.jsonl SAO_HOLDOUT=0,1,7,... SAO_POOL=2,5,... \
SAO_IN_FLIGHT=8 SAO_BUDGET=320 ./run.sh
python evaluate.py --problems work/imo_answerbench.jsonl --indices 0,1,7,... --runs 8 \
    --url http://127.0.0.1:30001/v1/chat/completions --label sao --out work/eval-sao.jsonl
python plot_stream.py results/curve.png --records work/records/stream.jsonl \
    --eval base=work/eval-base.jsonl sao=work/eval-sao.jsonl --batch 8
```

### The batch-128 runs

The batch-128 SAO runs in Results use `serve-30b-multi.yaml` on an existing Ray cluster (`RAY_ADDRESS`):

- `SAO_TRAIN_NODES` 8-GPU nodes hold the actor: tensor parallel 8 in each node, data parallel across the nodes, and
  the critic on the actor GPUs.
- `SAO_ROLLOUT_GPUS` GPUs on other nodes hold the engines, tensor parallel 4 each.
- The runs kept `SAO_CKPT_DIR` on shared storage with the retention cap of the stack file, so Reef's service reads
  the exports that the training nodes write.
- The problems JSONL has the columns that `export_problems.py` writes, here filled from the DeepMath pools of
  Results.

```bash
export RAY_ADDRESS=<head>:6379 SAO_TRAIN_NODES=4 SAO_ROLLOUT_GPUS=<engine GPUs> SAO_CKPT_DIR=<shared dir>
SAO_BATCH=128 SAO_IN_FLIGHT=256 SAO_SERVE_YAML=serve-30b-multi.yaml SAO_DRIVER=stream.py \
SAO_PROBLEMS=work/deepmath.jsonl SAO_BUDGET=12800 ./run.sh
```

The GRPO(+DIS) control is not part of this example. It ran the same topology with a loss family that keeps the DIS
primitive and takes Slime's group-relative advantages without a critic: 16 prompts of 8 rollouts per step, with the
group of each prompt reported together. The Results tables record its configuration and numbers.

## Results

In this setting, with no tools, the public checkpoint, the DeepMath pool, and 128 rollouts per step, SAO trained
stably. At step 80 it was 5 to 13 points above GRPO(+DIS) on the three held-out sets, and by step 140 GRPO(+DIS) had
fallen to 9.6% AIME, 5.4% HMMT and 9.9% IMO-AnswerBench, because it shortened its answers until held-out accuracy
collapsed.

Against the untrained model, SAO gained 2 to 4 points on AIME and IMO and was flat on HMMT, within the per-checkpoint
intervals. The paper’s absolute numbers, obtained with a Python tool, an SFT initialisation, and about 1,000 steps, are
not reachable here; the Limitations subsection explains why.

### Setup and evaluation

We started from the public Qwen3-30B-A3B-Thinking-2507 checkpoint, without additional SFT. Training and evaluation used plain chain of thought, no tools, and a final answer in `\boxed{}`.

The main training set, called the mid-pass pool, contains 1,107 DeepMath-103K problems with difficulty ≥ 7 and integer
answers. Selection used estimated base pass rates in [0.125, 0.75], from at least three earlier samples per problem at
a 24k window.

That estimate averaged 0.51. At the 32k training window, we measured about 0.70 at step 0 because the earlier estimate
counted truncations as failures.

Both objectives used the paper’s settings where applicable:

| Setting | Configuration |
|---|---|
| DIS mask | 0.3 / 5.0 against the engine’s rollout log-probabilities |
| Policy learning rate | Constant 1e-6 |
| SAO critic | Learning rate 5e-6; two critic updates per actor update; 10 critic-only warmup steps |
| Value estimation | Monte-Carlo targets; length-adaptive lambda with alpha 1.5 |
| Regularization and sampling | No entropy bonus or KL term; temperature 1.0; top-p 1.0; dropout off, with the earlier bug fixed upstream |
| Batch size | 128 rollouts per optimizer step |
| SAO collection | One rollout per prompt, group size 1; 256 rollouts in flight; maximum artifact lag 4 |
| GRPO(+DIS) control | 16 prompts × 8 rollouts; group-relative advantages; one training step per 16 complete groups |
| Training window | 32,768 generated tokens; `seq-length` 36,864 |
| Topology | Actor tensor-parallel 8 with `SAO_TRAIN_NODES=4`; critic on the actor GPUs; serving engines tensor-parallel 4 |
| Driver and step time | `stream.py`; about 10 minutes per SAO step and 3 minutes per GRPO step |

Held-out accuracy measures strict boxed-answer equivalence, without an LLM judge. Evaluation used a 128k generation
window, temperature 1.0, and top-p 1.0. AIME 2025 and HMMT February 2025 each contain 30 problems evaluated with eight
samples per problem.

IMO-AnswerBench contains 400 problems evaluated with two samples each. We kept SAO checkpoints every 20 optimizer steps
and GRPO(+DIS) checkpoints at steps 40 and 80.

### Observed held-out results

All accuracies below are percentages.

| Run | Optimizer step | AIME 2025 | HMMT February 2025 | IMO-AnswerBench |
|---|---:|---:|---:|---:|
| Base | 0 | 80.4 | 66.7 | 48.6 |
| SAO, seed 0 | 20 | 82.9 | 67.5 | 51.4 |
| SAO, seed 0 | 40 | 83.3 | 67.1 | 50.1 |
| SAO, seed 0 | 60 | 84.2 | 62.5 | 52.1 |
| SAO, seed 0 | 80 | 83.8 | 62.9 | 51.9 |
| SAO, seed 0 | 99 | 82.5 | 68.3 | 49.4 |
| SAO, seed 0 continuation | 119 | 82.1 | 67.9 | 50.1 |
| SAO, seed 0 continuation | 139 | 80.0 | 66.3 | 50.3 |
| SAO, seed 1 | 20 | 81.2 | 67.1 | 50.5 |
| SAO, seed 1 | 40 | 82.5 | 68.3 | 50.9 |
| SAO, seed 1 | 60 | 82.5 | 65.8 | 50.0 |
| GRPO(+DIS), first run | 40 | 84.6 | 66.3 | 50.9 |
| GRPO(+DIS), first run | 80 | 70.8 | 52.9 | 44.1 |
| GRPO(+DIS), rerun | 20 | 83.3 | 69.2 | 50.1 |
| GRPO(+DIS), rerun | 40 | 82.5 | 66.3 | 51.6 |
| GRPO(+DIS), rerun | 60 | 78.8 | 62.5 | 49.2 |
| GRPO(+DIS), rerun | 80 | 74.2 | 55.0 | 46.5 |
| GRPO(+DIS), rerun | 100 | 45.8 | 26.7 | 28.5 |
| GRPO(+DIS), rerun | 120 | 24.6 | 13.8 | 20.0 |
| GRPO(+DIS), rerun | 140 | 9.6 | 5.4 | 9.9 |
| Pooled, eight SAO checkpoints (both seeds, steps 20 to 99) | | 82.9 | 66.2 | 50.8 |

SAO seed 0 and the first GRPO(+DIS) run each completed 99 steps before failing during step-100 artifact publication;
with publication disabled, the GRPO(+DIS) rerun (same pool, same seed and prompt order) ran 144 steps and was stopped,
with checkpoints every 20 steps.

We continued from seed 0’s saved step-99 weights with a fresh critic and optimizer, including 10 critic-only warmup
steps. The continuation uses a +99 plotting offset. Seed 1 ended at step 61. Seeds differ only in prompt order, with
the same order for a given seed value.

Several SAO checkpoints gained 2 to 4 points over base on AIME and IMO. HMMT fluctuated around base, including below-base checkpoints. The pooled scores suggest the same overall pattern, but checkpoints are correlated and are not independent measurements.

After the restart with a fresh critic and optimizer, the continuation drifted, with training reward falling from 0.83 to about 0.80 and response length and truncation rising over its 47 steps; its held-out points at steps 119 and 139 sit near the base rate, and we stopped it without reading it as a result for or against SAO.

GRPO(+DIS) matches SAO through step 40 in both of its runs (the two runs agree within about 4 points at their shared
steps 40 and 80), then falls below SAO on all three sets by step 80: 5 to 13 points below, depending on the run and the
set.

The rerun reaches 9.6 / 5.4 / 9.9 by step 140, between a tenth and a fifth of the base rate, with its mean response
length under 1k tokens. Its training reward on the pool also falls after step 100, from about 0.90 to between 0.55 and
0.75.

### Training observations and interpretation
Training metrics are per-step means over 128 rollouts, smoothed over four steps. On the mid-pass pool, SAO reward rose from 0.70 at step 0 to 0.83 at step 99. Mean response length stayed between 15k and 18k tokens, and truncation fell from 5% to 2%. Both seeds showed the same pattern over their observed runs.

GRPO(+DIS) reward increased from 0.60 to 0.90 by step 90. Over that period, mean response length fell from 19k to 1.3k tokens and truncation reached zero. Its rising training reward therefore accompanied declining held-out accuracy.

Earlier runs used the full 8,745-problem DeepMath difficulty ≥ 7 integer-answer set, called the easy pool. The base solves about 0.87 of this pool. These runs used a 24k training window and an earlier harness revision.

| Easy-pool run | Step | AIME 2025 | HMMT February 2025 | IMO-AnswerBench |
|---|---:|---:|---:|---:|
| SAO | 40 | 84.6 | 68.3 | 48.6 |
| GRPO(+DIS), second run | 40 | 81.2 | 65.0 | 49.2 |
| GRPO(+DIS) | 80 | 44.2 | 27.5 | 31.2 |

On the easy pool, SAO stayed near 12k tokens and reward 0.88. GRPO(+DIS) shortened from 12k to 1k tokens over 100 steps; reward rose from 0.85 to 0.93 before falling.

Our hypothesis is that, on mostly solvable problems without tools or length or KL control, shorter correct answers beat truncated long answers within a group. Group-relative advantages may then reward brevity, a pressure we hypothesize the SAO critic baseline does not create. The aggregate measurements do not establish this mechanism. Whether it explains the collapse remains an open question.

![Held-out accuracy and training dynamics against optimizer step](results/2026-09-21-mid-pass-pool/learning_curve.png)

The learning-curve figure in `results/2026-09-21-mid-pass-pool/learning_curve.png` shows held-out accuracy with 95% Wilson intervals, a dotted base line, and its interval shaded grey. The bottom row shows response length, training reward, and truncation against optimizer steps completed when each rollout was scored, using times parsed from the training log. `plot_paper.py` accepts `--evals`, `--records`, `--steps`, and continuation offsets through `--offset`.

### Paper comparison

Table 1 of arXiv 2607.07508 reports the following percentages, using a 128k window and means over 16 evaluation runs. Its trained SAO and GRPO results include Python during reasoning and evaluation.

| Paper model or objective | Python | AIME 2025 | BeyondAIME | HMMT November 2025 | IMO-AnswerBench |
|---|---|---:|---:|---:|---:|
| SAO | Yes | 97.3 | 74.8 | 88.3 | 74.0 |
| GRPO(+DIS) | Yes | 93.5 | 70.8 | 84.0 | 70.0 |
| SAO with DIS only | Yes | 94.2 | 71.5 | 86.7 | 71.3 |
| Base Qwen3-30B-A3B | No | 85.0 | 63.0 | 76.7 | 55.3 |
| SFT initialization | No | 14.6 | 46.8 | 17.3 | 42.0 |
| SFT initialization | Yes | 80.4 | 53.3 | 75.2 | 53.3 |

### Limitations

We used no Python tool in training or evaluation. For the paper’s SFT model, Python raises AIME from 14.6% to 80.4% and IMO from 42.0% to 53.3%. Our chain-of-thought results, roughly 83% and 51%, remain far below its SAO scores of 97.3% and 74.0%. We do not claim to approach those scores.

Our public Thinking checkpoint is already RL-trained. The paper initializes Qwen3-30B-A3B from tool-integrated-reasoning SFT on unpublished GPT-OSS-120B traces. We have less headroom and a different starting point.

Our DeepMath subsets are smaller and different from the paper’s unpublished training corpus. The base already solves about 0.70 of the mid-pass pool and 0.87 of the easy pool.

Our budget is about 130 optimizer steps versus about 1,000 steps of 128 rollouts in the paper. Its SAO and GRPO(+DIS) separate only after about 400 steps, beyond our runs.

Our training window is 32,768 tokens versus 128k. Evaluation uses eight samples per AIME/HMMT problem and two per IMO problem, versus 16 in the paper, and HMMT February rather than November 2025. Per-checkpoint 95% intervals are about ±5 points on AIME/HMMT and ±3.4 on IMO. No single checkpoint separates SAO from base.

We ran two SAO seeds and two GRPO(+DIS) runs of one seed on the mid-pass pool. The seed-0 continuation after step 99 resets both critic and optimizer.

The GRPO(+DIS) collapse belongs to this setting; the proposed mechanism remains a hypothesis. The paper’s GRPO(+DIS) stays stable and finishes four IMO points behind SAO. Its vanilla GRPO collapses around step 160.

Three of four runs ended in engine watchdog kills. Two followed publication pauses exceeding the SGLang scheduler's
300-second watchdog; seed 1 failed after a weight update at step 61, with cause unresolved. Checkpoints use shared
storage with a retention cap.

`serve-30b-multi.yaml` now sets `save-interval` and `critic-save-interval` very large. The component does not read
`save-interval`: it saves and publishes the actor after every job. The large `critic-save-interval` keeps the critic
from saving. The weight-update path in this configuration has not been hardened.

Both 30B configurations keep `no-save-optim`. Each job's driver then rebuilds the fp32 master weights from the saved bf16 weights and starts Adam again. With one optimizer step per job at lr 1e-6, most actor weights do not change ([#1624](https://github.com/Human-Agent-Society/reef/issues/1624)). These configurations train as intended only when the optimizer state carries from job to job ([#1663](https://github.com/Human-Agent-Society/reef/issues/1663)).

### Attempts that produced no result

**SWE-Bench Verified.** All three arms scored 0.0 on every rollout. The
minimal bash scaffold (at most 12 turns of at most 8192 tokens in a 32k
window) cannot resolve the target astropy instances end to end, and the paper
uses OpenHands with up to 300 turns and 128k context. The results were
omitted as uninformative.

**A TIR SFT init.** Two SFT variants of Qwen3-30B-A3B-Thinking-2507 on
GPT-OSS-120B-generated tool-integrated-reasoning traces were tried: v1 with
3.5k TIR-only samples for 3 epochs, v2 with a 30k mixed corpus (60% TIR, 40%
NuminaMath-CoT) for 2 epochs. On the full 400-problem benchmark, strict
grader, without Python:

| Model | Reef base | SFT v1 (TIR only, 3.5k) | SFT v2 (mixed, 30k) | Paper SFT (with / without Python) |
| --- | ---: | ---: | ---: | ---: |
| Mean over 4 runs | `44.69` | 9.75 | 5.44 | 53.3 / 42.0 |

Both variants lost the base model's reasoning without recovering the paper's
SFT number. The paper's data curation, filtering, and mixing are unpublished,
so matching that number was not pursued further.

## Files

```text
harbor/               three IMOAnswerBench problems as Harbor tasks, run in order by run.py
  imo-4/                problem_idx 4 (gold: 2^{u-2})
  imo-8/                problem_idx 8 (gold: -2023/2024^2)
  imo-12/               problem_idx 12 (gold: 1/2)
    task.toml             metadata, timeouts, resource limits
    instruction.md        the problem text and the \boxed{} instruction
    environment/          the Python image the verifier runs in
    tests/
      test.sh             runs the verifier
      grade.py            extracts \boxed{}, checks it against the gold answer
harness/              agent harness (imports reef_client, not reef)
  __init__.py           lazily exports HarborAgent
  agent.py              HarborAgent: six scored rollouts per problem, one report each
  grader.py             \boxed{} extraction and the strict equivalence rule, shared with stream.py and evaluate.py
  finish.py             which rollouts train: those whose reply ended normally
  report.py             posts Harbor's verifier reward against the trial's receipts
serve.yaml            smoke stack config: Reef + Ray + Slime/Megatron + SGLang, critic on the actor GPU
serve-30b.yaml        Qwen3-30B-A3B-Thinking-2507 on two 8-GPU nodes (one trains, one serves), fed by stream.py
serve-30b-multi.yaml  the same model with data-parallel training nodes and separate serving engines, batch 128
config*.json          the config of the recipe run for each stack config (config.json: batch 1)
run_config.py         writes the config that run.sh passes, with SAO_BATCH
training_state.py     counts the trained versions that served; run.py and stream.py wait on it
run.py                the loop, written out: solve, verify, report, task by task
run.sh                starts the Reef training stack and the recipe run, then runs run.py or SAO_DRIVER
stream.py             the paper-shaped streaming driver: one rollout per prompt, many prompts in flight
export_problems.py    writes the problems JSONL that stream.py and evaluate.py read
evaluate.py           held-out evaluation of a served model with the training grader
evaluation_stats.py   accuracy statistics that the plotting scripts share
plot_stream.py        training reward and held-out accuracy of one streaming run
plot_paper.py         held-out accuracy and training dynamics against optimizer step (the Results figure)
pyproject.toml        makes the harness importable
results/              held-out accuracy and training curves of the batch-128 comparison
```
