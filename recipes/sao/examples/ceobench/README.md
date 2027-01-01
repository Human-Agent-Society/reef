# SAO on CEO-Bench

This example plays [CEO-Bench](https://ceobench.com) ([paper](https://arxiv.org/abs/2606.18543),
[code](https://github.com/zlab-princeton/ceobench-src)) through Reef and trains the model with the
[`sao` algorithm](../../README.md) while it plays. This is test-time training: the policy adapts inside the rollout
that is scored. Compare that rollout's final cash with the same seed played by the untrained model.

CEO-Bench simulates an AI startup for 500 days, from $1M in cash. The agent has 34 tools and a 19-table database. It
sells into a simulated market with hidden preferences, competitor pressure, and delayed consequences. The main metric
is final cash; survival days and bankruptcy are secondary metrics.

- **You will:** play one 500-day rollout with Qwen3.6-27B and train it, one simulated week at a time, while it plays.
- **You need:** Docker with the NVIDIA runtime, `uv`, the `reef` image, six GPUs, and credentials for the two
  simulator roles.
- **Time:** the recorded trained rollout played for 3 h 52 min, and the untrained one for 35 minutes, after the
  stack started.

## Run

Build the `reef` image from the repository root, download the policy model, and give the credentials of the
[simulator roles](#simulator-roles):

```bash
docker build -f docker/Dockerfile.reef -t reef .
cd recipes/sao/examples/ceobench
hf download Qwen/Qwen3.6-27B --local-dir ~/models/Qwen3.6-27B
export ANTHROPIC_API_KEY="<your Anthropic key>"
CEOBENCH_SEED=42 CEOBENCH_DAYS=500 ./run.sh
```

`run.sh` writes a new token to `$RUN_DIR/token` on the first start and reuses it after. Only the launcher user can
read `$RUN_DIR` and the token. `run.sh` then starts the stack with `docker compose up --wait`. It starts the
[recipe directory](../../recipe/recipe.yml) with `reef recipe run` on the rollout's scenario, with
[`config.json`](config.json). It then runs `run.py` in a temporary `uv` environment with `reef-eval[harbor]` and this
harness. The rollout row goes to `work/lab`, and the trial's run directory to the trial's `agent/ceobench/`.

`run.sh` reads these variables:

- `REEF_IMAGE`: the stack image (default `reef`).
- `MODEL_DIR`: the models (default `~/models`).
- `RUN_DIR`: the run's state (default `./work`). The stack mounts it at the same path as on the host.
- `REEF_SERVICE_URL`: the address of Reef for this host and for the containers of the recipe's rounds (default
  `http://<the first address of the host>:28900`).
- `REEF_GPU_0..5`: the six devices of the stack. Four are actor GPUs at TP4, with the critic on the same GPUs. Two
  hold the serving engine.

Reef runs each round of the recipe in a container of the host's Docker. So the stack's image, `reef-ceobench`, adds the
`docker` command to the `reef` image (`stack/Dockerfile`), and the stack mounts the Docker socket.

> **Warning:** The Docker socket gives every process of the stack full control of the host's Docker. Run nothing in the
> stack that you do not trust.

The policy is `Qwen3.6-27B`, trained through Megatron Bridge LoRA. The base stays frozen in the actor and in the SAO
critic. The adapters and the critic's value head train, and the serving engine serves the published adapter.

Turns longer than `CEOBENCH_TRAIN_MAX_TOKENS` (24k tokens) are served and recorded, but do not train. 24k is the largest
step that fits beside the two resident bases; the header of `serve.yaml` gives the budget.

After the rollout, `run.py` waits until no new trained version served for fifteen minutes. This is longer than one step
and the round that proposes its version, so the adapter on disk is the one that the rollout ended with. List the
versions:

```bash
curl -sS -H "Authorization: Bearer $(cat work/token)" \
  http://$(hostname -I | awk '{print $1}'):28900/reef/scenarios/ceobench-sao/artifacts
```

### Run again

The script defaults to `REEF_SCENARIO=ceobench-sao`. Running it again on that scenario continues the same recipe
and adapter, even if you change the seed. To start a replicate from the base model, choose a new scenario name and
keep the evaluation state separate. Scenarios take turns on the training GPUs. Check serving capacity before
running several at once.

### Start the critic warm

The value model does not have to start cold. To reuse an earlier critic:

1. Copy its `checkpoints/megatron-critic/iter_N` and `latest_checkpointed_iteration.txt` into `$RUN_DIR/critic-init`.
2. Uncomment `critic-init: ${RUN_DIR}/critic-init` under `training.options` in `serve.yaml`.

Both the weights and the optimizer load at the first start. The critic then trains alone for two commits before the
actor's first update (`num-critic-only-steps`). When `critic-init` is set, an empty directory fails startup. For a
cold start, leave the option commented out.

### Simulator roles

The two simulator roles are the customers who post on social media and the enterprise buyers. They are LLM calls
inside the engine, outside Reef. Choose one setting:

- **The benchmark's setting** (what `run.sh` uses when the variables below are unset): Haiku 4.5 for social posts and
  Sonnet 4.5 for enterprise customers, through the Anthropic API with `ANTHROPIC_API_KEY`, or through Bedrock with
  `AWS_*` credentials and `SAAS_BENCH_*_LLM_PROVIDER=bedrock`. A result to compare with the paper or the leaderboard
  needs this setting.
- **A local model**: the rollouts in [Results](#results) run both roles on `Qwen3-4B-Instruct-2507`, served by SGLang
  on a spare GPU of the same node, with no paid API:

  ```bash
  docker run -d --name ceobench-sim --network host --gpus '"device=7"' -v ~/models:/root/models reef \
    python -m sglang.launch_server --model-path /root/models/Qwen3-4B-Instruct-2507 \
    --served-model-name Qwen3-4B-Instruct-2507 --host 0.0.0.0 --port 30100 --tp 1 \
    --mem-fraction-static 0.28 --context-length 32768
  export SAAS_BENCH_SOCIAL_POST_LLM_PROVIDER=openai SAAS_BENCH_SOCIAL_POST_LLM_MODEL=Qwen3-4B-Instruct-2507
  export SAAS_BENCH_ENTERPRISE_LLM_PROVIDER=openai SAAS_BENCH_ENTERPRISE_LLM_MODEL=Qwen3-4B-Instruct-2507
  export OPENAI_BASE_URL=http://<host>:30100/v1 OPENAI_API_KEY=local
  ```

- **No model**: set both providers to `none`. The market runs on the engine's template posts, with the same
  satisfaction and virality mechanics, but no generated text.

No credential is in the repository.

## How it works

### The harness

`harness/` is CEO-Bench's own bash agent, played from the host. Its prompt, tools, and tool executor come from the
pinned checkout, and Reef serves every model call, so each call is recorded and attributable. The harness only adds
where the model calls go, when a week is credited, and how long the game waits for the trainer.

- **`agent.py`** is the benchmark's `BashAgent` at the pinned commit. It follows its OpenAI chat-completions path step
  by step:
  - The conversation starts empty. Each time the week advances, it is built again from the system prompt, with the
    workspace's `MEMORY.md` appended.
  - One tool call runs per turn. Further calls in the same response get `[Skipped - only one tool per turn ...]`.
  - The benchmark's feedback texts (for a response without a tool call, or with arguments that are not JSON) and its
    retry rules for API errors stay. Internal programming errors go to Harbor; they are not retried as model failures.
  - The prompt and the tool definitions are not copied into this repository. At the start of a rollout, the harness
    reads them from the pinned checkout in the task image, built by the benchmark's own classes. So they are the
    benchmark's, byte for byte.
- **`tools.py`** is the benchmark's tool executor with `bash`, `read_file`, `write_file`, `edit_file`, `search_files`,
  and `glob_files`. The tools stay in the agent's workspace. They keep the benchmark's shell environment, output
  assembly (`[stderr]`, `[exit code: N]`, and the 30,000-character cut), timeout rules, and file semantics.

  The harness uploads the script into the task container and runs each call through Harbor's `exec` as the unprivileged
  `agent` user. The benchmark sandboxes the shell with `bwrap` where it can; here the container and the user boundary
  are the sandbox.
- **`harbor_agent.py`** plays one Harbor trial. The task starts the rollout's engine session through
  `harbor/environment/engine.py`.

  The agent reads the engine's status, dashboard, and books over its HTTP API. Every model call goes through a
  reef-client proxy on the host's loopback. It accepts only `POST /v1/chat/completions` with the trial's own
  bearer credential. The proxy replaces that credential with the Reef token, adds `x-reef-scenario`, forwards
  the request body unchanged, and keeps each exchange with its `x-reef-agent-record-id` receipt.
- **`report.py`** is the reward. The harness knows the engine's day at every call, so it files each turn under the
  simulated week it was played in.

  It credits each finished week as [Reward shaping](#reward-shaping) says, and posts the decision turns of the week to
  Reef while the rollout runs. The last weeks close with the final cash that the engine reports at the end.

When the rollout ends, the run directory (`world.nmdb`, `config.json`, `logs/`, and `agent_workspace/`) is
downloaded next to the trial's agent logs. There, `turns.jsonl` lists every tool call with its output. The receipts go
into the agent context in call order, with their week, token count, and decision.

Harbor then runs `tests/test.sh` in the same container. It stops the engine if the harness could not, and scores the
run. `score.py` opens the run's `world.nmdb` with the checkout's own `load_session_db` and writes `reward.json`:

- Final cash: the balance that the benchmark's own `get_cash` reads from the books.
- Survival days: the last day that any daily table reached.
- `bankrupt`: final cash below zero.
- `reward`: final cash divided by the starting balance, so 1.0 is break-even. It is used for evaluation only.

### Reward shaping

CEO-Bench advances in weeks. The agent works in one conversation until it calls `next-week`, and then builds the
conversation again from the next dashboard. Once enough later weeks have opened, each decision turn of week N is
reported with the week's credit as its score:

```text
run_rate_N = the engine's MRR at the week's start (the dashboard's listed-price
             estimate when the books cannot be read)
V_N        = cash_N + run_rate_N x 7/30 x min(weeks left after week N, H)
credit_N   = sum over j < K of gamma^j x (V_{N+j+1} - V_{N+j}) / $1,000,000
score_N    = clip(credit_N, +-C) / max(median |credit| so far, F), capped at +-3
```

- `V_N` is the company's value at the week's start: cash plus its monthly recurring revenue over the weeks left, at
  most `H` = 26 of them (`CEOBENCH_VALUE_HORIZON_WEEKS`).
- `credit_N` sums the value changes of the next `K` = 4 weeks (`CEOBENCH_CREDIT_WEEKS`), discounted by `gamma` = 0.8
  (`CEOBENCH_CREDIT_DISCOUNT`). So a week that pays for acquisition gets credit for the subscribers that arrive after
  it. The last weeks close with the engine's final cash.
- `score_N` clips the credit at `C` = 0.05 (`CEOBENCH_SCORE_CLIP`) and divides it by the running median magnitude,
  with a floor of `F` = 0.003 (`CEOBENCH_SCORE_FLOOR`). So one six-figure R&D purchase cannot set the scale for the
  whole rollout.
- Only decision turns are reported: tool calls that change the company (`DECISION_CALLS` in `harness/report.py`).
  Turns that only read are recorded but do not train. Turns over `CEOBENCH_TRAIN_MAX_TOKENS` (24k, the trainer's
  window) and turns whose reply reached its token limit do not train either.

The game is paced to the trainer through `CEOBENCH_PACE_BATCH`, the reports of one training job, 8 (`job_samples` of
`config.json`). Before each model call, the harness reports the weeks whose credit window has closed. Then it waits
until the version of every filled job serves: the round after the job proposes it. So a policy trained on every week
reported so far plays each week.

- A wait longer than `CEOBENCH_PACE_TIMEOUT_S` (20 minutes) is forgiven. The turns of a job that failed do not train
  again.
- `CEOBENCH_REPORTS=0` turns reporting and pacing off, which gives the untrained baseline.

### The patch to CEO-Bench

`harbor/environment/reef.patch` is applied to the pinned checkout when the image builds. It changes the engine only:

- `server_entry.py` reads `SAAS_BENCH_<FIELD>` variables for the provider and model of the simulator roles. Provider
  `none` runs both roles on the engine's template posts. `SAAS_BENCH_SIMULATOR_TIMEOUT_S` limits one simulator
  request (300 s in `run.sh`).
- `customer_llm.py` and `simulation.py` get an OpenAI path for the two social-media calls, which had only Anthropic
  and Bedrock paths. They accept the missing token counts of SGLang's Responses endpoint.

Everything else is the benchmark as published: the default `config.py` difficulty, the bash agent's prompt and
tools, and `temperature=1.0`. The agent's tools run as the unprivileged `agent` user that the image creates
(`CEOBENCH_TOOL_USER`). `CEOBENCH_BASH_TIMEOUT_S` (3600 s in `run.sh`) raises the benchmark's 1200 s limit on one bash
command, which late-game `next-week` calls need.

## Results

Seed 42 and 500 days, which the benchmark rounds down to 71 whole weeks or 497 days, with the simulator roles as above
and one rollout each. Neither number is comparable with the leaderboard, because both simulator roles are a local
`Qwen3-4B-Instruct-2507` (see [Simulator roles](#simulator-roles)) and each row is one rollout at temperature 1.0.

Both rollouts were played by the previous form of this harness, which ran the benchmark's own runner inside the task
container with its agent role redirected to Reef. The harness above plays the same agent from the host and is to be
re-run.

| Policy | Reward | Outcome | Final cash | `reward` |
| --- | --- | --- | ---: | ---: |
| `Qwen3.6-27B`, untrained (`CEOBENCH_REPORTS=0`) | none | bankrupt on day 255 (week 37) | -$66 | -0.00007 |
| `Qwen3.6-27B`, trained in the rollout (`serve.yaml`) | the weekly credit above | completed, day 497 | $257,682 | 0.258 |

| Week | Day | Untrained cash | Subscribers | Trained cash | Subscribers | Engine MRR / month |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | $977,614 | 19 | $821,930 | 23 | $207 |
| 5 | 35 | $934,244 | 194 | $789,541 | 198 | $2,692 |
| 7 | 49 | $918,908 | 374 | $752,089 | 314 | $4,896 |
| 10 | 70 | $905,911 | 658 | $725,410 | 586 | $10,089 |
| 12 | 84 | $897,818 | 670 | $698,655 | 647 | $11,626 |
| 15 | 105 | $882,751 | 559 | $649,008 | 639 | $11,858 |
| 17 | 119 | $877,846 | 466 | $295,903 | 327 | $5,422 |
| 20 | 140 | $364,051 | 310 | $289,548 | 183 | $776 |
| 22 | 154 | $352,430 | 227 | $286,912 | 38 | $0 |
| 25 | 175 | $8,343 | 208 | $285,052 | 0 | $0 |
| 30 | 210 | $3,899 | 10 | $282,077 | 0 | $0 |
| 37 | 259 | -$66 (bankrupt on day 255) | 1 | $277,912 | 0 | $0 |
| 50 | 350 | bankrupt | | $270,177 | 0 | $0 |
| 70 | 490 | bankrupt | | $258,277 | 0 | $0 |

### Untrained baseline

The same rollout with reporting off. `CEOBENCH_REPORTS=0` records the weeks
without posting them, so nothing trains and the engine serves the base
model. It gets its own scenario and run directory:

```bash
docker compose down
RUN_DIR=$PWD/work-baseline REEF_SCENARIO=ceobench-baseline CEOBENCH_REPORTS=0 \
  CEOBENCH_SEED=42 CEOBENCH_DAYS=500 ./run.sh
```

`results/2026-09-13-baseline-qwen3.6-27b-seed42/` holds the manifest, the
run configuration, and `weeks.csv`. This rollout was served by a standalone
SGLang engine at TP4 with the model's 262k window.

| | |
| --- | --- |
| Outcome | bankrupt on day 255 (week 37) with final cash -$66 and `reward` -0.00007 |
| Turns | 695 in 35 minutes, 11.5M input and 228k output tokens |

The agent priced low, at $15/$49/$99 and down to $4/$24/$49 by day 161. It
grew to 671 subscribers by week 11 while losing $4,000 to $7,000 a week,
bought five R&D tiers for $844,000 in all as subscribers churned, and went
bankrupt on day 255.

### Trained rollout

`results/2026-09-14-trained-qwen3.6-27b-seed42/` holds the same files plus
`holds.csv` with the pacer's holds, and its `weeks.csv` also records the
engine's MRR, the values, the credit and score, and the decision counts. The
run used `serve.yaml` as shipped, with batch 8, the critic warm-started from
an earlier rollout, and the pacer on.

| | |
| --- | --- |
| Outcome | completed on day 497 (week 71) with final cash $257,682 and `reward` 0.258 |
| Turns | 493 in 3h52m, of which 144 were decision turns and 125 of those were reported (19 were over the 24k window) |
| Training | 15 snapshots, 2 critic-only steps and then 13 actor updates with the first served from week 9. The pacer held the game for 51 minutes in all and 370 s at most |
| Rewards | one positive week (week 6, +0.006) and every other week negative, with weeks 12 to 16 at the clip |

Week 0 bought R&D for $178,070. Weeks 1 to 9 grew the base to 499 subscribers at $6,000 to $10,000 a week, or $80 to
$170 per subscriber, reaching an MRR of $8,367 a month.

Each of those weeks was credited between -0.002 and -0.023, because under a 26-week horizon a $14 subscriber is worth
about $85, which is less than it cost.

From week 10 the base plateaued after a capacity outage left 92 open issues and conversion fell from 22% to 5%. The
policy spent more, with ops at $1,200 a day, ads at $800, and a 25% promotion, and bought a $333,000 R&D tier in week
15. Promotions above the plan price then emptied the base by week 22, and the last 49 weeks were cost-cutting at $595 a
week.

### What the comparison shows

The trained rollout ends with cash and the untrained one does not, which is what the benchmark scores. Both rollouts
still take the same shape of growth at a loss, one large purchase, and an empty company.

The scheme did what it was built to do. Only decision turns were reported, the engine's MRR was read, scores stayed
inside +-3, and the actor was updated from week 9.

Yet the credit was negative in 70 of 71 weeks. At $80 to $170 per subscriber against $85 of horizon value no week of
growth scores positive under a 26-week horizon, so the policy learns to act less.

The horizon (`CEOBENCH_VALUE_HORIZON_WEEKS`) is the lever to change first. The 24k training window is a second limit,
since weeks 11 and 19 contributed no decision turns.

## Files

```text
harbor/                one CEO-Bench rollout as a Harbor task, the world and the verifier
  task.toml              48h agent window and resource limits
  instruction.md         the task for Harbor (the model never sees it, CEO-Bench owns its prompt)
  environment/
    Dockerfile           python:3.13 + uv + the pinned CEO-Bench checkout, patched and rebuilt
    reef.patch           the changes the engine needs (see The patch to CEO-Bench)
    engine.py            starts the rollout's session and engine and stops it for the verifier
  tests/
    test.sh              runs the verifier inside the task container
    score.py             decrypts the run's world.nmdb and writes reward, final cash, survival days, bankrupt
harness/               the benchmark's bash agent (imports reef_client, not reef)
  __init__.py            lazily exports HarborAgent
  agent.py               the benchmark's agent loop with its conversation, feedback texts, and retries
  tools.py               its six tools, run in the agent's workspace inside the task container
  harbor_agent.py        plays one trial with the agent served by Reef and its weeks credited
  report.py              the reward, from weeks and valuation to scaled scores, posting, and the pacer
  values.py              the JSON value type that the harness modules share
serve.yaml             Reef + Ray + Slime/Megatron + SGLang, Qwen3.6-27B through LoRA, critic on the actor GPUs
config.json            the config of the recipe run: the batch, the staleness bound and the Slime options of each job
docker-compose.yaml    the stack with host networking, six GPUs and the host's Docker
stack/Dockerfile       the image of the stack: the reef image with the docker command
run.py                 one rollout, trained while it is played
run.sh                 brings the stack up, starts the recipe run, and runs run.py through reef-eval
pyproject.toml         makes the harness importable
results/               the untrained baseline and the trained rollout (weeks.csv, holds.csv, manifest.json)
```
