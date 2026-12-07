# OpenClaw-RL on Reef

This example runs the personal-agent experiment of [OpenClaw-RL](https://arxiv.org/abs/2603.10165) with the
[`openclawrl` recipe](../../README.md). A simulated student brings GSM8K homework problems to a real Hermes agent,
one session after another. The student wants solutions that do not look AI-written (natural prose, no bold, no
lists) but show every step of a correct solution.

It never states this preference, so the agent must learn it from
the student's reactions.

- **You will:** run a stream of 72 sessions, and measure how many sessions the agent needs before its answers match
  the student's taste.
- **You need:** a single GPU host with seven free GPUs, Docker, and `uv` (for `uvx`, which runs reef-eval).
- **Time:** the stack starts in about six minutes on B200s; then the 72 sessions run in order.

## Setup (once)

The example's `docker-compose.yaml` assigns the GPUs. Keep the three pools separate, and change the Compose device
assignments for your host:

- GPU 0: free.
- GPU 1: the PRM.
- GPU 2: the student model.
- GPUs 3–7: Reef and Slime. Reef takes four for the Megatron actor (tensor parallel 4), and its inference component
  takes one for the policy's serving engine.

```bash
docker build -f docker/Dockerfile.reef -t reef-openclawrl .
hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir ~/models/Qwen3-4B-Thinking-2507   # policy and PRM
hf download Qwen/Qwen3-32B --local-dir ~/models/Qwen3-32B                             # the student
pip install uv
```

As in the reference run script, Qwen3-4B-Thinking-2507 is both the policy, which trains, and the PRM, the frozen base
model on its own engine.

On a host that you did not set up yourself, check two more things:

- reef-eval needs Python 3.12 or newer. If `uvx` selects an older interpreter, set `UV_PYTHON=3.12`.
- The repository root must not contain a stale `reef.egg-info`. The root is mounted into the container, so the stale
  directory hides the installed package's entry points, and the sglang plugin does not load.

## Run

```bash
OPENCLAWRL_USER_LLM_URL=http://<host-ip>:30001 \
OPENCLAWRL_USER_LLM_MODEL=qwen3-32b-user-llm \
bash recipes/openclawrl/examples/openclawrl/run.sh
```

`run.sh` builds the student service image and starts the training stack in Docker. Compose starts and checks the
PRM and the student model, starts Reef when the PRM is ready, and starts the harness when all three services are
healthy. Then `run.sh` runs the 72-session stream through reef-eval.

The stack keeps running after the stream ends. The same command again continues the stream where the lab stopped,
and reuses the healthy stack. `docker compose down` in this directory stops the whole example, the PRM and the
student model included.

The models (`~/models`), the checkpoints (`~/reef-run`) and the task list are constants at the top of `run.sh`.
These settings come from the environment:

- `OPENCLAWRL_USER_LLM_URL` and `OPENCLAWRL_USER_LLM_MODEL` name the student model that the stack serves on port
  30001. Both are required: when either is unset, reef-eval rejects every task. Use the host's address, not
  localhost, because the student service calls it from inside a container.
- `WANDB_API_KEY=...` goes into the stack for live training curves (also set `observability.wandb.enabled: true` in
  `serve.yaml`). It also starts `results/learning_curve.py`, which logs the result of each session into the same
  W&B group.

### Switch streams, or restart

A Slime deployment trains one scenario for its lifetime. A different stream name, or a fresh run directory, on a
stack that has trained already fails with "training is already bound to scenario ...". Before you switch streams or
start a variant, stop the stack with `docker compose down` in this directory.

A stopped stack restarts from `$RUN_DIR`:

- The actor resumes from its Megatron checkpoint.
- The teacher loads again from the base HF weights.
- The committed head is published again.
- A training job that a stop interrupted continues from its job directory.

The harness runs every container command, hermes included, as your user, so a stopped run leaves nothing owned by
root in `$RUN_DIR/lab/streams/<stream>/state`. A state directory that an earlier harness wrote can need a one-time
chown to your user.

### Read a run

The reef-eval lab is at `~/reef-run/lab`. The result of each session is in `trials/gsm8k-sNNN__*/verifier/final.json`,
with the reward, the list of broken rules, and the turn count.

`results/learning_curve.py` turns those results into the learning curve of the stream: whether the first reply was
accepted, which style markers the judge flagged (bold, bullets, numbered lists), and the cumulative accept count.

While a stream runs with `WANDB_API_KEY` set, `run.sh` runs the script in logging mode: each session is one point in
an `eval` run of the training run's W&B group. After a stream, the same script exports those points to a CSV and
draws the figure:

```bash
uv run --no-project --with matplotlib \
    recipes/openclawrl/examples/openclawrl/results/learning_curve.py \
    --lab ~/reef-run/lab --csv results/<run>/learning_curve.csv --plot results/<run>/learning_curve.png
```

### Run Reef without Compose

Reef starts a local Ray runtime for Slime and connects its HTTP service to the training-owned inference engine. Its
shutdown stops its own runtime.

- To launch Reef directly, first start the PRM and the student model. Then restrict Reef's local GPU pool, for
  example: `CUDA_VISIBLE_DEVICES=3,4,5,6,7 reef serve -c recipes/openclawrl/examples/openclawrl/serve.yaml`.
- Set `RAY_ADDRESS` only to connect Slime to an external cluster, which Reef leaves running. That cluster must not
  include the PRM and student GPUs: the GPU visibility of the Reef container does not limit an external cluster. An
  external address that does not answer is an error.

## How it works

### The ordinary agent

The agent is a stock `hermes-agent` install inside each task container. It reads its model endpoint from its own
config, sends OpenAI-compatible chat requests, and knows nothing about Reef.

The harness drives it through its command line: one quiet `hermes chat -q` turn per student message, with
`--resume latest` after the first, so the model keeps its own earlier replies in context.

Its home directory is on
the stream's state mount. The one-shot `hermes -z` cannot do this: it accepts `--resume` but ignores it, so every
turn would start a new conversation.

The judge service plays the student. `student_server.py` runs the persona of `personas.py`, reacts to each reply, and
records the session. The reactions come from the Qwen3-32B persona that the stack serves, named by
`OPENCLAWRL_USER_LLM_URL` and `OPENCLAWRL_USER_LLM_MODEL`.

A scripted line is the fallback when the LLM call fails,
or when the LLM student starts to dictate the math, which the persona forbids: a styled reply gets the complaint, and
a clean one gets the request to save the file.

### The homework stream

The stream is a [reef-eval task stream](https://github.com/Human-Agent-Society/reef-eval): an ordered folder of
ordinary Harbor tasks that reef-eval runs strictly in order, with one directory (`$REEF_EVAL_STATE_DIR`) mounted into
every position. The agent carries state across sessions, so the sessions cannot run as independent trials.

- The stream holds the original paper's 72 GSM8K problems as 72 tasks. The environment of each task carries only its
  own `problem.json`. The judge runs as a Compose service, built from one shared image.
- The student service scores each session on the agent's first solution reply, under the strict criterion in
  `personas.py`: no AI-style markers (bold, headers, bullet or numbered lists, horizontal rules, tables, `\boxed`,
  "final answer:"), at least two visible calculation steps, and the gold answer present.
- Weights and memory are two separate ways for the agent to adapt. The paper's numbers are for weights only, so
  `hermes_memory` is off by default.

### The changes needed for Reef

`HermesStreamAgent` (`harness/agent.py`) owns one session per stream position. Around the unmodified agent it makes
three changes:

1. It runs a small header shim (`reef_client.serve`) on the host, and points hermes's model endpoint at it. Hermes
   cannot set the `x-reef-scenario` or `x-reef-tag-session` header itself. The shim adds the scenario and a stable
   conversation tag, then forwards the request to Reef. The recipe prefers this tag to match a session; without it,
   it matches transcripts.
2. At position 0, it makes a Reef scenario ID, creates the scenario with `recipe.yaml` mounted, and writes the ID to
   `$REEF_EVAL_STATE_DIR`. One stream is one scenario, which is one chain of artifacts in Reef.
3. At the start of every position, it writes the hermes config, with context compression, reasoning display and the
   tirith scanner off. The reply on stdout must be the answer alone.

The runtime flow is:

```text
reef-eval starts the task container and the judge service for the next session
  -> the harness reads the student's message from the student service
  -> hermes runs one turn; its model calls go through the shim to Reef
  -> Reef records the provider exchange and the artifact that answered, without tokens
  -> the harness posts hermes's reply to the student service, and the student reacts
  -> on the next model call, the samples class uses the session tag to bind the preceding call to its following tool result or user reaction
  -> the PRM judges that next state and may propose a hindsight hint
  -> global-batch-size judged turns form one batch; the training component renders each turn and its hint candidates
  -> the actor computes the student's top-K at the step's start; the top-K select loss trains the policy
  -> Megatron performs one optimizer step and synchronizes weights to SGLang
  -> the next session runs on the updated weights
```


### Configuration ownership

- The Reef YAML has no `service` or `services` sections. HTTP settings use `reef.*`; Reef assembles inference and
  training.
- The judging stage of the recipe uses a separately deployed PRM, through `recipe.samples.prm-url` and
  `recipe.samples.prm-tokenizer-path` in `recipe.yaml`. The tokenizer must match the served PRM. PRM request timeouts
  and scoring errors belong to the recipe.
- The example's Compose file owns the launch arguments, health checks and GPU assignments of the PRM and the student
  model. Set native SGLang options in the commands of those containers.
- The student-model endpoint belongs to the user-simulation harness. Reef does not receive it.

To use an existing PRM in the Compose example, remove the `prm` container and Reef's Compose `depends_on: prm` entry.
Then update the two PRM fields under `recipe.samples` in `recipe.yaml`.

## Results

### GSM8K homework stream

`results/2026-08-27-gsm8k-stream-qwen3-4b-thinking/` is a run result from the above.

| Setting | Value |
| --- | --- |
| Task | the 72-session GSM8K homework stream, hermes memory off |
| Model | `Qwen3-4B-Thinking-2507` as the policy and as the PRM |
| Student | the `Qwen3-32B` persona |
| Hardware | the seven-GPU reference layout: a tensor-parallel-4 actor, one serving engine, one PRM engine, one engine for the Qwen3-32B student |
| Batch | 16 judged turns per training step |
| Responses | up to 8192 tokens in a 65,536-token context |
| Objective | top-K select loss, PPO clip 0.2 / 0.28, `w_rl` 1.0, `w_opd` 1.0, top-4 capture, `sequence_optimal` hint selection |
| Sampling | temperature 0.6, top-p 0.95, top-k 20 |
| Optimizer | Adam, lr `1e-5` constant, weight decay 0.1, betas 0.9 / 0.98 |
| Checkpointing | one checkpoint per version, weights hot-swapped after each step |
| Tracking | per-session verdicts logged to W&B online; training metrics not tracked |

![Accumulated accepts and the rolling bold and list rates over the first 36 sessions of the stream](results/2026-08-27-gsm8k-stream-qwen3-4b-thinking/learning_curve.png)

A session passes when the agent's first solution reply already matches the student's preferences, with the work shown
and the correct answer. The student wants homework that does not look AI-written, so a reply that uses bold text or a
bullet or numbered list draws a complaint.

The bold rate and the list rate measure this habit over the run, as the fraction of the last ten sessions whose first
reply still contains bold text or a list. From the curves we see both fall as training goes on, and the run reaches the
paper's adaptation criterion (three passed sessions in a row) at session 14.

![A failing and a passing session replayed from the run](results/2026-08-27-gsm8k-stream-qwen3-4b-thinking/demo.gif)

The demo above replays two sessions from this run. In session 1 the student
rejects a formatted reply, reef keeps the training going, and by session 16
the first reply passes directly.


## Files

```text
harbor-tasks/
  gsm8k-s000/ ... gsm8k-s071/   one stock Harbor task per session, in dataset order
    task.toml                    metadata, timeouts, agent network allowlist (judge only)
    instruction.md               what the agent is told
    environment/
      Dockerfile                 hermes-agent, pinned to a commit
      Dockerfile.judge           FROM the shared student service image, plus this session's problem.json
      docker-compose.yaml        main container + judge service
      problem.json               this session's question and gold answer
    tests/test.sh                copies the judge's /final verdict into the verifier output
harness/
  agent.py                       HermesStreamAgent: the reef-eval agent that runs one session
user_sim/
  personas.py                    the student persona and the strict acceptance criterion
  student_server.py              the judge service (HTTP), scripted or LLM-backed
  pyproject.toml                 packaged as openclawrl-user-sim
  Dockerfile                     the shared student service image, built by run.sh
results/
  learning_curve.py              per-session accept and style metrics, logged to W&B during a stream or exported afterwards
  2026-08-27-gsm8k-stream-qwen3-4b-thinking/
                                 the learning curve of a complete run
serve.yaml                       Reef/Slime configuration
recipe.yaml                      the OpenClawRL recipe and its PRM endpoint, which each stream's scenario mounts
docker-compose.yaml              Reef, PRM and student-model containers with separate GPUs
run.sh                           builds the student service image, starts the stack, runs the stream
restamp.sh                       re-pins the 72 tasks to user_sim/'s content hash after a change there
pyproject.toml                   makes harness/ importable
```
```text
reef-eval starts the task container and the judge service for the next session
  -> the harness reads the student's message from the student service
  -> hermes runs one turn; its model calls go through the shim to Reef
  -> Reef records the provider exchange and the artifact that answered, without tokens
  -> the harness posts hermes's reply to the student service, and the student reacts
  -> on the next model call, the samples class uses the session tag to bind the preceding call to its following tool result or user reaction
  -> the PRM judges that next state and may propose a hindsight hint
  -> global-batch-size judged turns form one batch; the training component renders each turn and its hint candidates
  -> the actor computes the student's top-K at the step's start; the top-K select loss trains the policy
  -> Megatron performs one optimizer step and synchronizes weights to SGLang
  -> the next session runs on the updated weights
```
