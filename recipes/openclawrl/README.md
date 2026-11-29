# OpenClaw-RL

OpenClaw-RL ([arXiv:2603.10165](https://arxiv.org/abs/2603.10165)) trains an agent from its use. A judge reads the
user's next message as feedback on the agent's last reply.

## What it trains

The served model's weights, while the model serves. The agent uses Reef as its inference endpoint and sends no
report. The record-to-sample stage rebuilds sessions from the recorded traffic. A judge model (the PRM) scores each
turn by its next state: a follow-up that moves on is acceptance, a complaint is rejection. The judge also writes
hindsight hints. The `openclawrl` objective combines the rewards with distillation toward the frozen base model
that reads an accepted hint.

## When to use it

- Users' reactions show what they want, and no task checks each attempt.

When a task scores each attempt, use [SAO](../sao/README.md).

## Requirements

- The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst), as the image
  `docker build -f docker/Dockerfile.reef -t reef-openclawrl .`.
- A judge model on an SGLang server. Reef does not start it; the example's `docker-compose.yaml` does.
- Docker and `uv` on the host.
- Seven GPUs for the example: four train, and one each for the policy, the judge and the simulated student.

## Run the example

```bash
hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir ~/models/Qwen3-4B-Thinking-2507
hf download Qwen/Qwen3-32B --local-dir ~/models/Qwen3-32B
OPENCLAWRL_USER_LLM_URL=http://<host-ip>:30001 \
OPENCLAWRL_USER_LLM_MODEL=qwen3-32b-user-llm \
bash recipes/openclawrl/examples/openclawrl/run.sh
```

[OpenClaw-RL on Reef](examples/openclawrl/README.md) runs 72 GSM8K homework sessions of a Hermes agent with a
simulated student. Each session's result is in `~/reef-run/lab/trials/gsm8k-sNNN__*/verifier/final.json`.

## Configuration

- The `x-reef-tag-session` request header: the agent sends one value for each conversation, unique in the
  scenario. Without it, the stage matches transcripts; identical histories or compaction can break the match.
- `pipeline.record2sample.config.prm-url` and `prm-tokenizer-path`: the judge. With an empty `prm-url` the stage
  rebuilds sessions and trains nothing.
- `pipeline.record2sample.config`: the judge's limits and `session-ttl-s`
  ([`OpenClawRLJudgingSettings`](judging.py)).
- `pipeline.sample2job.config.job-samples`: set it to Slime's `global-batch-size`.
- `pipeline.sample2job.config.prm-record-file`: a JSON line of the judged turns for each job.
- `training.options`: the `--openclawrl-*` flags of [`slime/__init__.py`](slime/__init__.py). Serving and
  training use one chat template.

A turn trains when the judge scores it +1 or -1 or accepts a hint. The
[settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [GSM8K homework stream](examples/openclawrl/README.md#results): one recorded run with Qwen3-4B-Thinking-2507 as
  the policy and the judge. The agent passed three sessions in a row, the paper's criterion, at session 14, and the
  rates of bold text and lists fell over the run.

## Files

```text
openclawrl/
  __init__.py            exports the recipe, its stages and settings; registers the openclawrl objective
  recipe.py              OpenClawRLRecipe: the openclawrl objective and the stages
  judging.py             OpenClawRLJudging and its settings: sessions from recorded traffic, the judging of turns
  sessions.py            how a session is recognized from the records
  turns.py               what the judging of one turn gets and answers
  prm.py                 one call of the PRM judge
  stages.py              OpenClawRLSamples (judged turns into samples) and OpenClawRLJobData (the PRM record file)
  slime/
    __init__.py          the Slime loss family and its --openclawrl-* flags
    objective.py         the top-K select loss, ported from upstream
    selection.py         the selection of the teacher's top-K tensors
    teacher.py           the frozen Megatron teacher
  examples/
    openclawrl/          the GSM8K homework stream with a simulated student
```

The tests are in [`tests/recipes/openclawrl/`](../../tests/recipes/openclawrl/).
