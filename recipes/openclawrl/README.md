# OpenClaw-RL

OpenClaw-RL ([arXiv:2603.10165](https://arxiv.org/abs/2603.10165)) trains an agent from its normal use, while it serves.
A judge model, the process reward model (PRM), reads the user's next message as feedback on the agent's last reply: a
follow-up that moves on accepts it, a complaint rejects it. The agent learns what its users want without a task that
checks each attempt. The OpenClaw-RL recipe is a recipe directory, `recipe/`: each round judges the new turns, and
trains Slime's built-in `openclawrl` algorithm on them.

- **You will:** run 72 GSM8K homework sessions of a Hermes agent with a simulated student, and train the agent on the
  student's reactions.
- **You need:**
  - The [Reef GPU image](../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
    started with the
    [command for recipe rounds](../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
    with Slime, for Reef, which runs on the host. The other models run in the same image, tagged for the example:
    `docker build -f docker/Dockerfile.reef -t reef-openclawrl .`.
  - A judge model on an SGLang server. Reef does not start it; the example's `docker-compose.yaml` does.
  - Docker and `uv` on the host.
  - Seven GPUs for the example: four train, and one each for the policy, the judge and the simulated student.
- **Time:** the stack starts in about six minutes on B200s; then the 72 sessions run in order.

## Run the example

```bash
hf download Qwen/Qwen3-4B-Thinking-2507 --local-dir ~/models/Qwen3-4B-Thinking-2507
hf download Qwen/Qwen3-32B --local-dir ~/models/Qwen3-32B
OPENCLAWRL_USER_LLM_URL=http://<host-ip>:30001 \
OPENCLAWRL_USER_LLM_MODEL=qwen3-32b-user-llm \
bash recipes/openclawrl/examples/openclawrl/run.sh
```

The result of each session is in `~/reef-run/lab/trials/gsm8k-sNNN__*/verifier/final.json`.
[OpenClaw-RL on Reef](examples/openclawrl/README.md) describes the run.

### Run it on your own deployment

The deployment needs Docker on the host of Reef for the rounds, and the two keys that run recipe directories
(`reef.recipe-sources` and `reef.recipe-api-url`, as in [minimal](../minimal/README.md#run-the-example), which also
gives the address and the random token for Linux). A round's container must reach the PRM: add its host to `src.egress`
in `recipe/recipe.yml`, and give its URL in the config. Then start the recipe on a scenario:

```bash
reef recipe run openclawrl-hw recipes/openclawrl/recipe --model ~/models/Qwen3-4B-Thinking-2507 \
  --config @openclawrl-config.json
```

`openclawrl-config.json` holds the keys of the recipe's `config` to change, with Slime's job options: the example's
[`config.json`](examples/openclawrl/config.json) with the PRM's URL, `"prm_url": "http://prm.example.internal:23001"`.
Read the runs of the scenario, and stop one:

```bash
reef recipe status openclawrl-hw
reef recipe stop openclawrl-hw RUN_ID
```

## What it trains

The served model's weights, while the model serves. The agent uses Reef as its inference endpoint and sends no
report. Two terms describe what the recipe reads:

- A **turn** is one model call of the agent.
- The **next state** of a turn is the last message of the request that follows it: the user's next message, or the
  result of a tool.

The PRM scores each turn by its next state. It also writes hints: what the next state shows would have improved the
reply. Each job trains the Slime backend's built-in `openclawrl` algorithm. It combines the scores with distillation
toward the frozen base model that reads an accepted hint. A turn trains when the PRM scores it +1 or -1, or accepts a
hint.

### The headers of the agent's calls

The recipe links the turns itself. The agent helps it with these optional request headers:

| Header | Value | Meaning |
| --- | --- | --- |
| `x-reef-parent` | a receipt | The turn that this call follows. |
| `x-reef-tag-session` | string, unique in the scenario | The conversation of the call. The call follows the newest turn of this conversation. |
| `x-reef-tag-turn-type` | `main` or `side` | Whether the call is a turn. Without this header, only a call that ships tools is one; a call without tools, such as one that writes a title, is not. |

The recipe uses the first link that it finds: the receipt, then the session, then the turn whose messages the call
continues. An agent that rewrites its history (compaction, a fresh process each turn) links nothing without the receipt
or the session.

A client's retry repeats the request of a turn. With a session tag, the first turn keeps its place. Without a tag, the
retry takes the turn's place.

### How a round goes

Each round of `recipe/src/run.py` does one of these:

1. When the round before started a training job, and the job finished, it proposes the job's artifact and starts no job.
   The recipe has no `tests/`, so the last candidate of a round serves.
2. Else it reads the model calls after the last one that it read:
   - It finds the turn that each call follows. A call that only repeats a request, or only adds the turn's own reply,
     is no next state, and the turn waits on.
   - The PRM judges each turn with its next state. The round registers each turn that trains at once, with its score and
     its hints.
   - When `job_samples` judged turns of the serving version wait, it trains the built-in `openclawrl` algorithm on
     them. The next round opens when the job ends.

A round reads for at most `judge_budget_s`. When calls are left then, the next round opens at once. Without enough
judged turns, the next round opens when more calls came. A round that fails runs again, up to three attempts, and goes
on from the judgments that it kept. When a job fails, its turns do not train again.

## When to use it

- Users' reactions show what they want, and no task checks each attempt.

When a task scores each attempt, use [SAO](../sao/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `prm_url` | string | required | The SGLang server of the PRM. Without it, the run ends in its first round, and its `reason` says so. |
| `prm_tokenizer_path` | string | `/opt/prm-tokenizer` | The PRM's tokenizer. The image saves the one of Qwen3-4B-Thinking-2507 here. For another PRM, change `PRM_TOKENIZER` in `recipe/environment/Dockerfile`. |
| `prm_m` | integer | `3` | The votes on the score of each turn, and as many on its hints. |
| `prm_temperature` | number | `0.6` | The sampling temperature of each vote. |
| `prm_max_tokens` | integer | `8192` | The most tokens of each vote. |
| `prm_timeout_s` | number | `3600` | The seconds that one vote may take. |
| `prm_concurrency` | integer | `8` | The turns judged at the same time. |
| `prm_max_hint_candidates` | integer, 1 to 16 | `3` | The most hints that a turn keeps. |
| `session_ttl_s` | number | `900` | The seconds that a turn waits for its next state. |
| `max_open_sessions` | integer | `4096` | The most open tagged sessions. |
| `judge_budget_s` | number | `1800` | The seconds that a round reads and judges. Keep `judge_budget_s` plus `prm_timeout_s` below `src.timeout_sec` (7200). |
| `job_samples` | integer | `16` | The judged turns of one job. Set Slime's `global-batch-size` to the same number, so that one job is one optimizer step. |
| `max_artifact_lag` | integer | `0` | How many versions older than the serving one the version that answered a turn may be. An older turn does not train. |
| `job_parameters.options` | object | none | Slime's training hyperparameters of each job. |
| `job_parameters.algorithm_options` | object | see the next table | The options of the `openclawrl` algorithm. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

Serving and training must use the same chat template. At very high traffic, the script forgets the oldest waiting turns
and open sessions, so that its state stays below 1 MiB.

The keys of `algorithm_options`
([`OpenclawrlSettings`](../../reef/train/slime_backend/objectives/openclawrl/algorithm.py)). Each is the Slime flag
`openclawrl-<name>`:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `w-rl` | number | `1.0` | The weight of the reward term. |
| `w-opd` | number | `1.0` | The weight of the distillation term. |
| `adv-diff-clip` | number | `1.0` | The bound on the teacher's advantage of one token ID; 0 or less sets no bound. |
| `hint-selection` | string | `sequence_optimal` | The rule that selects one of a turn's hints for each token: `shortest`, `token_optimal` or `sequence_optimal`. |
| `subset-mode` | string | `student` | Whose top-K token IDs the distillation term compares: the `student`'s, those of the selected `teacher` candidate, or the `overlap` of the two. |
| `topk` | integer | `4` | How many of the student's most likely token IDs each position compares. |

### Deployment file

The keys of `serve.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |

The [settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [GSM8K homework stream](examples/openclawrl/README.md#results): one recorded run with Qwen3-4B-Thinking-2507 as
  the policy and the judge. The agent passed three sessions in a row, the paper's criterion, at session 14, and the
  rates of bold text and lists fell over the run.

## Files

The training code is in
[`reef/train/slime_backend/objectives/openclawrl/`](../../reef/train/slime_backend/objectives/openclawrl/). This
directory holds the rest:

```text
openclawrl/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python, reef-client, transformers and the PRM's tokenizer
    src/
      run.py             one round: propose the finished job's artifact, link turns, judge them, train openclawrl
      prm.py             the PRM judge: its prompts, its vote and hint rules, and one call of its server
  examples/
    openclawrl/          the GSM8K homework stream with a simulated student
```

The tests are in [`tests/recipes/openclawrl/`](../../tests/recipes/openclawrl/).
`test_openclawrl_round_script.py` checks which turns a round judges and trains, with which rewards, hints
and PRM requests, and `test_openclawrl_prm.py` the judge's rules. The tests of the `openclawrl`
algorithm's worker functions are in
[`tests/slime_backend/test_openclawrl_worker.py`](../../tests/slime_backend/test_openclawrl_worker.py).
