# OpenClaw-RL

OpenClaw-RL ([arXiv:2603.10165](https://arxiv.org/abs/2603.10165)) trains an agent from its normal use, while it
serves. A judge model reads the user's next message as feedback on the agent's last reply: a follow-up that moves on
accepts it, a complaint rejects it. The agent learns what its users want without a task that checks each attempt.
The recipe is a recipe directory, `recipe/`, and also the recipe class `OpenClawRLRecipe`, which the example mounts.

- **You will:** run 72 GSM8K homework sessions of a Hermes agent with a simulated student, and train the agent on the
  student's reactions.
- **You need:**
  - The Slime GPU environment of [Train model weights](../../docs/user-guide/evolve-your-model.rst), as the image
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

## Run the recipe directory

The deployment needs Docker on the host of Reef for the rounds, and the two keys that run recipe directories
(`reef.recipe-sources` and `reef.recipe-api-url`, as in [minimal](../minimal/README.md)). The PRM must be reachable
from the round's container: add its host to `src.egress` in `recipe/recipe.yml`, and give its URL in the config.
Start the recipe on a scenario:

```bash
reef recipe run openclawrl-hw recipes/openclawrl/recipe --model ~/models/Qwen3-4B-Thinking-2507 \
  --config @openclawrl-config.json
```

`openclawrl-config.json` holds the keys of the recipe's `config` to replace, and Slime's job options, such as the
`options` of the example's `recipe.yaml`: `{"prm_url": "http://prm.example.internal:23001", "job_parameters":
{"algorithm_options": {...}, "options": {"global-batch-size": "16", ...}}}`. Keep `algorithm_options` in
`job_parameters` when you replace it.

Each round reads the model calls after the last one that it read, and finds the turn that each call follows: the turn
that the call names in `x-reef-parent`, else the newest turn of its `x-reef-tag-session` session, else the turn whose
messages it continues. A call that only repeats a request, or only adds the turn's own reply, is no next state, and the
turn waits on. The PRM judges each turn with its next state, and each turn that trains is registered at once,
with its reward and teacher candidates. When `job_samples` judged turns of the serving version wait, the round trains
the built-in `openclawrl` objective on them. The next round proposes the trained artifact, and the recipe, which has
no tests, serves it. A round reads for at most `judge_budget_s`; without enough judged turns, it waits for more calls.

The example still mounts its recipe file with `reef scenario mount`; its move to `reef recipe run` needs a GPU run.

## What it trains

The served model's weights, while the model serves. The agent uses Reef as its inference endpoint and sends no
report. The samples class rebuilds sessions from the recorded traffic.

A judge model (the PRM) scores each turn by
its next state, and also writes hindsight hints. Each job trains the Slime backend's built-in `openclawrl` algorithm,
which combines the rewards with distillation toward the frozen base model that reads an accepted hint. The recipe
names it by its name (`algorithm = "openclawrl"`); the code is in
[`reef/train/slime_backend/objectives/openclawrl/`](../../reef/train/slime_backend/objectives/openclawrl/).

## When to use it

- Users' reactions show what they want, and no task checks each attempt.

When a task scores each attempt, use [SAO](../sao/README.md).

## Configuration

Each turn is judged by the turn after it. The agent says which turn that is in one of two ways: the
`x-reef-parent` request header, the receipt of the turn before; or the `x-reef-tag-session` header, one value
for each conversation, unique in the scenario. Without either, the stage links a turn to the turn whose messages it
continues; an agent that rewrites its history (compaction, a fresh process each turn) then links nothing. Without a
session tag, a client's retry of a turn takes the turn's place; with one, the first turn keeps it.

Recipe directory (`recipe/recipe.yml`, `config`; `--config` of `reef recipe run` replaces its keys):

- `prm_url` and `prm_tokenizer_path`: the judge's SGLang server and its tokenizer. The image saves the tokenizer of
  Qwen3-4B-Thinking-2507 at `/opt/prm-tokenizer`; change `PRM_TOKENIZER` in `recipe/environment/Dockerfile` for
  another PRM. With an empty `prm_url`, rounds link turns and nothing trains.
- `prm_m`, `prm_temperature`, `prm_max_tokens`, `prm_timeout_s` (3600, as the example), `prm_concurrency` and
  `prm_max_hint_candidates`: the votes of each judge, their sampling and time, the turns judged at once, and the
  hints that a turn keeps.
- `session_ttl_s` (900) and `max_open_sessions` (4096): how long a turn waits for its next state, and the most open
  tagged sessions. At very high traffic, the script forgets the oldest of both, so that its state stays below 1 MiB.
- `judge_budget_s` (1800): the seconds that a round reads and judges. Keep `judge_budget_s` plus `prm_timeout_s` below
  `src.timeout_sec` (7200).
- `job_samples` (16): the judged turns of one job, equal to Slime's `global-batch-size`.
- `max_artifact_lag` (0): a turn of an older version than the serving one does not train.
- `job_parameters`: the parameters of each job: `algorithm_options` (the example's `recipe.algorithm`) and, on
  Slime, `options`.

Recipe file (`recipe.yaml`, [mounted on a scenario](../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)):

- `recipe.samples.prm-url` and `prm-tokenizer-path`: the judge. With an empty `prm-url` the stage
  rebuilds sessions and trains nothing.
- `recipe.samples`: the judge's limits and `session-ttl-s`
  ([`OpenClawRLJudgingSettings`](samples.py)).
- `recipe.jobs.job-samples`: set it to Slime's `global-batch-size`.
- `recipe.config.job-parameters.options`: Slime's training hyperparameters of each job. `global-batch-size` is the
  turns of one optimizer step (16 in the example).
- `recipe.jobs.prm-record-file`: a JSON line of the judged turns for each job.
- `recipe.algorithm`: the options of the `openclawrl` algorithm
  ([`OpenclawrlSettings`](../../reef/train/slime_backend/objectives/openclawrl/algorithm.py)), each the Slime flag
  `openclawrl-<name>`. Serving and training use one chat template.

A turn trains when the judge scores it +1 or -1 or accepts a hint. The
[settings reference](../../docs/reference/configuration-settings.rst) describes the other keys.

## Results

- [GSM8K homework stream](examples/openclawrl/README.md#results): one recorded run with Qwen3-4B-Thinking-2507 as
  the policy and the judge. The agent passed three sessions in a row, the paper's criterion, at session 14, and the
  rates of bold text and lists fell over the run.

## Files

The recipe names the built-in `openclawrl` algorithm, so the package holds no training code:

```text
openclawrl/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python, reef-client, transformers and the PRM's tokenizer
    src/
      run.py             one round: propose the finished job's artifact, link turns, judge them, train openclawrl
      prm.py             the PRM judge: its prompts, its vote and hint rules, and one call of its server
  __init__.py            exports the recipe, its stages and settings
  recipe.py              OpenClawRLRecipe: the class of each service, and the name of the algorithm, openclawrl
  samples.py             samples: sessions from recorded traffic, the judging of turns, judged turns into samples
  sessions.py            how a session is recognized from the records
  turns.py               what the judging of one turn gets and answers
  prm.py                 one call of the PRM judge
  jobs.py                samples, the data of a job: OpenClawRLJobData (the judged turns of a job, and the PRM record file)
  examples/
    openclawrl/          the GSM8K homework stream with a simulated student
```

The tests are in [`tests/recipes/openclawrl/`](../../tests/recipes/openclawrl/).
`test_openclawrl_round_script.py` checks that a round trains the turns that the example's recipe file trains, with the
same PRM requests. The tests of the `openclawrl`
algorithm's worker functions are in
[`tests/slime_backend/test_openclawrl_worker.py`](../../tests/slime_backend/test_openclawrl_worker.py).
