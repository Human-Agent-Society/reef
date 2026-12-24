# Tinker training smoke

This tutorial trains a model once on [Tinker](../../docs/user-guide/production.rst#train-with-tinker) and serves the
result. It checks the whole path, from inference and feedback to training and publication. The rewards are **synthetic**,
so it does not measure model quality.

- **You will:** run four short completions, report the rewards 0, 1, 2 and 3 for them, and see the weights of one training
  job serve.
- **You need:**
  - Python 3.12 or later on Linux or macOS, and Git LFS;
  - Docker on the host of Reef: each round of the recipe is a short container, which Reef starts with Harbor. Harbor
    installs with Reef;
  - a Tinker account with access to `Qwen/Qwen3-8B`, and its key in `TINKER_API_KEY`. No GPU.
- **Cost:** starting Reef and the smoke both use the paid Tinker API. A completion has at most 32 new tokens.

## 1. Install Reef

From the Reef checkout:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[tinker]'
```

A wheel-only installation does not hold this checkout's `recipes/tttd`: copy the recipe directory.

## 2. Start Reef

Set `TINKER_API_KEY` through your shell or secret manager, never in `serve.yaml`. Then:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
python -m reef serve -c tutorials/tinker/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

The two flags are for Linux: with Docker Desktop, leave them out. The containers reach Reef at `reef.recipe-api-url`.
In `serve.yaml` it is `http://host.docker.internal:8900`, a name that only Docker Desktop knows;
`http://172.17.0.1:8900` is the usual address of Docker's bridge on Linux. With `--reef.host 0.0.0.0`, other machines
may reach Reef, and the token opens every route. So the first lines make a random token, in a file that only you can
read.

Before `/healthz` answers, Reef creates the first Tinker checkpoint and downloads the tokenizer, so `serve.yaml` sets
`reef.ready-timeout` to 600 seconds. Reef does not download the model: it sends the name to Tinker.

## 3. Run the smoke

When `/healthz` answers, in another terminal with the same virtual environment:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
python tutorials/tinker/smoke.py
```

The smoke creates a scenario with a random name, and runs the recipe directory
[`recipes/tttd/recipe`](../../recipes/tttd/README.md) on it, as `reef recipe run` does. The first round starts the training
job once the four reports are there, and the next round serves its weights.

The smoke prints one line `rollout N:` for each completion. It worked when the last line starts with
`Committed one Tinker update for tinker-smoke-`.

## When a step fails

- **The smoke raises an error or times out.** `reef recipe status SCENARIO` lists the runs of the scenario,
  `tinker-smoke-...`. Take the `run_id` from there: `reef recipe status SCENARIO RUN_ID` shows the newest rounds. The
  service log has the errors of Tinker.
- **You run the smoke a second time.** The service trains one scenario. Use a fresh service and state directory for each
  run. Keep the old state directory to inspect or resume its version. The random name keeps old reports out of a new run,
  but does not let two scenarios train at once.
- **Your account has no access to the model.** Set another one in `MODEL` of `smoke.py`.

## What to know before you change it

- **Rollouts.** The recipe refuses fewer than three rollouts per group. With two different rewards, the fixed `log(2)` KL
  target has no finite solution, and the winner's advantage can approach one trillion. Four rollouts keep TTTD's
  adaptive-entropic advantages moderate for these rewards.
- **What Reef keeps.** Each version stores a `tinker-checkpoint.json` manifest in Reef's artifact repository. It points to
  durable training checkpoints (with the Adam state) and sampler checkpoints on Tinker. Keep the artifact and record
  directories **and** the Tinker checkpoints. Local artifact retention does not delete remote checkpoints.
- **Access.** After a restart, an activation or a train-from, Reef still needs access to the Tinker project that made the
  checkpoints.

[Train with Tinker](../../docs/user-guide/production.rst#train-with-tinker) gives the supported requests, the loss
adapters, the recovery and the limits. TTT-Discover's `run.sh` uses the Slime GPU stack; this smoke has its own
configuration.

## Files

```text
tinker/
  serve.yaml   the deployment file: Tinker training, and the keys that run recipe directories
  smoke.py     creates the scenario, starts the recipe, sends the four rollouts and waits for the new version
```
