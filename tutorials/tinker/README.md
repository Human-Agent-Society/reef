# Tinker training smoke

This runs four text completions (at most 32 new tokens each), assigns **synthetic** rewards 0, 1, 2, and 3, and waits until the weights of one TTTD training job serve. It checks the inference → feedback → training → publication mechanism, not model quality. Both serving startup and the smoke use the paid Tinker API.

Four rollouts keep TTTD's adaptive-entropic advantages moderate for these rewards. The recipe refuses fewer than three rollouts per group. With two different rewards, the fixed `log(2)` KL target has no finite solution. The winner's advantage can approach one trillion.

Use Python 3.12+ on Linux or macOS, Git LFS, Docker on the host of Reef, and a Tinker account with access to the configured model. The recipe runs in rounds: each round is a short Docker container that Reef starts with Harbor, which installs with Reef. From the Reef checkout:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[tinker]' -e ./third_party/reef-client
# Supply TINKER_API_KEY through your shell/secret manager, never in serve.yaml.
export REEF_TOKEN=reef-local
export REEF_TINKER_STATE_DIR="$PWD/work/tinker-smoke"
python -m reef serve -c tutorials/tinker/serve.yaml
```

Startup creates the initial Tinker checkpoint and fetches tokenizer files before `/healthz` answers, so `serve.yaml` sets `reef.ready-timeout` to 600 seconds. After `/healthz` is ready, run in another terminal with the same virtual environment and `REEF_TOKEN`:

```bash
python tutorials/tinker/smoke.py
```

The smoke creates its scenario and runs the recipe directory [`recipes/tttd/recipe`](../../recipes/tttd/README.md) on it, as `reef recipe run` does. The first round starts the training job once the four reports are there, and the next round serves its weights. `reef recipe status SCENARIO` shows the rounds.

The containers reach Reef at `reef.recipe-api-url` of `serve.yaml`, `http://host.docker.internal:8900`, a name that Docker Desktop knows. On Linux, set `reef.host` to `0.0.0.0` and `reef.recipe-api-url` to an address of the host that a container reaches, such as `http://172.17.0.1:8900`, and use a random `REEF_TOKEN`.

The service owns one training scenario. Run the smoke once per fresh service/state directory; keep that state directory to inspect or resume the resulting snapshot. The randomly named scenario prevents old reports from being reused accidentally, but does not enable concurrent scenarios.

The model name is sent to Tinker; Reef downloads only the tokenizer resources needed by the SDK, not the full model. Select a model available to your account. In a wheel-only installation, copy the recipe directory; this checkout's `recipes/tttd` is not bundled in `reef-infra`.

Each version stores a `tinker-checkpoint.json` manifest in Reef's artifact repository. It points to durable Tinker training (including Adam state) and sampler checkpoints. Keep the artifact/record directories **and** the Tinker checkpoints; local artifact retention does not delete remote checkpoints. Access to the originating Tinker project remains necessary after a restart, an activation, or a train-from.

See [Tinker backend](../../docs/user-guide/production.rst#train-with-tinker) for supported requests, loss adapters, recovery semantics, and current limits. The existing TTTD benchmark `run.sh` configures the Slime GPU stack; this smaller smoke has its own configuration and runner.
