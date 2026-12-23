# Basic example

The smallest example: one Harbor task, a harness that asks Reef for the answer, and a report of the verifier's
reward. Copy it to start a new example ([How to write a new recipe or example](../AGENTS.md#a-new-example)).

- **You will:** run one task through Reef, and see Reef record the model call and the report.
- **You need:** the Reef environment of this checkout, Docker for Harbor's verifier, and a key for the provider in
  `external-provider.yaml` (`gpt-4o` at `https://api.openai.com`; edit the file for another provider).

## Run it

```bash
pip install -e recipes/basic
export REEF_UPSTREAM_API_KEY=sk-...
recipes/basic/run.sh
```

`run.sh` starts `reef serve` with `external-provider.yaml` and its state in `work/`, waits for `/healthz`, and runs
`run.py`. `run.py` prints `rollout reward: ...`. The service log is `work/reef.log`.

### With a local model

[`local-sglang.yaml`](local-sglang.yaml) is the same record-only deployment on a local SGLang engine, which needs a GPU.
`run.sh` does not use it, so start the two parts yourself:

1. Set `MODEL` in `run.py` to a Hugging Face repository or a model directory, such as `Qwen/Qwen2.5-7B-Instruct`.
2. Start Reef. The harness always sends the token `reef-local`, so let Reef listen on this machine only:

   ```bash
   export REEF_TOKEN=reef-local
   reef serve -c recipes/basic/local-sglang.yaml --reef.host 127.0.0.1
   ```

3. When `/healthz` answers, run `python recipes/basic/run.py` in a second terminal.

The engine starts with that model when the scenario first serves, and serves only that model.

## How it works

The task asks for `17 * 23` in `/workspace/answer.txt`. The verifier writes reward 1 for `391`, else 0.

The harness creates the scenario `basic-arithmetic` with `run.py`'s `MODEL`: neither deployment file names a model.
It sends the task to Reef's `/v1/chat/completions` in that scenario, and writes the answer.
Then it posts the reward as a report that references the receipt. The example mounts no recipe on its scenario, so
the scenario only records: Reef keeps the call and the report, and trains nothing.

## Files

```text
basic/
  harbor/                  the task: instruction.md, task.toml, environment/Dockerfile, tests/test.sh
  harness/
    __init__.py            exports HarborAgent lazily
    agent.py               HarborAgent: one model call through Reef, then the report of the verifier's reward
    report.py              post_report: the verifier's reward as a Reef report
  external-provider.yaml   a record-only deployment that proxies to an HTTP provider
  local-sglang.yaml        a record-only deployment on a local SGLang engine
  run.py                   runs the task once through reef-eval
  run.sh                   starts Reef, then runs run.py
  pyproject.toml           makes harness/ importable
```

The tests are [`test_example_startup.py`](../../tests/contributing/test_example_startup.py) and
[`test_example_entrypoints.py`](../../tests/contributing/test_example_entrypoints.py) in `tests/contributing/`.
