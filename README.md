<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/reef-logo-dark.svg">
  <img src="docs/assets/reef-logo-light.svg" alt="Reef" width="220">
</picture>

<h3>Infrastructure for continually self‑improving agents</h3>

[![CI](https://github.com/Human-Agent-Society/reef/actions/workflows/ci.yml/badge.svg)](https://github.com/Human-Agent-Society/reef/actions/workflows/ci.yml)
[![PyPI package: reef-infra](https://img.shields.io/pypi/v/reef-infra?label=PyPI%3A%20reef-infra&logo=pypi&logoColor=white)](https://pypi.org/project/reef-infra/)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

<a href="https://trendshift.io/repositories/204783?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-204783" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/204783/daily?language=Python" alt="Human-Agent-Society%2Freef | Trendshift" width="250" height="55"/></a>

English | [中文](README.zh.md)

<div align="left">

Reef sits between your agent and its model. It records each model call and the feedback on it, such as a test result, a
grader score or a user rating.

From that feedback it trains a new version of the model weights or of the agent's harness (its prompts, rules and
skills), and serves the version you choose while the agent keeps running.

**Who it is for:** people who build or study agents and want them to improve from their own use. Train weights on
your GPUs with Slime and SGLang or on Tinker, or evolve a harness with only a model API.

</div>

**🚀 [Get started](docs/getting-started/intro.rst) |
🗺️ [Roadmap](https://github.com/Human-Agent-Society/reef/issues/25) |
🗓️ [Office Hours](https://github.com/Human-Agent-Society/reef/issues/818) |
📣 [Launch post](https://x.com/ao_qu18465/status/2094867930081337730) |
💬 [Join Discord](https://discord.gg/5y8e5f937k) |
📱 [Join WeChat Group](docs/community/wechat.md)**

</div>

## ⚡ See it work in five minutes

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), `git-lfs`, and an OpenAI API key or
[Ollama](https://ollama.com) (`--model ollama/<model>`, no key). No GPU. Start Reef in front of the model:

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git && cd reef
uv venv && source .venv/bin/activate && uv pip install -e .
export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
reef serve --model openai/gpt-4o-mini
```

In a second terminal, with the same `REEF_TOKEN`, create a scenario and call the model through Reef:

```bash
H="Authorization: Bearer $REEF_TOKEN"
curl http://127.0.0.1:8900/reef/scenarios -H "$H" -H "content-type: application/json" -d '{"name": "hello"}'
curl -i http://127.0.0.1:8900/v1/chat/completions -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}'
```

The response header `x-reef-agent-record-id` is the **receipt** of the call. If the answer is `inference_starting`,
send the call again a second later. Report on the call with its receipt, and read what Reef recorded:

```bash
curl http://127.0.0.1:8900/reef/report -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"score": 1.0, "references": ["<the receipt>"]}'
curl http://127.0.0.1:8900/reef/scenarios/hello/records -H "$H"
```

You see two records: the call, and your report linked to it by the receipt. The scenario mounts no recipe, so Reef
trains nothing yet. [Quickstart](docs/getting-started/quickstart.rst) explains each step; to train, continue with
Using Reef.

## 📰 News

- **2026-11:** We are refactoring Reef to a control plane + workers architecture. Some recipes and examples can fail on `main` until the refactor is complete. If a recipe fails, please [open an issue](https://github.com/Human-Agent-Society/reef/issues/new/choose).
- **2026-11:** A scenario can split its traffic across its served artifacts [#1227](https://github.com/Human-Agent-Society/reef/pull/1227), also through [Semantic Router](https://github.com/vllm-project/semantic-router) [#859](https://github.com/Human-Agent-Society/reef/pull/859). The new `python` harness adapter evolves a Python program [#1242](https://github.com/Human-Agent-Society/reef/pull/1242).
- **2026-10:** Tinker runs as a training component [#901](https://github.com/Human-Agent-Society/reef/pull/901). Episodes and agents can run in Modal Sandboxes [#942](https://github.com/Human-Agent-Society/reef/pull/942). The artifact repository can live on Hugging Face [#1003](https://github.com/Human-Agent-Society/reef/pull/1003). New recipe: [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) [#683](https://github.com/Human-Agent-Society/reef/pull/683).
- **2026-09:** [`reef-infra` v0.1.0](https://github.com/Human-Agent-Society/reef/releases/tag/v0.1.0) is on PyPI. New recipes: [GEPA](recipes/gepa/README.md), [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/), [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/) and [Meta-Harness](recipes/meta_harness/README.md). Reef serves the OpenAI Responses API at `/v1/responses` [#528](https://github.com/Human-Agent-Society/reef/pull/528).
- **2026-08:** Reef is open source. Read the [launch post](https://x.com/ao_qu18465/status/2094867930081337730).

## 🎯 When to use Reef

Use Reef when you want your agent to keep improving from the way people use it.

| Your goal | Learning path | What you need |
|---|---|---|
| A model that keeps getting better at your work | Model weight training | A trainable model, a supported GPU stack or Tinker, and feedback your recipe can use |
| A harness that improves itself | Harness optimization | A model endpoint, representative tasks and an evaluator; no training GPUs |
| Scientific discovery | Test-time training | An execution environment, a correctness checker and a measurable objective |

## 🧩 How Reef fits your stack

| Ability | Inference engine (vLLM, SGLang, …) | RL training framework (Slime, veRL, AReaL, …) | **Reef** |
|---|:---:|:---:|:---:|
| Serves live traffic | ✅ | ❌ | ✅ |
| Trains weights | ❌ | ✅ | ✅ |
| Version management | ❌ | ❌ | ✅ |
| Stays live through updates | ❌ | ❌ | ✅ |
| Evolves beyond weights (skills, harness) | ❌ | ❌ | ✅ |

## 🔄 How it works

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/loop-animation-dark.svg">
  <img src="docs/assets/loop-animation-light.svg" alt="The loop of Reef: inference serves requests and records them with their feedback; sample turns reports into training samples; train makes new weights or a new harness; evaluate decides whether the new version serves." width="76%">
</picture>
</div>

Each learning cycle has four steps:

| Step | What happens | Where it lives |
|---|---|---|
| **1&nbsp;·&nbsp;Inference** | Serve agent requests and record each call and its feedback. | [`api/`](reef/api) — agent requests and interaction records<br>[`inference/`](reef/inference) — inference and artifact updates |
| **2&nbsp;·&nbsp;Sample** | Turn reports and the calls they reference into training samples. | [`storage/scenario/records.py`](reef/storage/scenario/records.py) — stored interactions and feedback<br>[`samples/`](reef/samples) — feedback matching, eligibility, and samples |
| **3&nbsp;·&nbsp;Train** | Train new weights or a new harness from the samples. | [`recipe/`](reef/recipe) — recipe integration<br>[`train/`](reef/train) — the training pipeline, job data, and training jobs |
| **4&nbsp;·&nbsp;Evaluate** | Decide whether the new version serves, and keep every version. | [`evaluation/`](reef/evaluation) — candidate evaluation<br>[`artifact/`](reef/artifact) — version history and snapshot components |

## 📦 Installation

> 💡 **Note**
>
> Reef's artifacts and checkpoints need the `git-lfs` system package. Reef initializes Git LFS for its artifact
> repositories.

We recommend [uv](https://docs.astral.sh/uv/). The commands below use it.

### From source

Install Reef from a checkout. The docs and the examples below run the recipes of the checkout. `uv` downloads Python
3.12 if the host does not have it.

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git
cd reef
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
python3 -c "import reef; print(reef.__version__)"
```

Activate the environment (`source .venv/bin/activate`) in each new terminal that runs `reef` or `python`. To train
weights with Slime, use the
[Reef GPU image](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training).

### From PyPI

The PyPI release predates these docs, and has no recipes or examples.

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install reef-infra
python3 -c "import reef; print(reef.__version__)"
```

## 🔧 Using Reef

You start a deployment, mount a recipe on a scenario, call the model through Reef and report on each run. Reef then
trains a new version and serves it. [How Reef works](docs/getting-started/concepts.rst) explains these ideas in five
minutes.

This walkthrough trains model weights with the SAO recipe (arXiv:2607.07508), on the GPUs that
[Evolve a model](docs/user-guide/evolve-your-model.rst) lists. Run every command inside the
[Reef GPU image](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training).

### 1. Start a deployment

The deployment file (`serve.yaml`) sets the model, the training backend and the storage. `reef serve` reads it once,
at startup. In the first terminal, start Reef. It stays in the foreground:

```bash
export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export REEF_TOKEN="reef-local"

reef serve -c recipes/sao/examples/imo_answerbench/serve.yaml \
  --inference.model-path "$MODEL_PATH" \
  --reef.port "8900"
```

### 2. Mount a recipe

The recipe file (`recipe.yaml`) sets how one scenario learns. A scenario that mounts no recipe keeps its records
and trains nothing.

Open a second terminal in the image (`docker exec -it reef-gpu bash`). When `/healthz` answers, create the scenario
`hello-reef` and mount the SAO recipe on it:

```bash
export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export REEF_TOKEN="reef-local"

curl -f http://127.0.0.1:8900/healthz          # the Reef server is up
reef scenario mount hello-reef recipes/sao/examples/imo_answerbench/recipe.yaml
```

### 3. Call the model and report

Send model calls through Reef as you would to the provider. `/v1/chat/completions`, `/v1/responses` and
`/v1/messages` take the provider's own request body. Each request names its scenario in the `x-reef-scenario`
header.

Reef adds the response header `x-reef-agent-record-id`. Its value is the **receipt** of the call. Your report names
the receipts it grades, with a numeric `score`, a text or structured `feedback`, or both. The SAO recipe trains one
step on each eligible scored run.

This client waits until the scenario's model serves, makes one call, checks the answer and reports on it:

```python
import os
import time

import httpx

scenario = "hello-reef"
reef = httpx.Client(
    base_url="http://127.0.0.1:8900",
    headers={"Authorization": f"Bearer {os.environ['REEF_TOKEN']}", "x-reef-scenario": scenario},
    timeout=300,
)

# Create the scenario; a repeated request returns the existing scenario
reef.post("/reef/scenarios", json={"name": scenario}).raise_for_status()

# Wait until inference is ready for the scenario
deadline = time.monotonic() + 1800
while True:
    startup = reef.get(f"/reef/scenarios/{scenario}/inference/status")
    startup.raise_for_status()
    status = startup.json()
    if status["state"] == "ready":
        break
    if status["state"] == "failed":
        raise RuntimeError(f"Inference startup failed: {status['error']}")
    if time.monotonic() > deadline:
        raise TimeoutError(f"Inference is still {status['state']} after 30 minutes; read the Reef logs")
    time.sleep(1)

# Send a provider-compatible inference request
response = reef.post(
    "/v1/chat/completions",
    json={
        "model": os.environ["MODEL_PATH"],
        "messages": [{"role": "user", "content": "Return exactly: reef is ready"}],
    },
)

response.raise_for_status()
receipt = response.headers["x-reef-agent-record-id"]
answer = response.json()["choices"][0]["message"]["content"]

# Sending report about the inference
matched = answer.strip() == "reef is ready"

reef.post(
    "/reef/report",
    json={"score": float(matched), "feedback": "matched" if matched else "wrong answer", "references": [receipt]},
).raise_for_status()
```

Save it as `client.py`, and run `python client.py` in the second terminal.

Reef checks each report against the recipe's **report schema** ([`reef/core/reports/`](reef/core/reports)).

### 4. Watch it learn

When the recipe has enough reports, Reef submits a training job. When a checkpoint of the job passes evaluation,
Reef loads it as the new version. Later calls get the new version, without a restart of Reef. The response header
`x-reef-artifact-id` names the version that answered.

### Evolve a harness instead

To improve a coding agent's skills and rules with a model API and no GPU, use a harness recipe. It keeps the harness as
a tree of text files.

Each step edits a copy of the tree from the step's runs, and runs the real agent on tasks to evaluate the candidate. A
candidate that wins becomes a version that any client can pull.

[Evolve a harness](docs/user-guide/evolve-your-harness.rst) explains the GEPA recipe. Its example evolves the system
prompt of a pi agent on AIME problems, and needs the pi harness and an OpenAI API key:

```bash
cd recipes/gepa/examples/aime
uv pip install -e .
REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
export OPENAI_API_KEY=...
REEF_PI_BINARY=/path/to/pi ./run.sh
```

The dry run checks the pi version and the pinned AIME splits, and makes no model calls. The
[example's README](recipes/gepa/examples/aime/README.md) describes the run and its output.

`GET /reef/harness` serves the published tree for the deployment's adapter. The files hold no endpoint, key or model: a
client writes them where the agent reads them, and points the agent's model at Reef ([Connect an
agent](docs/user-guide/connect-an-agent.rst)).

Write the tree outside the agent's project: a session can write files in its project, so a tree there could change what
the next session runs.

## 📚 Recipes and examples

Pick a recipe by the **task type** of your workload and by **what it evolves**: model weights or the agent harness.
Weight recipes need the GPU training stack. Harness recipes need only a model endpoint.

- [SFT](https://reefinfra.ai/docs/user-guide/recipes/sft/) ships with `reef-infra`. It trains on demonstrations or
  imported examples, for every task type.
- The other recipes are in the [`recipes/`](recipes/) cookbook of this repository, and do not ship in the wheel.
  The [recipe catalog](https://reefinfra.ai/docs/user-guide/recipes/) gives the code and example of each.
- To write your own, start from [`recipes/minimal/`](recipes/minimal/) and read
  [Write a recipe](docs/developer-guide/write-a-recipe.rst).

| Task type | Task shape | Evolves the model | Evolves the harness | Standard benchmarks |
|---|---|---|---|---|
| Open-ended discovery | Repeated attempts at one hard problem with a measurable objective and no known answer | [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/), [Guidance-TTT](recipes/tttd/examples/guidance_ttt/README.md) | None yet | Measured: [TriMul](recipes/tttd/examples/guidance_ttt/results/README.md), [circle packing](recipes/tttd/examples/tttd/README.md#formal-8x64-results), [Erdős minimum overlap](recipes/tttd/examples/tttd/README.md#formal-8x64-results). |
| Offline tasks with a known answer | Independent tasks from a fixed set, each with a reference answer | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/), [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/), [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/), [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) | [GEPA](recipes/gepa/README.md), [Meta-Harness](recipes/meta_harness/README.md) | Measured: [IMOAnswerBench](recipes/sao/examples/imo_answerbench/README.md#results), [AIME 2024](recipes/opd/examples/math/README.md#results), [AIME 2025](recipes/gepa/examples/aime/README.md#the-validation-contract), [SciKnowEval](recipes/sdpo/examples/sciknoweval/README.md#results), [ToolAlpaca](recipes/sdft/examples/skill_stream/README.md#results), [Terminal-Bench](recipes/meta_harness/examples/terminal_bench/README.md#results). |
| Online learning from usage | Sessions with a user, where the interaction itself is the signal | [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | [ACE](recipes/ace/README.md), [ReasoningBank](recipes/reasoning_bank/README.md) | Measured: [GSM8K with a simulated student user](recipes/openclawrl/examples/openclawrl/README.md#results). |

[`recipes/basic/`](recipes/basic/) is the record-only starting stack, outside the catalog. Each results page gives
its task, evaluation setup, measurements and limits.

## 📐 Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Reef architecture: your agent calls the model through Reef inference, which records each call, and reports each run. The four classes of a recipe learn from them: the report type checks each report, the samples class turns reports and calls into samples and a job, the algorithm trains the job, and the evaluation accepts the candidate as the new version or keeps the current one serving." width="1200">
</picture>
</div>

## 📖 Learn more

Read [How Reef works](docs/getting-started/concepts.rst) first. Then six guides cover Reef from the first call to
production:

1. [Use Reef](docs/user-guide/use-reef.rst): one workload through the whole loop, from a model call to a trained version that serves.
2. [Write a recipe](docs/developer-guide/write-a-recipe.rst): define your own training method as four classes, each with a base class that says what to implement.
3. [Evolve a model](docs/user-guide/evolve-your-model.rst): the four classes of a weight recipe, with SDFT.
4. [Evolve a harness](docs/user-guide/evolve-your-harness.rst): the four classes of a harness recipe, with GEPA.
5. [Connect an agent](docs/user-guide/connect-an-agent.rst): any OpenAI-compatible client, the Python client, or a coding agent such as Claude Code, Codex, OpenCode or pi.
6. [Run Reef in production](docs/user-guide/production.rst): PostgreSQL, your GPUs or Tinker, sandboxes on E2B or Modal, and the interfaces that you can replace.

To look something up, use the [recipes](https://reefinfra.ai/docs/user-guide/recipes/), the [services](https://reefinfra.ai/docs/reference/services/), the [HTTP API](https://reefinfra.ai/docs/reference/http-api/), the [configuration](https://reefinfra.ai/docs/reference/configuration/) and the [glossary](https://reefinfra.ai/docs/reference/glossary/).

## 🤝 Community & Contributing

Working on continually self-improving agents?

- [Join Discord](https://discord.gg/5y8e5f937k) to share your recipes, ask implementation questions, and discuss new features.
- [Join the WeChat group](docs/community/wechat.md): the group is full, so add the assistant and it will invite you.
- Join the [GitHub Discussions](https://github.com/orgs/Human-Agent-Society/discussions) to ask questions, share ideas, and connect with the community.
- Start contributing with the [contribution guide](CONTRIBUTING.md).
- Propose designs through an [RFC issue](https://github.com/Human-Agent-Society/reef/issues/new?template=rfc.yml).
- Report suspected vulnerabilities privately by following the [security policy](SECURITY.md).

If Reef looks useful to you, please give it a ⭐ — it helps the community to discover and contribute to the project.


## 📚 Citation

If you use Reef in your research, please cite:

```bibtex
@misc{reef2026,
  title  = {Reef: Infrastructure for Continually Self-Improving Agents},
  author = {{Reef Contributors}},
  year   = {2026},
  url    = {https://github.com/Human-Agent-Society/reef}
}
```

Citation metadata is also available in [CITATION.cff](CITATION.cff).


## 👥 The Team

Reef brings together people exploring how agents can learn from experience and
improve over time. The people below help turn that idea into working infrastructure.

This list is non-exhaustive, with team members listed alphabetically by last name:

[Wenhao Chai](https://github.com/wenhaochai),
[Shuangrui Ding](https://github.com/Mark12Ding),
[Shiyi Zoe Du](https://github.com/zoedsy),
[Hao He](https://github.com/hehaodele),
[Haoze He](https://github.com/HectorHHZ),
[Chonghe Jiang](https://github.com/Chonghe-Jiang),
[Nan Jiang](https://github.com/nanjiangwill),
[Xuan Jiang](https://github.com/Xuan-1998),
[Xiaochen Li](https://github.com/SeuperHakkerJa),
[Paul Liang](https://github.com/pliang279),
[Bo Liu](https://github.com/Benjamin-eecs),
[Boyuan Long](https://github.com/BoyuanLong),
[Qiuyang Mang](https://github.com/joyemang33),
[Zhenting Qi](https://github.com/zhentingqi),
[Ao Qu](https://github.com/quao627),
[Mingruo Qu](https://github.com/workhardforcoding),
[Yihong Tang](https://github.com/YihongT),
[Zhaokai Wang](https://github.com/wzk1015),
[Xuezhi Yan](https://github.com/yanxz),
[Hanfei Yu](https://github.com/hanfeiyu),
[Haofei Yu](https://github.com/lwaekfjlk),
[Simon Yu](https://github.com/simonucl),
[Han Zheng](https://github.com/MikeZheng777),
[Kaichen Zhou](https://github.com/kaichen-z),
[Zijian Zhou](https://github.com/BobbyZhouZijian),
[Jiacheng Zhu](https://github.com/Jiacheng-Zhu-AIML),
[Dingyi Zhuang](https://github.com/ZhuangDingyi),
[Xinkai Zou](https://github.com/jayzou3773).


## ⭐ Star History

<a href="https://star-history.com/#Human-Agent-Society/reef&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=Human-Agent-Society/reef&type=date&legend=top-left&sealed_token=z8QelisjJA7wNSk0E_tcfZ8YzFIYY9czZQTvqRy51kdbOVVAvadCE0iKIhrM6qPqkxdDrdRUQOLxKLlazXbTU8-l5Oxj-pYCcAF-d2erPCw3RjKZ5dJXBFd2bgPhBu65TZVZxZReP9lznlTpnGvAynSWUsO1CjapS8nXUqALToFUAHraMIapsjhfWECk&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=Human-Agent-Society/reef&type=date&legend=top-left&sealed_token=z8QelisjJA7wNSk0E_tcfZ8YzFIYY9czZQTvqRy51kdbOVVAvadCE0iKIhrM6qPqkxdDrdRUQOLxKLlazXbTU8-l5Oxj-pYCcAF-d2erPCw3RjKZ5dJXBFd2bgPhBu65TZVZxZReP9lznlTpnGvAynSWUsO1CjapS8nXUqALToFUAHraMIapsjhfWECk" />
    <img alt="Reef Star History Chart" src="https://api.star-history.com/chart?repos=Human-Agent-Society/reef&type=date&legend=top-left&sealed_token=z8QelisjJA7wNSk0E_tcfZ8YzFIYY9czZQTvqRy51kdbOVVAvadCE0iKIhrM6qPqkxdDrdRUQOLxKLlazXbTU8-l5Oxj-pYCcAF-d2erPCw3RjKZ5dJXBFd2bgPhBu65TZVZxZReP9lznlTpnGvAynSWUsO1CjapS8nXUqALToFUAHraMIapsjhfWECk" />
  </picture>
</a>


## 🙏 Acknowledgements

We are particularly grateful to these projects which power important parts of Reef:

- [SGLang](https://github.com/sgl-project/sglang) — high-performance inference
- [slime](https://github.com/THUDM/slime) — model weight training
