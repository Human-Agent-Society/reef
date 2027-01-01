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

An AI agent is a harness and a model. Reef encompasses both. It records each model call and the feedback on it, such as
a test result, a grader score or a user rating.

From that feedback it trains a new version of the model weights or of the harness (its prompts, rules and skills), and
serves the version you choose while the agent keeps running.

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

You need [uv](https://docs.astral.sh/uv/) (it downloads Python 3.12 if needed), `git-lfs` (`brew install git-lfs`
or `apt install git-lfs`), and an OpenAI API key or [Ollama](https://ollama.com) (`--provider ollama`, no key).
No GPU. Start Reef in front of the model:

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git && cd reef
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -e .
export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
reef serve --provider openai
```

In a second terminal, with the same `REEF_TOKEN`, create a scenario with its model and wait until it serves. With
Ollama, name a pulled model:

```bash
H="Authorization: Bearer $REEF_TOKEN"
curl http://127.0.0.1:8900/reef/scenarios -H "$H" -H "content-type: application/json" \
  -d '{"name": "hello", "model": "gpt-4o-mini"}'
until curl -fsS http://127.0.0.1:8900/reef/scenarios/hello/inference/status -H "$H" | grep -q '"state": "ready"'
do sleep 1; done
```

If the wait does not end, run the status request alone: with `"state": "failed"`, `error` says why.

Call the model through Reef. The command shows the response and keeps its header `x-reef-agent-record-id`, the
**receipt** of the call, in `RECEIPT`:

```bash
RECEIPT=$(curl -sS -i http://127.0.0.1:8900/v1/chat/completions -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' \
  | tee /dev/stderr | awk 'tolower($1) == "x-reef-agent-record-id:" {print $2}' | tr -d '\r')
```

Report on the call with its receipt, and read what Reef recorded:

```bash
curl http://127.0.0.1:8900/reef/report -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d "{\"score\": 1.0, \"references\": [\"$RECEIPT\"]}"
curl http://127.0.0.1:8900/reef/scenarios/hello/records -H "$H"
```

You see two records: the call, and your report linked to it by the receipt. These are their main fields:

```json
{"scenario": "hello", "records": [
  {"agent_record_id": "b6eaa1721368498aa363f062b38991c2", "request_type": "inference", "score": null},
  {"agent_record_id": "0c1f6f0e7d5b4a2e9a3b8c7d6e5f4a3b", "request_type": "report", "score": 1.0,
   "references": ["b6eaa1721368498aa363f062b38991c2"]}
]}
```

The scenario has no recipe, so Reef trains nothing yet. [Quickstart](docs/getting-started/quickstart.rst) explains
each step; to train, continue with [Use Reef](docs/user-guide/use-reef.rst).

## 📰 News

- **2026-11:** We are refactoring Reef to a control plane + workers architecture. Some recipes and examples can fail on `main` until the refactor is complete. If a recipe fails, please [open an issue](https://github.com/Human-Agent-Society/reef/issues/new/choose).
- **2026-11:** A scenario can split its traffic across its served artifacts [#1227](https://github.com/Human-Agent-Society/reef/pull/1227), also through [Semantic Router](https://github.com/vllm-project/semantic-router) [#859](https://github.com/Human-Agent-Society/reef/pull/859). The new `python` harness adapter evolves a Python program [#1242](https://github.com/Human-Agent-Society/reef/pull/1242).
- **2026-10:** Tinker runs as a training component [#901](https://github.com/Human-Agent-Society/reef/pull/901). Episodes and agents can run in Modal Sandboxes [#942](https://github.com/Human-Agent-Society/reef/pull/942). The artifact repository can live on Hugging Face [#1003](https://github.com/Human-Agent-Society/reef/pull/1003). New algorithm: [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) [#683](https://github.com/Human-Agent-Society/reef/pull/683).
- **2026-09:** [`reef-infra` v0.1.0](https://github.com/Human-Agent-Society/reef/releases/tag/v0.1.0) is on PyPI. New algorithms: [GEPA](recipes/gepa/README.md), [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/), [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/) and [Meta-Harness](recipes/meta_harness/README.md). Reef serves the OpenAI Responses API at `/v1/responses` [#528](https://github.com/Human-Agent-Society/reef/pull/528).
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
| **1&nbsp;·&nbsp;Inference** | Serve agent requests and record each call and its feedback. | [`inference/api/`](reef/inference/api) — model requests and streaming<br>[`control/api/`](reef/control/api) — interaction records<br>[`inference/`](reef/inference) — inference and artifact updates |
| **2&nbsp;·&nbsp;Sample** | Turn reports and the calls they reference into training samples. | [`storage/scenario/records.py`](reef/storage/scenario/records.py) — stored interactions and feedback<br>[`samples/`](reef/samples) — samples from reports and calls |
| **3&nbsp;·&nbsp;Train** | Train new weights or a new harness from the samples. | [`control/recipe/`](reef/control/recipe) — the rounds of a recipe<br>[`train/`](reef/train) — training backends and training jobs |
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

To train, Reef reads two more things. The deployment file (`serve.yaml`) says what Reef runs: the GPUs, the training
backend and the storage. The recipe says how one scenario learns; you start it on a scenario while Reef runs.
[How Reef works](docs/getting-started/concepts.rst) explains these ideas in five minutes.

A recipe is a directory with a manifest, an image and a script. Reef runs the script in rounds, each in a Docker
container. This is the smallest one, [`minimal`](recipes/minimal/README.md), which trains on the runs that pass your
check:

```text
minimal/recipe/
  recipe.yml       the manifest: the script, its config, and what it may do
  environment/
    Dockerfile     the image of each round
  src/
    run.py         the script of each round: reads reports, trains, proposes versions
```

[The recipe format](docs/user-guide/recipes/recipe-directory.rst) explains each file, and
[How a recipe talks to Reef](docs/user-guide/recipes/recipe-protocol.rst) shows what a script can call.
The catalog of the recipes is further down on this page.

To run `minimal`, you need two GPUs and the
[Reef GPU image](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training), with
[access to Docker](docs/getting-started/installation.rst#run-recipe-rounds-from-the-image). In the image's shell, start
Reef with the deployment file [`examples/slime/serve.yaml`](recipes/minimal/examples/slime/serve.yaml).
`REEF_MINIMAL_STATE_DIR` is the directory of its state, logs and checkpoints:

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
reef serve -c recipes/minimal/examples/slime/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

The two flags are for Linux, where the container of a round does not reach a Reef that listens on `127.0.0.1`: the
second address is that of Docker's bridge. Other machines may then reach Reef, and the token opens every route. So the
first lines make a random token, in a file that only you can read. With Docker Desktop, leave out the two flags.

In a second terminal, when `/healthz` answers, run the recipe on the scenario `demo`, which serves and trains the
model of `--model`:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
curl -f http://127.0.0.1:8900/healthz          # the Reef server is up
reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
  --config @recipes/minimal/examples/slime/config.json
```

[Use Reef](docs/user-guide/use-reef.rst) runs this example through the whole loop, on two GPUs or with a Tinker key:
start Reef, run the recipe, call the model, report on each run, and see a new version serve.

### Evolve a harness instead

To improve a coding agent's skills and rules with a model API, Docker and no GPU, use a harness recipe. It keeps the
harness as a tree of text files.

A harness recipe writes a new tree from the agent's runs, and can run the real agent on tasks to score it. A tree that
wins becomes a version that any client can pull.

[Evolve a harness](docs/user-guide/evolve-your-harness.rst) explains one of them, GEPA. Its example evolves the rules of
a pi agent on AIME problems. Set `REEF_UPSTREAM_URL` to the address of your model endpoint, without `/v1`:

```bash
uv pip install datasets
PYTHONPATH="$PWD" python recipes/gepa/examples/aime/tasks.py recipes/gepa/work/aime
export REEF_TOKEN=reef-local REEF_UPSTREAM_URL=https://api.openai.com REEF_UPSTREAM_API_KEY=sk-... GEPA_MODEL=gpt-4o-mini
reef serve -c recipes/gepa/examples/aime/serve.yaml
```

The second command downloads the problems and writes them as tasks. The
[example's README](recipes/gepa/examples/aime/README.md) gives the change for Linux and the other commands: create
the scenario, upload the tasks, and start the recipe.

`GET /reef/harness` serves the published tree for the deployment's adapter. The files hold no endpoint, key or model: a
client writes them where the agent reads them, and points the harness's model calls at Reef ([Connect an
agent](docs/user-guide/connect-an-agent.rst)).

Write the tree outside the agent's project: a session can write files in its project, so a tree there could change what
the next session runs.

## 📚 Recipes and examples

A scenario learns with a **recipe** and, for weights, a **training algorithm**. The recipe decides which reports train,
when a job starts, and which version serves. The algorithm is the loss that trains each job. Each algorithm below is a
built-in of its training backend and ships with `reef-infra`. The recipe names it, such as `sft`.

- Weight recipes need the GPU training stack or Tinker. Harness recipes need a model endpoint and no GPU. The rounds of
  a recipe run in Docker by default.
- The recipes and the examples are in the [`recipes/`](recipes/) cookbook of this repository, and do not ship in the
  wheel. The [full catalog](https://reefinfra.ai/docs/user-guide/recipes/) lists every recipe and algorithm, the beta
  ones included.
- To [write a recipe](docs/developer-guide/write-a-recipe.rst), copy [`recipes/minimal/`](recipes/minimal/).
  You can also [write an algorithm](docs/developer-guide/write-an-algorithm.rst).

**Recipes**

Each one is a recipe directory. The algorithms `sao`, `sdft`, `sdpo` and `opd` below each have a recipe of the same name.

| Recipe | Task type | What the recipe decides | Algorithm |
|---|---|---|---|
| [minimal](recipes/minimal/README.md) | Every task type | A round trains on the reported runs that pass your check, and the next round serves the new version. | `sft` |
| [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/) | Open-ended discovery | The scored attempts at one problem form a grid of groups. One complete grid is one job. | `tttd` |
| [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | Online learning from usage | A judge model scores each turn from what follows it. Each judged turn is one sample. | `openclawrl` |
| [Meta-Harness](recipes/meta_harness/README.md) | Offline tasks with a known answer | For a harness. A model reads the whole search and writes one new harness tree, code included. The tree serves when its mean score on your tasks is higher. | None: its script runs the search |
| [GEPA](recipes/gepa/README.md) | Offline tasks with a known answer | For a harness. In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness serves when its mean score on your tasks is higher. | None: its script runs the search |
| [ACE](recipes/ace/README.md) | Online learning from usage | For a harness. Each round writes lessons from reported sessions into a playbook in the harness rules. | None: its script learns |
| [ReasoningBank](recipes/reasoning_bank/README.md) | Online learning from usage | For a harness. Each round writes memory items from finished runs, served as harness skills. | None: its script learns |
| [SkillLibrary](recipes/skill_library/README.md) | Online learning from usage | For a harness. Each round learns procedural skills from scored runs. A skill from a failed run must improve the score on a replay of the same task. | None: its script learns |

**Algorithms**

| Algorithm | Backend | Task type | Trains | Example and measured results |
|---|---|---|---|---|
| `sft` | Slime, Tinker | Every task type | Weights, on runs that passed a check, target responses or whole conversations | [minimal](recipes/minimal/README.md) |
| `tttd` | Slime, Tinker | Open-ended discovery | Weights (LoRA) | [TTT-Discover](recipes/tttd/README.md): [circle packing and Erdős minimum overlap](recipes/tttd/examples/tttd/README.md#formal-8x64-results); [Guidance-TTT](recipes/tttd/examples/guidance_ttt/README.md): [TriMul](recipes/tttd/examples/guidance_ttt/results/README.md) |
| `sao` | Slime | Offline tasks with a known answer | Weights | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/): [IMOAnswerBench](recipes/sao/examples/imo_answerbench/README.md#results) |
| `sdft` | Slime | Offline tasks with a known answer | Weights | [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/): [ToolAlpaca](recipes/sdft/examples/skill_stream/README.md#results) |
| `sdpo` | Slime | Offline tasks with a known answer | Weights | [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/): [SciKnowEval](recipes/sdpo/examples/sciknoweval/README.md#results) |
| `opd` | Slime | Offline tasks with a known answer | Weights | [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/): [AIME 2024](recipes/opd/examples/math/README.md#results) |
| `openclawrl` | Slime | Online learning from usage | Weights | [OpenClaw-RL](recipes/openclawrl/README.md): [GSM8K with a simulated student user](recipes/openclawrl/examples/openclawrl/README.md#results) |

The task types:

- **Open-ended discovery**: repeated attempts at one hard problem with a measurable objective and no known answer.
- **Offline tasks with a known answer**: independent tasks from a fixed set, each with a reference answer.
- **Online learning from usage**: sessions with a user, where the interaction itself is the signal.

[`recipes/basic/`](recipes/basic/) is the simplest recipe: it reads reports and trains nothing. Each results page gives
its task, evaluation setup, measurements and limits.

## 📐 Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Reef architecture: your agent calls the model through Reef inference, which records each call, and reports each run. A recipe learns from these records in rounds: its script picks runs and starts a job, or edits the harness; the algorithm, a built-in of the training backend, trains the job; and its tests pick the candidate that serves, or none." width="1200">
</picture>
</div>

The figure shows one round of a recipe. A recipe is a directory: its script `src` picks the runs and starts the job, and
its optional `tests` pick the candidate that serves. Without tests, the last candidate of the round serves.

## 📖 Learn more

Read [How Reef works](docs/getting-started/concepts.rst) first. Then six guides cover Reef from the first call to
production:

1. [Use Reef](docs/user-guide/use-reef.rst): one workload through the whole loop, from a model call to a trained version that serves.
2. [Write a recipe](docs/developer-guide/write-a-recipe.rst): define your own recipe directory: its manifest, its image and the script of its rounds.
3. [Evolve a model](docs/user-guide/evolve-your-model.rst): a weight recipe directory, with the SDFT recipe: its rounds, the samples that Reef makes of a demonstration, and the `sdft` loss.
4. [Evolve a harness](docs/user-guide/evolve-your-harness.rst): a harness recipe directory, with the GEPA recipe: its rounds, its search and its evaluations.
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
