<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/reef-logo-dark.svg">
  <img src="docs/assets/reef-logo-light.svg" alt="Reef" width="220">
</picture>

<h3>面向持续自我进化 Agent 的基础设施</h3>

[![CI](https://github.com/Human-Agent-Society/reef/actions/workflows/ci.yml/badge.svg)](https://github.com/Human-Agent-Society/reef/actions/workflows/ci.yml)
[![PyPI package: reef-infra](https://img.shields.io/pypi/v/reef-infra?label=PyPI%3A%20reef-infra&logo=pypi&logoColor=white)](https://pypi.org/project/reef-infra/)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

<a href="https://trendshift.io/repositories/204783?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-204783" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/204783/daily?language=Python" alt="Human-Agent-Society%2Freef | Trendshift" width="250" height="55"/></a>

[English](README.md) | 中文

<div align="left">

Reef 位于你的 Agent 和它的模型之间。它记录每一次模型调用，以及对这次调用的反馈，例如测试结果、评分器打分或用户评价。
Reef 根据这些反馈训练模型权重或 Agent harness（提示词、规则和技能）的新版本，并在 Agent 持续运行的同时上线你选择的版本。

**适用人群：** 构建或研究 Agent、希望 Agent 从自身使用中不断改进的人。你可以在自己的 GPU 上用 Slime 和 SGLang
或在 Tinker 上训练权重，也可以只用模型 API 进化 harness。

</div>

**🚀 [快速上手](docs/getting-started/intro.rst) |
🗺️ [路线图](https://github.com/Human-Agent-Society/reef/issues/25) |
🗓️ [Office Hours](https://github.com/Human-Agent-Society/reef/issues/818) |
📣 [发布文章](https://x.com/ao_qu18465/status/2094867930081337730) |
💬 [加入 Discord](https://discord.gg/5y8e5f937k) |
📱 [加入微信群](docs/community/wechat.md)**

</div>

## ⚡ 五分钟看到效果

你需要 Python 3.12 或更新版本、[uv](https://docs.astral.sh/uv/)、`git-lfs`，以及一个 OpenAI API key 或
[Ollama](https://ollama.com)（`--model ollama/<model>`，不需要 key）。不需要 GPU。把 Reef 启动在模型前面：

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git && cd reef
uv venv && source .venv/bin/activate && uv pip install -e .
export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
reef serve --model openai/gpt-4o-mini
```

在第二个终端中，使用同一个 `REEF_TOKEN`，创建一个 scenario，并通过 Reef 调用模型：

```bash
H="Authorization: Bearer $REEF_TOKEN"
curl http://127.0.0.1:8900/reef/scenarios -H "$H" -H "content-type: application/json" -d '{"name": "hello"}'
curl -i http://127.0.0.1:8900/v1/chat/completions -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}'
```

响应头 `x-reef-agent-record-id` 是这次调用的**回执**。如果返回 `inference_starting`，请一秒后再发一次。用回执对这次调用发送
report，然后查看 Reef 记录的内容：

```bash
curl http://127.0.0.1:8900/reef/report -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"score": 1.0, "references": ["<the receipt>"]}'
curl http://127.0.0.1:8900/reef/scenarios/hello/records -H "$H"
```

你会看到两条记录：这次调用，以及通过回执关联到它的 report。该 scenario 没有挂载 recipe，所以 Reef 暂时不训练。
[Quickstart](docs/getting-started/quickstart.rst) 逐步解释每一步；如需训练，请继续阅读“使用 Reef”。

## 📰 最新动态

- **2026-11：** 我们正在将 Reef 重构为 control plane + workers 架构。重构完成前，`main` 上的部分 recipe 和示例可能会失败。如果遇到失败的 recipe，请[提交 issue](https://github.com/Human-Agent-Society/reef/issues/new/choose)。
- **2026-11：** scenario 可以把流量分给它正在 serve 的多个 artifact [#1227](https://github.com/Human-Agent-Society/reef/pull/1227)，也可以通过 [Semantic Router](https://github.com/vllm-project/semantic-router) 分流 [#859](https://github.com/Human-Agent-Society/reef/pull/859)。新的 `python` harness adapter 可以进化一个 Python 程序 [#1242](https://github.com/Human-Agent-Society/reef/pull/1242)。
- **2026-10：** Tinker 作为训练组件运行 [#901](https://github.com/Human-Agent-Society/reef/pull/901)。episode 和 agent 可以在 Modal Sandbox 中运行 [#942](https://github.com/Human-Agent-Society/reef/pull/942)。artifact 仓库可以放在 Hugging Face 上 [#1003](https://github.com/Human-Agent-Society/reef/pull/1003)。新增 recipe：[OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) [#683](https://github.com/Human-Agent-Society/reef/pull/683)。
- **2026-09：** [`reef-infra` v0.1.0](https://github.com/Human-Agent-Society/reef/releases/tag/v0.1.0) 发布到 PyPI。新增 recipe：[GEPA](recipes/gepa/README.md)、[SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)、[SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/) 和 [Meta-Harness](recipes/meta_harness/README.md)。Reef 在 `/v1/responses` 提供 OpenAI Responses API [#528](https://github.com/Human-Agent-Society/reef/pull/528)。
- **2026-08：** Reef 开源。阅读[发布文章](https://x.com/ao_qu18465/status/2094867930081337730)。

## 🎯 何时使用 Reef

如果你希望 Agent 从人们使用它的方式中不断改进，就适合使用 Reef。

| 你的目标 | 学习路径 | 所需条件 |
|---|---|---|
| 一个在你的工作上越来越好的模型 | 模型权重训练 | 可训练模型、受支持的 GPU 栈或 Tinker，以及 recipe 可利用的反馈 |
| 一个能自我改进的 harness | Harness 优化 | 模型端点、有代表性的任务和评估器；无需训练 GPU |
| 科学发现 | 测试时训练 | 执行环境、正确性检查器和可度量的目标 |

## 🧩 Reef 在技术栈中的位置

| 能力 | 推理引擎（vLLM、SGLang…） | RL 训练框架（Slime、veRL、AReaL…） | **Reef** |
|---|:---:|:---:|:---:|
| 承接线上流量 | ✅ | ❌ | ✅ |
| 训练权重 | ❌ | ✅ | ✅ |
| 版本管理 | ❌ | ❌ | ✅ |
| 更新期间持续服务 | ❌ | ❌ | ✅ |
| 可进化权重以外的部分（技能、harness） | ❌ | ❌ | ✅ |

## 🔄 工作原理

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/loop-animation-dark.svg">
  <img src="docs/assets/loop-animation-light.svg" alt="Reef 的循环：inference 响应请求并记录调用和反馈；sample 把 report 变成训练样本；train 产出新的权重或 harness；evaluate 决定新版本是否上线。" width="76%">
</picture>
</div>

每个学习周期分为四步：

| 步骤 | 说明 | 对应模块 |
|---|---|---|
| **1&nbsp;·&nbsp;Inference** | 响应 Agent 请求，记录每次调用及其反馈。 | [`api/`](reef/api) — Agent 请求与交互记录<br>[`inference/`](reef/inference) — 推理与 artifact 更新 |
| **2&nbsp;·&nbsp;Sample** | 将 report 及其引用的调用变成训练样本。 | [`storage/scenario/records.py`](reef/storage/scenario/records.py) — 已存储的交互与反馈<br>[`samples/`](reef/samples) — 反馈匹配、条件判定与样本生成 |
| **3&nbsp;·&nbsp;Train** | 用样本训练新的权重或新的 harness。 | [`recipe/`](reef/recipe) — recipe 接入<br>[`train/`](reef/train) — 训练管线、训练任务数据（job data）与训练任务 |
| **4&nbsp;·&nbsp;Evaluate** | 决定新版本是否上线，并保留每个版本。 | [`evaluation/`](reef/evaluation) — 候选评估<br>[`artifact/`](reef/artifact) — 版本历史与 snapshot 组件 |

## 📦 安装

> 💡 **注意**
>
> Reef 的 artifact 和 checkpoint 依赖系统的 `git-lfs` 包。Reef 会为自身的 artifact 仓库初始化 Git LFS。

推荐使用 [uv](https://docs.astral.sh/uv/)，下文命令均基于 uv。

### 通过源码安装

从源码目录安装 Reef。文档和下文的示例都运行源码目录中的 recipe。如果主机没有 Python 3.12，`uv` 会自动下载。

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git
cd reef
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
python3 -c "import reef; print(reef.__version__)"
```

在每个运行 `reef` 或 `python` 的新终端中，先激活环境（`source .venv/bin/activate`）。如需用 Slime 训练权重，请使用
[Reef GPU 镜像](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training)。

### 通过 PyPI 安装

PyPI 上的版本早于这些文档，且不含 recipe 和示例。

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install reef-infra
python3 -c "import reef; print(reef.__version__)"
```

## 🔧 使用 Reef

你启动一个部署，在 scenario 上挂载 recipe，通过 Reef 调用模型，并为每次运行发送 report。随后 Reef 训练新版本并上线。
[Reef 如何工作](docs/getting-started/concepts.rst)用五分钟讲清这些概念。

本示例用 SAO recipe（arXiv:2607.07508）训练模型权重，使用[进化模型](docs/user-guide/evolve-your-model.rst)中列出的 GPU。
所有命令都在 [Reef GPU 镜像](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training)中运行。

### 1. 启动部署

部署文件（`serve.yaml`）设置模型、训练后端和存储。`reef serve` 在启动时读取它一次。在第一个终端中启动 Reef，它会保持在前台运行：

```bash
export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export REEF_TOKEN="reef-local"

reef serve -c recipes/sao/examples/imo_answerbench/serve.yaml \
  --inference.model-path "$MODEL_PATH" \
  --reef.port "8900"
```

### 2. 挂载 recipe

recipe 文件（`recipe.yaml`）设置一个 scenario 如何学习。没有挂载 recipe 的 scenario 只保存记录、不训练。

在镜像中打开第二个终端（`docker exec -it reef-gpu bash`）。`/healthz` 有响应后，创建 scenario `hello-reef` 并在其上挂载
SAO recipe：

```bash
export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export REEF_TOKEN="reef-local"

curl -f http://127.0.0.1:8900/healthz          # the Reef server is up
reef scenario mount hello-reef recipes/sao/examples/imo_answerbench/recipe.yaml
```

### 3. 调用模型并发送 report

像调用模型提供商一样，通过 Reef 发送模型调用。`/v1/chat/completions`、`/v1/responses` 和 `/v1/messages`
直接接收相应提供商的请求体。每个请求在 `x-reef-scenario` 请求头中指明它的 scenario。

Reef 会添加响应头 `x-reef-agent-record-id`，其值是这次调用的**回执**。你的 report 指明它评估的回执，并带有数值
`score`、文本或结构化的 `feedback`，或者两者都有。SAO recipe 对每条符合条件的带分运行训练一步。

下面的客户端等待该 scenario 的模型可用，发送一次调用，检查答案并发送 report：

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

把它保存为 `client.py`，然后在第二个终端中运行 `python client.py`。

Reef 按 recipe 的**上报 schema** 校验每条 report（[`reef/core/reports/`](reef/core/reports)）。

### 4. 观察学习

recipe 收到足够的 report 后，Reef 提交一个训练任务。任务的检查点通过评估后，Reef 将其作为新版本加载。之后的调用直接使用新版本，
无需重启 Reef。响应头 `x-reef-artifact-id` 指明回答所用的版本。

### 改为进化 harness

如果想只用模型 API、不用 GPU 改进编码 agent 的技能和规则，请使用 harness recipe。它把 harness 保存为一个文本文件 tree。
每一步根据该步的运行记录修改 tree 的副本，并让真实的 agent 运行任务来评估候选版本。胜出的候选成为任何客户端都能拉取的版本。

[进化 harness](docs/user-guide/evolve-your-harness.rst) 讲解 GEPA recipe。它的示例在 AIME 题目上进化一个 pi agent
的系统提示词，需要 pi harness 和 OpenAI API key：

```bash
cd recipes/gepa/examples/aime
uv pip install -e .
REEF_PI_BINARY=/path/to/pi ./run.sh --dry-run
export OPENAI_API_KEY=...
REEF_PI_BINARY=/path/to/pi ./run.sh
```

dry run 检查 pi 的版本和固定的 AIME 数据划分，不调用模型。[示例的 README](recipes/gepa/examples/aime/README.md)
说明了运行过程和输出。

`GET /reef/harness` 提供按部署的 adapter 渲染的已发布 tree。这些文件不含端点、密钥或模型：客户端把它们写到 agent
读取的位置，并把 agent 的模型指向 Reef（见[接入 agent](docs/user-guide/connect-an-agent.rst)）。请把 tree 写到 agent
的项目之外：会话能写自己项目里的文件，放在项目里的 tree 可能改变下一次会话运行的内容。

## 📚 Recipes 与示例

根据工作负载的**任务类型**和**进化的对象**（模型权重或 Agent harness）选择 recipe。进化权重的 recipe 需要 GPU
训练栈，harness recipe 只需要一个模型端点。

- [SFT](https://reefinfra.ai/docs/user-guide/recipes/sft/) 随 `reef-infra` 提供，在 demonstration 或导入的样例上训练，
  适用于所有任务类型。
- 其他 recipe 位于本仓库的 [`recipes/`](recipes/) cookbook 中，不随 wheel 发布。
  [Recipe 目录](https://reefinfra.ai/docs/user-guide/recipes/)列出了每个 recipe 的代码和示例。
- 如需编写自己的 recipe，请从 [`recipes/minimal/`](recipes/minimal/) 开始，并阅读
  [编写 recipe](docs/developer-guide/write-a-recipe.rst)。

| 任务类型 | 任务形状 | 进化模型 | 进化 harness | 标准 benchmark |
|---|---|---|---|---|
| 开放式发现 | 对一个有可度量目标、没有已知答案的难题反复尝试 | [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/)、[Guidance-TTT](recipes/tttd/examples/guidance_ttt/README.md) | 暂无 | 已测：[TriMul](recipes/tttd/examples/guidance_ttt/results/README.md)、[圆填充](recipes/tttd/examples/tttd/README.md#formal-8x64-results)、[Erdős 最小重叠](recipes/tttd/examples/tttd/README.md#formal-8x64-results)。 |
| 有已知答案的离线任务 | 来自固定集合的独立任务，每个都有参考答案 | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/)、[SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)、[SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/)、[OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) | [GEPA](recipes/gepa/README.md)、[Meta-Harness](recipes/meta_harness/README.md) | 已测：[IMOAnswerBench](recipes/sao/examples/imo_answerbench/README.md#results)、[AIME 2024](recipes/opd/examples/math/README.md#results)、[AIME 2025](recipes/gepa/examples/aime/README.md#the-validation-contract)、[SciKnowEval](recipes/sdpo/examples/sciknoweval/README.md#results)、[ToolAlpaca](recipes/sdft/examples/skill_stream/README.md#results)、[Terminal-Bench](recipes/meta_harness/examples/terminal_bench/README.md#results)。 |
| 从使用中在线学习 | 与用户的会话，交互本身就是信号 | [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | [ACE](recipes/ace/README.md)、[ReasoningBank](recipes/reasoning_bank/README.md) | 已测：[GSM8K 与模拟学生用户](recipes/openclawrl/examples/openclawrl/README.md#results)。 |

[`recipes/basic/`](recipes/basic/) 是只记录、不学习的起始栈，不在目录之内。每个结果页面都会说明任务、评估设置、测量结果和局限性。

## 📐 架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Reef 架构：你的 agent 通过 Reef 的推理服务调用模型，推理服务记录每次调用；agent 为每次运行发送 report。recipe 的四个类从中学习：report 类型检查每条 report，samples 类把 report 和调用变成样本和一个 job，algorithm 训练这个 job，evaluation 决定候选成为新版本，或者让当前版本继续服务。" width="1200">
</picture>
</div>

## 📖 进一步了解

请先阅读 [Reef 如何工作](docs/getting-started/concepts.rst)。然后，六篇核心指南覆盖从第一次调用到生产部署：

1. [使用 Reef](docs/user-guide/use-reef.rst)：一个工作负载走完整个循环，从一次模型调用到训练出并上线的新版本。
2. [编写 recipe](docs/developer-guide/write-a-recipe.rst)：把你自己的训练方法定义为四个类，每个类有一个基类，基类规定要实现什么。
3. [进化模型](docs/user-guide/evolve-your-model.rst)：以 SDFT 为例，讲一个权重 recipe 的四个类。
4. [进化 harness](docs/user-guide/evolve-your-harness.rst)：以 GEPA 为例，讲一个 harness recipe 的四个类。
5. [接入 agent](docs/user-guide/connect-an-agent.rst)：任意 OpenAI 兼容客户端、Python 客户端，或 Claude Code、Codex、OpenCode、pi 等 coding agent。
6. [在生产环境运行 Reef](docs/user-guide/production.rst)：PostgreSQL、自己的 GPU 或 Tinker、E2B 或 Modal 上的沙箱，以及可以替换的接口。

查阅参考：[Recipes](https://reefinfra.ai/docs/user-guide/recipes/)、[服务](https://reefinfra.ai/docs/reference/services/)、[HTTP API](https://reefinfra.ai/docs/reference/http-api/)、[配置](https://reefinfra.ai/docs/reference/configuration/)和[术语表](https://reefinfra.ai/docs/reference/glossary/)。

## 🤝 社区与贡献

你是否也在研究持续自我进化的 Agent？

- 加入 [Discord](https://discord.gg/5y8e5f937k)，分享 recipe、交流实现细节、讨论新功能。
- [加入微信群](docs/community/wechat.md)：群已满，扫码添加小助手拉你进群。
- 在 [GitHub Discussions](https://github.com/orgs/Human-Agent-Society/discussions) 提问、分享想法、与社区交流。
- 参与开发请从[贡献指南](CONTRIBUTING.md)开始。
- 设计方案请通过 [RFC issue](https://github.com/Human-Agent-Society/reef/issues/new?template=rfc.yml) 提出。
- 发现疑似漏洞请按[安全策略](SECURITY.md)私下反馈。

如果 Reef 对你有帮助，欢迎点个 Star ⭐，让更多人发现并参与进来。


## 📚 引用

如果你在研究中使用 Reef，请引用：

```bibtex
@misc{reef2026,
  title  = {Reef: Infrastructure for Continually Self-Improving Agents},
  author = {{Reef Contributors}},
  year   = {2026},
  url    = {https://github.com/Human-Agent-Society/reef}
}
```

引用元数据也可在 [CITATION.cff](CITATION.cff) 中获取。


## 👥 团队

Reef 汇聚了一群探索 Agent 如何从经验中学习、持续进化的人。以下成员共同将这一想法
变成可用的基础设施。

这份名单并未列尽所有团队成员，以下按姓氏字母顺序排列：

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
    <img alt="Reef Star 增长历史图" src="https://api.star-history.com/chart?repos=Human-Agent-Society/reef&type=date&legend=top-left&sealed_token=z8QelisjJA7wNSk0E_tcfZ8YzFIYY9czZQTvqRy51kdbOVVAvadCE0iKIhrM6qPqkxdDrdRUQOLxKLlazXbTU8-l5Oxj-pYCcAF-d2erPCw3RjKZ5dJXBFd2bgPhBu65TZVZxZReP9lznlTpnGvAynSWUsO1CjapS8nXUqALToFUAHraMIapsjhfWECk" />
  </picture>
</a>


## 🙏 致谢

以下项目支撑了 Reef 的关键部分，在此感谢：

- [SGLang](https://github.com/sgl-project/sglang) — 高性能推理
- [slime](https://github.com/THUDM/slime) — 模型权重训练
