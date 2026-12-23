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

AI Agent 由 harness 和模型组成，Reef 涵盖这两者。它记录每一次模型调用，以及对这次调用的反馈，例如测试结果、评分器打分或用户评价。
Reef 根据这些反馈训练模型权重或 harness（提示词、规则和技能）的新版本，并在 Agent 持续运行的同时上线你选择的版本。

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

你需要 [uv](https://docs.astral.sh/uv/)（需要时它会下载 Python 3.12）、`git-lfs`（`brew install git-lfs` 或
`apt install git-lfs`），以及一个 OpenAI API key 或
[Ollama](https://ollama.com)（`--provider ollama`，不需要 key）。不需要 GPU。把 Reef 启动在模型前面：

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git && cd reef
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -e .
export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
reef serve --provider openai
```

在第二个终端中，使用同一个 `REEF_TOKEN`，创建一个带有模型的 scenario，并等待它开始 serve。使用 Ollama 时，请写一个已拉取的模型：

```bash
H="Authorization: Bearer $REEF_TOKEN"
curl http://127.0.0.1:8900/reef/scenarios -H "$H" -H "content-type: application/json" \
  -d '{"name": "hello", "model": "gpt-4o-mini"}'
until curl -fsS http://127.0.0.1:8900/reef/scenarios/hello/inference/status -H "$H" | grep -q '"state": "ready"'
do sleep 1; done
```

如果等待一直不结束，请单独运行状态请求：`"state": "failed"` 时，`error` 会给出原因。

通过 Reef 调用模型。该命令会显示响应，并把响应头 `x-reef-agent-record-id`，即这次调用的**回执**，保存到 `RECEIPT` 中：

```bash
RECEIPT=$(curl -sS -i http://127.0.0.1:8900/v1/chat/completions -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d '{"model": "active", "messages": [{"role": "user", "content": "Hi"}]}' \
  | tee /dev/stderr | awk 'tolower($1) == "x-reef-agent-record-id:" {print $2}' | tr -d '\r')
```

用回执对这次调用发送 report，然后查看 Reef 记录的内容：

```bash
curl http://127.0.0.1:8900/reef/report -H "$H" -H "x-reef-scenario: hello" \
  -H "content-type: application/json" -d "{\"score\": 1.0, \"references\": [\"$RECEIPT\"]}"
curl http://127.0.0.1:8900/reef/scenarios/hello/records -H "$H"
```

你会看到两条记录：这次调用，以及通过回执关联到它的 report。它们的主要字段如下：

```json
{"scenario": "hello", "records": [
  {"agent_record_id": "b6eaa1721368498aa363f062b38991c2", "request_type": "inference", "score": null},
  {"agent_record_id": "0c1f6f0e7d5b4a2e9a3b8c7d6e5f4a3b", "request_type": "report", "score": 1.0,
   "references": ["b6eaa1721368498aa363f062b38991c2"]}
]}
```

该 scenario 没有 recipe，所以 Reef 暂时不训练。
[Quickstart](docs/getting-started/quickstart.rst) 逐步解释每一步；如需训练，请继续阅读[使用 Reef](docs/user-guide/use-reef.rst)。

## 📰 最新动态

- **2026-11：** 我们正在将 Reef 重构为 control plane + workers 架构。重构完成前，`main` 上的部分 recipe 和示例可能会失败。如果遇到失败的 recipe，请[提交 issue](https://github.com/Human-Agent-Society/reef/issues/new/choose)。
- **2026-11：** scenario 可以把流量分给它正在 serve 的多个 artifact [#1227](https://github.com/Human-Agent-Society/reef/pull/1227)，也可以通过 [Semantic Router](https://github.com/vllm-project/semantic-router) 分流 [#859](https://github.com/Human-Agent-Society/reef/pull/859)。新的 `python` harness adapter 可以进化一个 Python 程序 [#1242](https://github.com/Human-Agent-Society/reef/pull/1242)。
- **2026-10：** Tinker 作为训练组件运行 [#901](https://github.com/Human-Agent-Society/reef/pull/901)。episode 和 agent 可以在 Modal Sandbox 中运行 [#942](https://github.com/Human-Agent-Society/reef/pull/942)。artifact 仓库可以放在 Hugging Face 上 [#1003](https://github.com/Human-Agent-Society/reef/pull/1003)。新增算法：[OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) [#683](https://github.com/Human-Agent-Society/reef/pull/683)。
- **2026-09：** [`reef-infra` v0.1.0](https://github.com/Human-Agent-Society/reef/releases/tag/v0.1.0) 发布到 PyPI。新增算法：[GEPA](recipes/gepa/README.md)、[SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)、[SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/) 和 [Meta-Harness](recipes/meta_harness/README.md)。Reef 在 `/v1/responses` 提供 OpenAI Responses API [#528](https://github.com/Human-Agent-Society/reef/pull/528)。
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
| **1&nbsp;·&nbsp;Inference** | 响应 Agent 请求，记录每次调用及其反馈。 | [`inference/api/`](reef/inference/api) — 模型请求与流式响应<br>[`control/api/`](reef/control/api) — 交互记录<br>[`inference/`](reef/inference) — 推理与 artifact 更新 |
| **2&nbsp;·&nbsp;Sample** | 将 report 及其引用的调用变成训练样本。 | [`storage/scenario/records.py`](reef/storage/scenario/records.py) — 已存储的交互与反馈<br>[`samples/`](reef/samples) — 反馈匹配、条件判定与样本生成 |
| **3&nbsp;·&nbsp;Train** | 用样本训练新的权重或新的 harness。 | [`control/recipe/`](reef/control/recipe) — recipe 接入<br>[`train/`](reef/train) — 训练管线、训练任务数据（job data）与训练任务 |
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

训练时，Reef 还要读取两样东西。部署文件（`serve.yaml`）设置 Reef 运行什么：GPU、训练后端和存储。recipe 设置一个
scenario 如何学习；你在 Reef 运行时在 scenario 上启动它。[Reef 如何工作](docs/getting-started/concepts.rst)用五分钟讲清这些概念。

recipe 是一个目录，包含 manifest、镜像和脚本。Reef 按轮次运行这个脚本，每一轮都在一个 Docker 容器中运行。最小的 recipe 是
[`minimal`](recipes/minimal/README.md)，它在通过你的检查的运行上训练：

```text
minimal/recipe/
  recipe.yml       the manifest: the script, its config, and what it may do
  environment/
    Dockerfile     the image of each round
  src/
    run.py         the script of each round: reads reports, trains, proposes versions
```

[recipe 目录](docs/user-guide/recipes/recipe-directory.rst)一页定义了这个格式。少数 recipe 仍使用较早的形式：由 scenario 挂载的
[recipe 文件](docs/user-guide/recipes/recipe-file.rst)（`recipe.yaml`）。

运行 `minimal` 需要两张 GPU，以及
[Reef GPU 镜像](docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training)，并且镜像内要能
[访问 Docker](docs/getting-started/installation.rst#run-recipe-rounds-from-the-image)。在镜像的 shell 中，用部署文件
[`examples/slime/serve.yaml`](recipes/minimal/examples/slime/serve.yaml) 启动 Reef。
`REEF_MINIMAL_STATE_DIR` 是它的状态、日志和 checkpoint 所在的目录：

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
reef serve -c recipes/minimal/examples/slime/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

这两个参数用于 Linux：在 Linux 上，一轮的容器访问不到监听 `127.0.0.1` 的 Reef；第二个地址是 Docker 网桥的地址。这样其他机器也可能
访问到 Reef，而 token 能打开所有路由，所以前两行生成一个随机 token，保存在只有你能读的文件中。使用 Docker Desktop 时，请去掉这两个参数。

在第二个终端中，`/healthz` 有响应后，在 scenario `demo` 上运行该 recipe；该 scenario 部署并训练 `--model` 指定的模型：

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
curl -f http://127.0.0.1:8900/healthz          # the Reef server is up
reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
  --config @recipes/minimal/examples/slime/config.json
```

[使用 Reef](docs/user-guide/use-reef.rst) 用这个示例走完整个循环，使用两张 GPU 或一个 Tinker key：启动 Reef、运行
recipe、调用模型、为每次运行发送 report，并看到新版本上线。

### 改为进化 harness

如果想用模型 API 和 Docker、不用 GPU 改进编码 agent 的技能和规则，请使用 harness recipe。它把 harness 保存为一个文本文件 tree。
harness recipe 根据 agent 的运行写出一个新的 tree，并且可以让真实的 agent 运行任务来为它评分。胜出的 tree 成为任何客户端都能拉取的版本。

[进化 harness](docs/user-guide/evolve-your-harness.rst) 讲解其中之一：GEPA。它的示例在 AIME 题目上进化一个 pi agent
的规则。把 `REEF_UPSTREAM_URL` 设为你的模型端点的地址，不带 `/v1`：

```bash
uv pip install datasets
PYTHONPATH="$PWD" python recipes/gepa/examples/aime/rounds/tasks.py recipes/gepa/work/aime
export REEF_TOKEN=reef-local REEF_UPSTREAM_URL=https://api.openai.com REEF_UPSTREAM_API_KEY=sk-... GEPA_MODEL=gpt-4o-mini
reef serve -c recipes/gepa/examples/aime/rounds/serve.yaml
```

第二条命令下载题目并把它们写成任务。[示例的 README](recipes/gepa/examples/aime/rounds/README.md) 给出 Linux 上要做的改动和其余的命令：创建
scenario、上传任务，并启动 recipe。

`GET /reef/harness` 提供按部署的 adapter 渲染的已发布 tree。这些文件不含端点、密钥或模型：客户端把它们写到 agent
读取的位置，并把 harness 的模型调用指向 Reef（见[接入 agent](docs/user-guide/connect-an-agent.rst)）。请把 tree 写到 agent
的项目之外：会话能写自己项目里的文件，放在项目里的 tree 可能改变下一次会话运行的内容。

## 📚 Recipes 与示例

一个 scenario 用一个 **recipe** 来学习，训练权重时还要用一个**训练算法**。recipe 决定哪些 report 用于训练、job 何时开始、
哪个版本上线。算法是训练每个 job 的 loss。下面的每个算法都是其训练后端的内置算法，随 `reef-infra` 提供。recipe 用名字选择算法，
例如 `sft`。

- 权重 recipe 需要 GPU 训练栈或 Tinker。harness recipe 需要一个模型端点，不需要 GPU。recipe 目录的每一轮默认在 Docker 中运行。
- recipe 和示例位于本仓库的 [`recipes/`](recipes/) cookbook 中，不随 wheel 发布。
  [完整目录](https://reefinfra.ai/docs/user-guide/recipes/)列出了全部 recipe 和算法，包括 beta 版本。
- 从 [Python 协议](docs/reference/python-protocols.rst)开始，无需启动服务即可试用 `reef.protocol`。
  如需[编写 recipe](docs/developer-guide/write-a-recipe.rst)，请复制 [`recipes/minimal/`](recipes/minimal/)。你也可以
  [编写算法](docs/developer-guide/write-an-algorithm.rst)。

**Recipes**

每一个都是 recipe 目录。下方算法中的 `sao`、`sdft`、`sdpo` 和 `opd` 也各有一个。

| Recipe | 任务类型 | recipe 决定什么 | 算法 |
|---|---|---|---|
| [minimal](recipes/minimal/README.md) | 所有任务类型 | 一轮在通过你的检查的已报告运行上训练，下一轮让新版本上线。 | `sft` |
| [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/) | 开放式发现 | 对一个问题的已评分尝试组成一个分组网格。一个完整的网格就是一个 job。 | `tttd` |
| [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | 从使用中在线学习 | 一个评判模型根据每一轮之后发生的内容为该轮打分。每个已评判的轮次就是一个样本。 | `openclawrl` |
| [Meta-Harness](recipes/meta_harness/README.md) | 有已知答案的离线任务 | 用于 harness。一个模型阅读整个搜索过程，写出一个新的 harness tree，包括代码。如果它在你的任务上的平均分更高，这个 tree 就上线。 | 无：由其脚本执行搜索 |
| [GEPA](recipes/gepa/README.md) | 有已知答案的离线任务 | 用于 harness。每次迭代中，一个模型根据较早的一个 harness 在少量任务上的运行，改写它的一段文本。如果新的 harness 在你的任务上的平均分更高，它就上线。 | 无：由其脚本执行搜索 |
| [ACE](recipes/ace/README.md) | 从使用中在线学习 | 用于 harness。每一轮把已报告会话中的经验写入 harness 规则中的经验手册（playbook）。 | 无：由其脚本执行学习 |
| [ReasoningBank](recipes/reasoning_bank/README.md) | 从使用中在线学习 | 用于 harness。每一轮从已结束的运行中写出记忆条目，以 harness 技能的形式提供。 | 无：由其脚本执行学习 |

**算法**

| 算法 | 后端 | 任务类型 | 训练对象 | 示例与已测结果 |
|---|---|---|---|---|
| `sft` | Slime、Tinker | 所有任务类型 | 权重，在 demonstration、导入的样例或通过检查的运行上训练 | [SFT](https://reefinfra.ai/docs/user-guide/recipes/sft/) |
| `tttd` | Slime、Tinker | 开放式发现 | 权重（LoRA） | [TTT-Discover](recipes/tttd/README.md)：[圆填充与 Erdős 最小重叠](recipes/tttd/examples/tttd/README.md#formal-8x64-results)；[Guidance-TTT](recipes/tttd/examples/guidance_ttt/README.md)：[TriMul](recipes/tttd/examples/guidance_ttt/results/README.md) |
| `sao` | Slime | 有已知答案的离线任务 | 权重 | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/)：[IMOAnswerBench](recipes/sao/examples/imo_answerbench/README.md#results) |
| `sdft` | Slime | 有已知答案的离线任务 | 权重 | [SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)：[ToolAlpaca](recipes/sdft/examples/skill_stream/README.md#results) |
| `sdpo` | Slime | 有已知答案的离线任务 | 权重 | [SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/)：[SciKnowEval](recipes/sdpo/examples/sciknoweval/README.md#results) |
| `opd` | Slime | 有已知答案的离线任务 | 权重 | [OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/)：[AIME 2024](recipes/opd/examples/math/README.md#results) |
| `openclawrl` | Slime | 从使用中在线学习 | 权重 | [OpenClaw-RL](recipes/openclawrl/README.md)：[GSM8K 与模拟学生用户](recipes/openclawrl/examples/openclawrl/README.md#results) |

任务类型：

- **开放式发现**：对一个有可度量目标、没有已知答案的难题反复尝试。
- **有已知答案的离线任务**：来自固定集合的独立任务，每个都有参考答案。
- **从使用中在线学习**：与用户的会话，交互本身就是信号。

[`recipes/basic/`](recipes/basic/) 是只记录、不学习的起始栈，不在目录之内。每个结果页面都会说明任务、评估设置、测量结果和局限性。

## 📐 架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Reef 架构：你的 harness 通过 Reef 的推理服务调用模型，推理服务记录每次调用；harness 为每次运行发送 report。recipe 的四个部分从中学习：report 类型检查每条 report，samples 类把 report 和调用变成样本和一个 job，algorithm（训练后端的内置算法）训练这个 job，evaluation 决定候选成为新版本，或者让当前版本继续服务。" width="1200">
</picture>
</div>

图中列出了 recipe 的四个部分。在 recipe 目录中，脚本挑选 report、生成样本并启动 job；如果有 tests，它就是其中的 evaluation。

## 📖 进一步了解

请先阅读 [Reef 如何工作](docs/getting-started/concepts.rst)。然后，六篇核心指南覆盖从第一次调用到生产部署：

1. [使用 Reef](docs/user-guide/use-reef.rst)：一个工作负载走完整个循环，从一次模型调用到训练出并上线的新版本。
2. [编写 recipe](docs/developer-guide/write-a-recipe.rst)：定义你自己的 recipe 目录：它的 manifest、镜像和每轮运行的脚本。
3. [进化模型](docs/user-guide/evolve-your-model.rst)：以 SDFT recipe 为例，讲权重 recipe 目录：它的每一轮、Reef 从示范生成的样本，以及 `sdft` 损失。
4. [进化 harness](docs/user-guide/evolve-your-harness.rst)：以 GEPA recipe 为例，讲一个 harness recipe 目录：它的各轮、搜索和评估。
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
