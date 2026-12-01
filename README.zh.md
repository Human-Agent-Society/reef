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

Reef 是首个面向持续自我进化 Agent 的开源基础设施。它连接 Agent 推理、反馈、学习与
版本化交付。你可以用它配合 Slime 和 SGLang 训练模型权重，也可以改进 Agent 的
harness，包括提示词、规则和技能。


</div>

**🚀 [快速上手](https://reefinfra.ai/docs/getting-started/quickstart/) |
🗺️ [路线图](https://github.com/Human-Agent-Society/reef/issues/25) |
🗓️ [Office Hours](https://github.com/Human-Agent-Society/reef/issues/818) |
📣 [发布文章](https://x.com/ao_qu18465/status/2094867930081337730) |
💬 [加入 Discord](https://discord.gg/5y8e5f937k) |
📱 [加入微信群](docs/community/wechat.md)**

</div>


## 📰 最新动态

- **2026-11：** 我们正在将 Reef 重构为 control plane + workers 架构。重构完成前，`main` 上的部分 recipe 和示例可能会失败。如果遇到失败的 recipe，请[提交 issue](https://github.com/Human-Agent-Society/reef/issues/new/choose)。
- **2026-11：** scenario 可以把流量分给它正在 serve 的多个 artifact [#1227](https://github.com/Human-Agent-Society/reef/pull/1227)，也可以通过 [Semantic Router](https://github.com/vllm-project/semantic-router) 分流 [#859](https://github.com/Human-Agent-Society/reef/pull/859)。新的 `python` harness adapter 可以进化一个 Python 程序 [#1242](https://github.com/Human-Agent-Society/reef/pull/1242)。
- **2026-10：** Tinker 作为训练组件运行 [#901](https://github.com/Human-Agent-Society/reef/pull/901)。episode 和 agent 可以在 Modal Sandbox 中运行 [#942](https://github.com/Human-Agent-Society/reef/pull/942)。artifact 仓库可以放在 Hugging Face 上 [#1003](https://github.com/Human-Agent-Society/reef/pull/1003)。新增 recipe：[OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) [#683](https://github.com/Human-Agent-Society/reef/pull/683)。
- **2026-09：** [`reef-infra` v0.1.0](https://github.com/Human-Agent-Society/reef/releases/tag/v0.1.0) 发布到 PyPI。新增 recipe：[GEPA](recipes/gepa/README.md)、[SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)、[SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/) 和 [Meta-Harness](recipes/meta_harness/README.md)。Reef 在 `/v1/responses` 提供 OpenAI Responses API [#528](https://github.com/Human-Agent-Society/reef/pull/528)。
- **2026-08：** Reef 开源。阅读[发布文章](https://x.com/ao_qu18465/status/2094867930081337730)。

## 🎯 何时使用 Reef

如果你希望 Agent 通过与你的日常交互不断学习、持续进化，就适合使用 Reef。

| 你的目标 | 学习路径 | 所需条件 |
|---|---|---|
| 持续获得更贴合自身需求的强大模型 | 模型权重训练 | 可训练模型、受支持的 GPU 栈，以及 recipe 可利用的反馈 |
| 让 harness 自我进化 | Harness 优化 | 模型端点、有代表性的任务和评估器；无需本地训练 GPU |
| 进行科学发现 | 测试时训练 | 执行环境、正确性检查器和可度量的目标 |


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
  <img src="docs/assets/loop-animation-light.svg" alt="Reef 响应请求、记录反馈、产出更新，并将通过的更新提交至版本历史。" width="76%">
</picture>
</div>

Reef 的每个学习周期分为四步，下表同时列出各步骤对应的模块。

| 步骤 | 说明 | 对应模块 |
|---|---|---|
| **1&nbsp;·&nbsp;Serve** | 响应 Agent 请求，记录每次交互。 | [`api/`](reef/api) — Agent 请求与交互记录<br>[`inference/`](reef/inference) — 推理与 artifact 更新 |
| **2&nbsp;·&nbsp;Observe** | 将反馈匹配到已记录的交互。 | [`storage/scenario/records.py`](reef/storage/scenario/records.py) — 已存储的交互与反馈<br>[`samples/`](reef/samples) — 反馈匹配、条件判定与样本生成 |
| **3&nbsp;·&nbsp;Grow** | 从符合条件的记录中产出一次更新。 | [`recipe/`](reef/recipe) — recipe 接入<br>[`train/`](reef/train) — 训练管线、训练任务数据（job data）与训练任务 |
| **4&nbsp;·&nbsp;Commit** | 应用配置的选择策略并发布通过的更新。 | [`evaluation/`](reef/evaluation) — 候选评估<br>[`artifact/`](reef/artifact) — 版本历史与 snapshot 组件 |


## 📦 安装

> 💡 **注意**
>
> Reef 的 artifact 和 checkpoint 功能依赖系统的 `git-lfs` 包。Reef 会在本地为自身的
> artifact 仓库初始化 Git LFS。

推荐使用 [uv](https://docs.astral.sh/uv/) 管理依赖，下文命令均基于 uv。

### 通过 PyPI 安装

```bash
uv venv && source .venv/bin/activate
uv pip install reef-infra
python3 -c "import reef; print(reef.__version__)"
```

### 通过源码安装

```bash
git lfs install
git clone https://github.com/Human-Agent-Society/reef.git
cd reef
uv venv && source .venv/bin/activate
uv pip install -e .
python3 -c "import reef; print(reef.__version__)"
```

开发或运行下文的训练示例时，请使用源码安装。


## 🔧 使用 Reef

Reef 支持两类学习载体：模型**权重**和 Agent 的 **harness**。每个部署使用的 recipe
决定其 scenario 更新哪一种载体。

作为最小示例，将 Reef 启动为纯推理服务。运行环境需要已安装 SGLang 和支持 GPU 的 PyTorch：

```bash
reef serve --inference.model-path Qwen/Qwen2.5-1.5B-Instruct
```

### 模型权重训练部署

#### 启动部署

下面的示例启动 SAO（arXiv:2607.07508）示例部署。请在 Reef 源码目录下运行，并确保
运行环境满足[进化你的模型](https://reefinfra.ai/docs/user-guide/evolve-your-model/)中的 GPU 要求。

```bash
uv pip install -e ".[slime]" && uv pip install --no-deps --group runtime

export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export REEF_TOKEN="reef-local"

reef serve -c recipes/sao/examples/imo_answerbench/serve.yaml \
  --inference.model-path "$MODEL_PATH" \
  --reef.port "8900"

curl -f http://127.0.0.1:8900/healthz          # the Reef server is up
```

#### 发送推理请求并上报反馈

将推理请求发送至 Reef，并为每个响应上报分数。SAO recipe 使用每条符合条件的带分
rollout 执行一次训练。

Reef 的推理端点兼容 OpenAI 和 Anthropic：`/v1/chat/completions`、`/v1/responses` 与 `/v1/messages`
直接接收相应模型提供商的请求体。请求需包含 `x-reef-scenario` 请求头。推理请求不会创建 scenario，
也不选择 recipe。请先用 `POST /reef/scenarios` 创建 scenario，它会使用部署配置的 recipe；然后等待
`GET /reef/scenarios/{scenario}/inference/status` 返回 `ready`。

响应体使用模型提供商的 OpenAI 兼容格式。Reef 会添加 `x-reef-agent-record-id` 响应头，
其值是后续报告用来标识本次交互的**回执**。报告可以包含数值 `score`、文本或结构化
`feedback`，以及它所评估的回执。下面的示例同时上报分数和简短说明。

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

部分 recipe 需要的不止一个分数，`feedback` 用于承载更丰富的信号，可以是纯文本或
结构化对象。端点会校验**上报 schema**（[`reef/core/reports/`](reef/core/reports)）。


#### 观察学习与进化

反馈积累到一定数量后，Reef 会向训练组件提交一个训练任务。任务保存的检查点通过评估后，推理运行时会将其作为新版本加载。
后续推理请求直接使用当前版本，无需重启 Reef。

### Harness 进化部署

用模型 API（而非 GPU），根据打分反馈进化编码 agent 的 skills 和 rules。

Harness 部署服务的是 `reef.recipe.harness:HarnessEvolutionRecipe`。该 recipe 把 agent 的 harness 保存为一个文本文件 tree。每一步，method 根据该步的 trace 修改这个 tree 的副本，评估用候选版本让真实的 agent 运行任务，胜出的候选版本发布为任何客户端都能拉取的 snapshot。[Harness 进化教程](tutorials/evolve-your-harness/README.md)在 pi 上运行最小的完整循环。它需要一个 OpenAI 兼容端点，以及供 pi 使用的 Node.js 和 npm。在 Reef checkout 和已激活的 Python 环境中：

```bash
cd tutorials/evolve-your-harness
./run.sh
```

`configs/serve.yaml` 指定端点（`inference.upstream-url`，不带 `/v1` 后缀）和模型（`inference.upstream-model`）。把它们改成你自己的 provider；端点需要密钥时设置 `REEF_UPSTREAM_API_KEY`。`run.sh` 在 `127.0.0.1:8900` 启动 Reef，经由它发送任务、上报每个分数，并拉取已发布的 tree。每次运行都会写出 `work/replay.html`，其中包含 snapshot 链和每个步骤修改的文件。

`GET /reef/harness` 提供已发布的 tree，按部署的 adapter 渲染。这些文件不含端点、密钥或模型：客户端把它们写到 agent 读取的位置，并把 agent 的模型绑定到这个 Reef（见 [Use a published tree](https://reefinfra.ai/docs/user-guide/evolve-your-harness/#use-a-published-tree)）。请把 tree 放在 agent 工作的项目之外：会话可以写入其项目中的文件，tree 若在项目内，就可能改变下一个会话运行的内容。[Evolve agent prompts, rules, and skills](https://reefinfra.ai/docs/user-guide/evolve-your-harness/) 说明了该循环及其配置。

## 📚 Recipes 与示例

根据工作负载的**任务类型**和希望**进化的对象**（模型权重或 Agent 的 harness）来选择
recipe。进化权重的 recipe 需要 GPU 训练栈，而 harness recipe 只需要一个模型端点。下表中每个
recipe 链接到其指南，每个已测 benchmark 链接到其结果页，[Recipe 目录](https://reefinfra.ai/docs/user-guide/recipes/)
还列出了每个 recipe 的代码和示例。[SFT](https://reefinfra.ai/docs/user-guide/recipes/sft/)
随 `reef-infra` 内置提供，在 demonstration 或导入的样例上训练，适用于所有任务类型。
其他实现位于本仓库的 `recipes/` cookbook 中，通过带点号的类路径指定，不随 Reef wheel 发布。

如需编写自己的 recipe，请参阅
[编写 recipe](https://reefinfra.ai/docs/developer-guide/write-a-recipe/)。
[`recipes/minimal/`](recipes/minimal/) 是最小的完整 recipe，可以从它开始编写。

| 任务类型 | 任务形状 | 进化模型 | 进化 harness | 标准 benchmark |
|---|---|---|---|---|
| 开放式发现 | 对一个有可度量目标、没有已知答案的难题反复尝试 | [TTT-Discover](https://reefinfra.ai/docs/user-guide/recipes/tttd/)、[Guidance-TTT](recipes/tttd/examples/guidance_ttt/README.md) | 暂无 | 已测：[TriMul](recipes/tttd/examples/guidance_ttt/results/README.md)、[圆填充](recipes/tttd/examples/tttd/README.md#formal-8x64-results)、[Erdős 最小重叠](recipes/tttd/examples/tttd/README.md#formal-8x64-results)。 |
| 有已知答案的离线任务 | 来自固定集合的独立任务，每个都有参考答案 | [SAO](https://reefinfra.ai/docs/user-guide/recipes/sao/)、[SDFT](https://reefinfra.ai/docs/user-guide/recipes/sdft/)、[SDPO](https://reefinfra.ai/docs/user-guide/recipes/sdpo/)、[OPD](https://reefinfra.ai/docs/user-guide/recipes/opd/) | [GEPA](recipes/gepa/README.md)、[Meta-Harness](recipes/meta_harness/README.md) | 已测：[IMOAnswerBench](recipes/sao/examples/imo_answerbench/README.md#results)、[AIME 2024](recipes/opd/examples/math/README.md#results)、[AIME 2025](recipes/gepa/examples/aime/README.md#the-validation-contract)、[SciKnowEval](recipes/sdpo/examples/sciknoweval/README.md#results)、[ToolAlpaca](recipes/sdft/examples/skill_stream/README.md#results)、[Terminal-Bench](recipes/meta_harness/examples/terminal_bench/README.md#results)。 |
| 从使用中在线学习 | 与用户的会话，交互本身就是信号 | [OpenClaw-RL](https://reefinfra.ai/docs/user-guide/recipes/openclawrl/) | [ACE](recipes/ace/README.md)、[ReasoningBank](recipes/reasoning_bank/README.md) | 已测：[GSM8K 与模拟学生用户](recipes/openclawrl/examples/openclawrl/README.md#results)。 |

[`recipes/basic/`](recipes/basic/) 是只记录、不学习的起始栈，不在目录之内。如果想快速了解
反馈、候选修改和发布流程，可以从[编程 harness 教程](tutorials/evolve-your-harness/README.md)开始。
每个结果页面都会说明任务、评估设置、测量结果和局限性。


## 📐 架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Reef 架构：Harness 请求经 Scenario 转发到推理服务；通过 receipt 关联的反馈进入记录与 recipe 训练，候选产物经评估和选择后发布新版本。候选被拒绝时，继续使用当前版本。" width="1200">
</picture>
</div>

## 📖 进一步了解

[文档](https://reefinfra.ai/docs/)按你要做的事分组：

- **试用：**[快速上手](https://reefinfra.ai/docs/getting-started/quickstart/)：安装 Reef，接入客户端，查看版本历史。
- **理解原理：**[核心循环](https://reefinfra.ai/docs/concepts/core-loop/)：Reef 如何提供服务、记录反馈、训练和发布。
- **完整使用：**[使用 Reef](https://reefinfra.ai/docs/user-guide/use-reef/)：一个工作负载走完整个循环，从一次模型调用到训练出并上线的新版本。
- **部署运行：**[进化你的模型](https://reefinfra.ai/docs/user-guide/evolve-your-model/)和[进化你的 harness](https://reefinfra.ai/docs/user-guide/evolve-your-harness/)：搭建并运维一个部署。
- **生产部署：**[在生产环境运行 Reef](https://reefinfra.ai/docs/user-guide/production/)：PostgreSQL、自己的 GPU 或 Tinker、E2B 或 Modal 上的沙箱，以及各种 coding agent。
- **选择 recipe：**[Recipes](https://reefinfra.ai/docs/user-guide/recipes/)：按任务类型列出所有 recipe，含代码、示例和结果。
- **编写 recipe：**[编写 recipe](https://reefinfra.ai/docs/developer-guide/write-a-recipe/)：recipe 在每个 service 上定义什么，每一步都有例子，以及如何不用 GPU 测试 recipe。
- **查阅参考：**[服务](https://reefinfra.ai/docs/reference/services/)（每个服务做什么，以及服务之间的消息）、[HTTP API](https://reefinfra.ai/docs/reference/http-api/)、[配置](https://reefinfra.ai/docs/reference/configuration/)和[术语表](https://reefinfra.ai/docs/reference/glossary/)。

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
