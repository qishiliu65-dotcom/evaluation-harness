# Evaluation Harness

一个用于评测大模型、检索增强生成（RAG）和工具调用 Agent 的 Python 项目。它把检索、工具选择、参数和最终结果分开检查，帮助定位回答出错的环节。

**Python 3.10 · FastAPI · Pydantic · Qwen Function Calling · BM25 · pytest · Docker Compose · GitHub Actions**

[预审架构与案例](docs/m6-claims.md) · [快速安装](#quick-start) · [评测结果](#experimental-results) · [持续集成](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/workflows/ci.yml)

## 模拟门诊理赔预审 Agent（M6）

从虚构的门诊病历、发票和费用明细中提取并核对就诊号和金额。材料不全时提示补交，金额冲突或无法辨认时转人工复核。审核员可查询字段原文和模拟条款。系统不做赔付决定。

**示例**　申请 M-017 的发票总额为 680 元，个人支付和明细合计都是 620 元。程序核对发票总额与明细合计，发现 60 元差额，并列出两处原文。

按 [Quick Start](#quick-start) 安装依赖后，在仓库根目录运行。离线演示模拟模型抽取和工具选择，实际执行原文核验、规则检查和引用生成，无需 API Key。

```powershell
.\.venv\Scripts\python.exe -m eval_harness.claims.demo
.\.venv\Scripts\python.exe -m eval_harness.claims.experiment --dataset data/claims/review_dev_v0.2.jsonl
```

```text
claim-003  申请 M-017  MANUAL_REVIEW
[R2 / AMOUNT_MISMATCH] 发票费用总额与明细费用合计相差 60.00 元。
```

**为什么单次字段查询从 2 次模型调用减至 1 次？** 实测中模型选对了工具，最终回答却未通过引用校验。字段工具已经返回唯一的已核验原文，程序可以直接显示材料编号、行号和原文。检索条款时可能有多个候选，仍保留模型选择步骤。

| 验证范围 | 可核查的结果 |
|---|---|
| [离线预审开发集](results/claims/review_dev_v0.2_mock.json) | 模拟抽取，任务通过 10/10，错误放行 0/8，问题证据匹配 8/8 |
| [优化前的 Qwen 实测](results/claims/live_20261219_222719.json) | 1 份申请预审通过评分，2 次工具和参数选择都正确，最终回答通过 1/2 |
| [优化后的离线回放](results/claims/claims_field_replay.json) | 固定历史工具选择，由程序直接引用字段原文，回答通过 2/2。新流程尚未用真实模型复测 |

[预审与问答源码](src/eval_harness/claims/) · [虚构开发集](data/claims/review_dev_v0.2.jsonl) · [测试用例](tests/claims/) · [指标定义和验证边界](docs/m6-claims.md)

## Architecture

```mermaid
flowchart LR
    D[Versioned Dataset] --> R[Evaluation Runners]
    R --> L[LLM SUT]
    R --> G[RAG SUT]
    R --> A[Agent SUT]
    R --> C[Claims Review SUT]
    L --> E[Evaluators and Metrics]
    G --> E
    A --> E
    C --> E
    D -->|Reference labels / expectations| E
    E --> P[Structured Reports]
    P --> V[Offline Evidence Audit]
```

上图为职责层面的架构，各评测任务具有对应的 Runner 和指标，并非所有任务共用同一个 Runner 实现。

| Component | Implementation |
|---|---|
| Deterministic evaluation | SUT 抽象、Evaluator Injection、Exact/Normalized Match、CLI/FastAPI 与批量评测 |
| LLM-as-a-Judge | Human/Gold/Judge 标签对齐、Strict/Lenient Rubric、Raw Agreement、Cohen's κ、混淆矩阵与分歧分析 |
| RAG evaluation | 文档加载与分块、BM25 检索、上下文构造、生成回答、Recall@K 与 MRR@K |
| Agent evaluation | 原生 Qwen Tool Calling、工具 Schema、参数验证、Dispatcher、调用记录、严格匹配指标 |
| Claims review | 材料抽取与原文核验、确定性分流、只读工具查询、预审任务与错误放行评测 |
| Engineering | JSON/JSONL 结果、数据集 SHA-256、Mock 与自动化测试、离线 CI、Docker 与历史证据校验 |

## Experimental Results

以下为使用 `qwen3.8-max` 的历史实验记录，结果可在仓库中核查，并非大规模模型基准测试。

| Experiment | Cases | Recorded result | Evidence |
|---|---:|---|---|
| Deterministic evaluation | 50 | Exact Match 100%；Normalized Match 100% | [Exact](results/eval_v0.1_exact.json) · [Normalized](results/eval_v0.1_normalized.json) |
| Judge baseline | 24 | Judge、Human 与 Gold 标签全部一致 | [Judge v0.1](results/judge_v0.1_qwen3.8-max.json) |
| Judge rubric comparison | 12 | Strict/Lenient 的一致性与准确率存在差异 | [Experiment summary](results/m2_experiment_summary_v0.2.json) |
| BM25/RAG retrieval | 12 | Mean Recall@3 = 1.00；MRR@3 = 1.00 | [RAG report](results/rag_experiment_qwen_v0.1.json) |
| Native tool-calling Agent | 12 | Tool Selection 100%；Argument Accuracy 100%；Completion 100%；工具执行 12/12 成功 | [Agent report](results/agent_experiment_qwen_v0.1.json) |

### Judge Reliability: Agreement ≠ Correctness

在 12 条边界测试用例中，固定模型与数据集，对比不同评分规则（Rubric）。Strict 要求回答正确且满足全部显式要求；Lenient 对部分次要约束更宽松。

| Judge | Human agreement | Human κ | Gold accuracy | Gold κ |
|---|---:|---:|---:|---:|
| Strict | 91.67% | 0.8333 | 100% | 1.0000 |
| Lenient | 75.00% | 0.4706 | 83.33% | 0.6667 |

代表性分歧：

- `judge-v02-001`：回答正确描述 list/tuple 的可变性区别，但附加错误的绝对化陈述；Lenient 判为 PASS，Gold 和 Strict 判为 FAIL。
- `judge-v02-002`：问题要求两项 HTTPS 安全优势，回答只提供一项；Human 判为 PASS，Gold 和 Strict 判为 FAIL。
- `judge-v02-004`：要求 π 保留两位小数，回答为 `3.1416`；Lenient 判为 PASS，Gold 和 Strict 判为 FAIL。

**Finding:** 在本组样本及参考标准下，放宽评分规则没有提高人机一致率，并产生额外的误判。评测应分别报告与人工标注的一致性及相对 Gold 的正确性，而不能混为一个指标。

### RAG & Agent Evaluation

RAG 被测流程包含文档分块、BM25 检索、上下文拼接及 LLM 生成。当前实验中的 Recall@K 与 MRR@K 衡量检索效果，不代表生成答案正确或忠实于来源。

Agent 通过 Qwen 原生 Tool Calling 接入 `add_numbers` 和 `get_document_excerpt` 两个确定性工具，支持无工具、单工具与同一轮多个工具调用。系统记录工具名称、原始/解析后参数、执行结果和最终回答，并区分非法 JSON、参数错误、未知工具及 API 失败阶段。

Agent 指标按 Case 严格匹配工具名称及调用次数、工具名称与 JSON 参数组合；忽略调用顺序和字典键顺序，但保留重复调用次数及数值表示差异。被捕获的 API 失败计入总分母，两项准确率均记零。Completion Rate 表示正常返回比例，不是 Task Success Rate。

## Quick Start

### 1. Install & test (Windows PowerShell)

需要 Git、Python 3.10 和安装依赖时的网络连接。默认测试不需要 Qwen API Key。

```powershell
git clone https://github.com/qishiliu65-dotcom/evaluation-harness.git
Set-Location evaluation-harness
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
$env:RUN_LLM_INTEGRATION = "0"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts/verify_artifacts.py
```

含 M6 的本地测试记录为 `508 passed, 1 skipped`，默认跳过真实 LLM 集成测试。`verify_artifacts.py` 校验 M1/M3/M4 输入指纹和 M4 工具调用指标，重新运行两版 M6 离线预审，并核对检索数据、历史报告指纹与回放所用的工具记录。全程无需模型凭据。

### 2. Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn eval_harness.api:app --host 127.0.0.1 --port 8000
```

另开 PowerShell 窗口检查服务：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

预期响应：`{"status":"ok"}`。API 文档：<http://127.0.0.1:8000/docs>。

### 3. Run with Docker Compose

需要 Docker 及 Compose v2；如果本地服务占用 8000 端口，请先停止该服务。

```powershell
docker compose up --build --wait --wait-timeout 120
Invoke-RestMethod http://127.0.0.1:8000/health
docker compose down
```

容器运行已在 GitHub Actions Ubuntu runner 验证。真实模型实验需额外配置 API 凭据并可能产生费用；请勿提交密钥。Agent 实验的显式付费入口见 [`scripts/run_agent_experiment.py`](scripts/run_agent_experiment.py)。

## Repository Layout

```text
src/eval_harness/   # SUT、Runner、Evaluator、Judge、RAG、Agent 与 API
  claims/           # 模拟门诊材料预审、只读工具与离线实验
data/               # 版本化数据集、人工/参考标签、RAG 文档
results/            # 结构化历史实验报告
tests/              # 单元测试、集成测试与异常场景测试
scripts/            # 历史证据校验与显式付费实验入口
docs/               # 预审架构、案例与工程验收记录
.github/workflows/  # GitHub Actions CI
Dockerfile
compose.yaml
```

## Reproducibility & Engineering

通过版本化输入、模型标识、结构化逐题结果和 SHA-256 指纹支持历史实验审计。为避免 Windows/Linux 换行转换破坏数据集字节指纹，使用 `.gitattributes` 保留原始数据字节。

- [GitHub Actions CI #23](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899)：离线测试、历史证据校验与 Docker Smoke 均通过（提交 `fc7273a`）。
- [Engineering verification](docs/m5-verification.md)：Python 3.10.11 全新环境、独立 GitHub 克隆、187 项通过测试与真实 HTTP 健康检查记录。
