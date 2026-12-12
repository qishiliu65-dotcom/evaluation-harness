# Evaluation Harness

面向 LLM、RAG 与 Tool-calling Agent 的可复现 AI 评测框架。通过版本化数据集、批量执行、确定性指标、LLM-as-a-Judge 和结构化报告，衡量系统表现、识别分歧并保留可核查的实验依据。

**Python 3.10 · FastAPI · Qwen API · BM25 · pytest · Docker Compose · GitHub Actions**

本项目以 Evaluation Harness 为核心，RAG Pipeline 和 Agent 是被测对象（Systems Under Test, SUTs）。评测逻辑与被测系统的执行逻辑分离，便于针对不同系统选择合适的指标。

## Architecture

```mermaid
flowchart LR
    D[Versioned Dataset] --> R[Evaluation Runners]
    R --> L[LLM SUT]
    R --> G[RAG SUT]
    R --> A[Agent SUT]
    L --> E[Evaluators and Metrics]
    G --> E
    A --> E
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

验收记录：`187 passed, 1 skipped`。默认跳过真实 LLM 集成测试，避免意外 API 请求。证据校验脚本检查 M1/M3/M4 输入 SHA-256，并复核已保存的 Agent 评测指标；它不重新调用模型。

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
src/eval_harness/    # SUT、Runner、Evaluator、Judge、RAG、Agent 与 API
data/               # 版本化数据集、人工/参考标签、RAG 文档
results/            # 结构化历史实验报告
tests/              # 单元测试、集成测试与异常场景测试
scripts/            # 历史证据校验与显式付费实验入口
docs/               # 工程验收记录
.github/workflows/  # GitHub Actions CI
Dockerfile
compose.yaml
```

## Reproducibility & Engineering

通过版本化输入、模型标识、结构化逐题结果和 SHA-256 指纹支持历史实验审计。为避免 Windows/Linux 换行转换破坏数据集字节指纹，使用 `.gitattributes` 保留原始数据字节。

- [GitHub Actions CI #23](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899)：离线测试、历史证据校验与 Docker Smoke 均通过（提交 `fc7273a`）。
- [Engineering verification](docs/m5-verification.md)：Python 3.10.11 全新环境、独立 GitHub 克隆、187 项通过测试与真实 HTTP 健康检查记录。

## Limitations

- 实验样本较小，结论仅适用于当前数据集、模型和评分规则；部分 Human 标签为 AI 辅助、人工复核，非完全独立标注。
- RAG 实验仅验证检索基线，未建立 BM25/dense/hybrid 完整对比及独立的生成质量评测。
- Agent 为单轮工具调用流程，数据集主要使用显式工具指令；最终答案、通用任务成功率、成本与延迟未独立评测，不应将工具指标解释为自主规划能力或 Task Success。
- 历史结果可核查，不意味着随机模型重新运行时会产生相同输出；依赖未完全锁定，冷克隆耗时受机器、网络及缓存影响。
