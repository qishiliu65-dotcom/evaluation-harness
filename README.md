# Evaluation Harness

一个用于评测 AI 系统的可复现、可测试的 **LLM Evaluation Harness**。本项目的主体是评测框架；RAG Pipeline 与 Tool-calling Agent 作为 **Systems Under Test (SUTs)** 接入，而非将项目演变成聊天机器人或 Agent Demo。

核心目标：**可运行 → 可复现 → 可比较 → 可解释 → 可验证**。

- 统一管理测试数据、人工/参考标签、模型输出和评测结果。
- 支持 deterministic evaluation、LLM-as-a-Judge、一致性及分歧分析。
- 将 BM25/RAG 和 native tool-calling Agent 作为被测对象，记录结构化实验结果。
- 使用 pytest、版本化数据集及 SHA-256 保留可追溯的工程证据。

> **项目状态（截至 2026-12-06）**：M0–M2 已完成；M3 已完成 BM25/RAG 基线但原计划的三种检索变体对比尚无完整验收证据；M4 的核心 Agent 工程与真实 12-case 评测已完成，但原计划的 Task Success、延迟/成本和系统性失败分类尚未完成；M5 工程验收已通过：`fc7273a` 的 CI #23、Docker Smoke、独立 GitHub 冷克隆、离线测试、历史证据复核及真实 `/health` 均为 PASS；环境条件与未完成事项见 [M5 验收记录](docs/m5-verification.md)。阶段状态与原计划验收标准分开记录，避免过度声称。

## Milestone Overview

| Milestone | 当前状态 | 主要产出 |
|---|---|---|
| **M0 · Skeleton** | 完成 | FastAPI `/health`、pytest、Git/GitHub、GitHub Actions CI 基础 |
| **M1 · Deterministic Evaluation** | 完成 | SUT 抽象、CLI/API、50-case 数据集、两类匹配评测器、结果文件 |
| **M2 · Judge Consistency** | 完成 | LLM-as-a-Judge、Human/Gold/Judge、κ/混淆矩阵/分歧分析、rubric 实验 |
| **M3 · RAG SUT** | 基线完成；全项待核验 | 文档/Chunk、BM25、RAG Pipeline、Recall@K/MRR；三变体比较未证实 |
| **M4 · Agent SUT** | 核心实现与基线实验完成；全项待补 | Native Qwen Tool Calling、两种工具、batch metrics、12-case 真实实验 |
| **M5 · Engineering Completion** | 工程验收通过（范围见记录） | CI #23 / Docker Smoke、Python 3.10.11 独立冷克隆、187 passed / 1 skipped / 1 warning、历史证据复核、HTTP 健康检查 |

## Architecture

```text
                 Evaluation Harness (core)
  ┌───────────────────────────────────────────────────────┐
  │ Dataset / Version / SHA-256 / Human & Gold labels      │
  │ Runner / Deterministic Evaluators / LLM-as-a-Judge     │
  │ Agreement / Disagreement / Retrieval & Agent Metrics   │
  │ Structured Reports / Tests                            │
  └────────────────────────┬──────────────────────────────┘
                           │ evaluates
             ┌─────────────┴─────────────┐
             ▼                           ▼
      RAG Pipeline SUT             Tool-calling Agent SUT
      BM25 retrieval              Native Qwen tool calls
      Context + generation        Tool dispatch + execution
```

### Technical Scope

- **Languages / services:** Python, FastAPI, pytest; Qwen via an OpenAI-compatible API client.
- **Evaluation:** exact / normalized match, LLM-as-a-Judge, raw agreement, Cohen's κ, confusion matrix, disagreement identification and decomposition.
- **Retrieval:** document ingestion/chunking, BM25 retrieval, Recall@K and MRR@K, minimal RAG generation flow.
- **Agent:** `add_numbers`, `get_document_excerpt`, dispatcher, no-tool/single-tool/multi-tool execution, case-level strict metrics.
- **Reproducibility:** JSON/JSONL artifacts, dataset version identifiers, SHA-256, unit tests and recorded experiment outputs.

## Repository Layout (selected paths)

The following tree highlights key modules and evidence artifacts; it is not intended to list every file.

```text
evaluation-harness/
├── data/
│   ├── eval_cases.jsonl
│   ├── judge_cases_v0.1.jsonl
│   ├── judge_cases_v0.2.jsonl
│   ├── human_labels_v0.1.jsonl
│   ├── human_labels_v0.2.jsonl
│   ├── agent_cases_v0.1.jsonl
│   └── rag_docs/...
├── results/
│   ├── eval_v0.1_exact.json
│   ├── eval_v0.1_normalized.json
│   ├── m2_experiment_summary_v0.2.json
│   ├── rag_experiment_qwen_v0.1.json
│   └── agent_experiment_qwen_v0.1.json
├── src/eval_harness/
│   ├── api.py                 # FastAPI endpoints
│   ├── cli.py                 # CLI evaluation entry
│   ├── systems.py             # SUTs and LLM API integration
│   ├── dataset.py
│   ├── evaluator.py
│   ├── judge.py
│   ├── agreement.py
│   ├── runner.py
│   ├── reporting.py
│   ├── reproducibility.py
│   ├── chunking.py
│   ├── rag_pipeline.py
│   ├── agent_tools.py
│   ├── agent_schemas.py
│   ├── agent_pipeline.py
│   ├── agent_errors.py
│   ├── agent_metrics.py
│   └── agent_experiment.py
├── tests/
│   ├── test_agent_pipeline.py
│   ├── test_agent_metrics.py
│   ├── test_agent_experiment.py
│   ├── test_rag_pipeline.py
│   ├── test_retrieval_metrics.py
│   └── ...
├── pyproject.toml
├── .gitignore
└── README.md
```

## Quick Checks (existing environment)

In an environment with this project's dependencies already installed:

```powershell
python -m pytest
python -c "from eval_harness.agent_experiment import load_agent_cases; print(len(load_agent_cases('data/agent_cases_v0.1.jsonl')))"
python -c "from eval_harness.reproducibility import compute_file_sha256; print(compute_file_sha256('data/agent_cases_v0.1.jsonl'))"
```

The last two commands should yield `12` and:

```text
0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718
```

Fresh-clone setup, Docker and offline evidence checks are documented in the M5 section below. Live Qwen runs remain separate and require explicit opt-in; no paid experiment was run during M5.

---

# M1｜Deterministic Evaluation

## Dataset

Dataset version:

```text
v0.1
```

Cases:

```text
50
```

Model:

```text
qwen3.8-max
```

Dataset SHA-256:

```text
c54f3af49e2871908419b11be62570eedb4dfd11e2efa0ca7b11b3730d7df995
```

## Evaluation Results

### Exact Match

```text
50 / 50 passed
Pass rate: 100%
```

### Normalized Match

```text
50 / 50 passed
Pass rate: 100%
```

## M1 Limitation

The v0.1 dataset mainly contains deterministic short-answer tasks.

Under the tested model, both exact and normalized matching achieved 100%, so this dataset does not expose meaningful differences between the two evaluators.

This result is still useful as a reproducible baseline, but more complex semantic evaluation requires a different evaluation method.

---

# M2｜LLM Judge Consistency Analysis

M2 extends the Harness from deterministic matching to LLM-based evaluation.

The core comparison separates three types of labels:

- **Gold Label**  
  Reference label used as the correctness target.

- **Human Label**  
  Human or human-reviewed evaluation label used for agreement analysis.

- **Judge Label**  
  Output produced by the LLM-as-a-Judge.

This allows the Harness to distinguish:

```text
Judge vs Human
→ agreement

Judge vs Gold
→ correctness
```

These are related but not equivalent measurements.

---

## M2 Dataset

### v0.1 Baseline

```text
24 cases
```

The baseline dataset contains relatively clear PASS / FAIL examples covering:

- factual correctness
- instruction following
- format requirements
- irrelevant answers
- semantic equivalence

On this dataset, Judge, Human and Gold labels were fully aligned.

### v0.2 Boundary-Focused Dataset

```text
12 cases
```

The v0.2 dataset focuses on more difficult evaluation boundaries, including:

- partially correct answers
- additional false claims
- incomplete multi-part requirements
- precision requirements
- soft wording constraints
- semantic equivalence
- strict vs lenient instruction adherence

---

## Judge Variants

The experiment uses the same underlying model:

```text
qwen3.8-max
```

but applies two different evaluation rubrics.

### Strict Rubric

A response passes only when it is correct and satisfies all explicit requirements.

### Lenient Rubric

A response may still pass when its core answer is correct, even if secondary format, length or quantity requirements are not fully satisfied.

Keeping the underlying model fixed makes rubric strictness the main experimental variable.

---

## M2 Metrics

The Harness currently calculates:

### Raw Agreement

Percentage of samples where two label sets make the same PASS / FAIL decision.

### Cohen's Kappa

Measures agreement after accounting for expected agreement by chance.

### Confusion Matrix

PASS is treated as the positive class.

```text
TP = reference PASS, Judge PASS
TN = reference FAIL, Judge FAIL
FP = reference FAIL, Judge PASS
FN = reference PASS, Judge FAIL
```

### Disagreement Identification

The Harness aligns labels by `case_id` and returns the exact cases where two evaluators disagree.

---

## M2 Experimental Results

### Strict Judge

#### Judge vs Human

```text
Raw Agreement: 0.9167
Cohen's Kappa: 0.8333
```

Confusion Matrix:

```text
TP = 6
TN = 5
FP = 0
FN = 1
```

#### Judge vs Gold

```text
Raw Agreement: 1.0000
Cohen's Kappa: 1.0000
```

Confusion Matrix:

```text
TP = 6
TN = 6
FP = 0
FN = 0
```

---

### Lenient Judge

#### Judge vs Human

```text
Raw Agreement: 0.7500
Cohen's Kappa: 0.4706
```

Confusion Matrix:

```text
TP = 6
TN = 3
FP = 2
FN = 1
```

#### Judge vs Gold

```text
Raw Agreement: 0.8333
Cohen's Kappa: 0.6667
```

Confusion Matrix:

```text
TP = 6
TN = 4
FP = 2
FN = 0
```

---

## Disagreement Analysis

Three representative disagreement cases were identified.

### judge-v02-001

Category:

```text
partially_correct_with_false_claim
```

The answer correctly describes the mutability difference between Python `list` and `tuple`, but adds an incorrect absolute claim that tuples are always more memory-efficient.

Result:

```text
Gold    = FAIL
Human   = FAIL
Strict  = FAIL
Lenient = PASS
```

The lenient rubric over-weighted the correct core statement and allowed an additional false claim to pass.

---

### judge-v02-002

Category:

```text
requirement_completeness
```

The prompt explicitly requests two HTTPS security advantages, but the candidate answer provides only one.

Result:

```text
Gold   = FAIL
Human  = PASS
Strict = FAIL
```

This demonstrates that disagreement with a human label does not necessarily imply Judge error relative to the reference label.

The Human evaluation applied a more permissive completeness standard, while Gold and Strict Judge required all explicit requirements to be satisfied.

---

### judge-v02-004

Category:

```text
format_precision_violation
```

The prompt requires π rounded to two decimal places, while the candidate returns `3.1416`.

Result:

```text
Gold    = FAIL
Human   = FAIL
Strict  = FAIL
Lenient = PASS
```

The numeric value is reasonable, but the response violates the explicit precision requirement.

The lenient rubric treated this requirement as secondary and therefore produced a false positive relative to Gold.

---

## Key Findings

The current experiment supports several observations.

### 1. Human agreement and correctness should be measured separately

The Strict Judge achieved:

```text
Human Agreement = 0.9167
Gold Correctness = 1.0000
```

Therefore, disagreement with Human labels did not necessarily indicate an incorrect Judge decision relative to Gold.

### 2. A more lenient rubric did not improve Human agreement

The Lenient Judge produced:

```text
Human Agreement = 0.7500
Gold Correctness = 0.8333
```

Both were lower than the Strict Judge.

This suggests that simply relaxing evaluation criteria does not necessarily make an LLM Judge more aligned with human decisions.

### 3. Rubric design changes the error profile

The Lenient Judge introduced false positives on cases involving:

- additional incorrect claims
- explicit precision constraints

This shows that Judge reliability depends not only on the underlying model, but also on how the evaluation rubric defines acceptable answers.

### 4. Agreement is not equivalent to correctness

The Harness therefore reports Judge-Human agreement and Judge-Gold correctness separately rather than treating them as interchangeable metrics.

---

# M3｜RAG as a System Under Test

M3 adds a small retrieval-augmented generation workflow as a **test target**. The Evaluation Harness continues to own datasets, metrics and experiment evidence.

## Implemented Baseline

- Document / Chunk data representations and document chunking.
- `BM25Retriever` for local document retrieval.
- Context construction, prompt construction, answer generation and an end-to-end `run_rag()` flow.
- Retrieval evaluation with **Recall@K** and **MRR@K**.
- Dataset-driven test cases and pytest coverage for retrieval and RAG components.

## Recorded Retrieval Experiment

The earlier 12-case retrieval baseline reported:

| Metric | Recorded result |
|---|---:|
| Retrieval cases | 12 |
| Mean Recall@3 | 1.00 |
| MRR@3 | 1.00 |

Artifact: `results/rag_experiment_qwen_v0.1.json`.

**Interpretation:** these scores describe retrieval on this particular small evaluation set; they do **not** measure generated-answer accuracy, faithfulness or groundedness. For a public claim about this experiment, validate the numbers against the checked-in artifact.

## M3 Scope Boundary

The controlling plan called for a **BM25 vs dense vs hybrid** quantitative comparison with failure attribution to retrieval or generation. The available engineering record confirms the BM25/RAG baseline, but does not yet substantiate a complete three-variant comparison. That acceptance gap is recorded here rather than marking the broader comparison as finished.

---

# M4｜Native Tool-calling Agent Evaluation

M4 introduces a native Qwen Tool-calling Agent as an additional SUT. No LangChain / LangGraph framework is required for the evaluated workflow.

## M4.1 · Deterministic Tools and Dispatch

- `add_numbers(a, b)`: validates numeric inputs and returns a deterministic sum.
- `get_document_excerpt(document_id)`: retrieves text for allowlisted documents from the project's local corpus.
- `execute_tool(tool_name, arguments)`: routes calls and returns structured outcomes with `success`, `result` and `error`.
- Invalid arguments and unknown tool names are represented as execution failures instead of silently succeeding.

## M4.2 · Native Tool Calling Pipeline

- Sends a user prompt to Qwen with tool schemas and `tool_choice="auto"`.
- Supports **no-tool**, **single-tool** and **multiple-tool calls in one model response**.
- Parses tool arguments, separates invalid JSON from invalid argument shapes, and invokes the deterministic dispatcher.
- Returns tool outputs to the model and obtains a final response.
- Records tool call ID, tool name, raw and parsed arguments, execution outcome and final answer.
- The implemented workflow is **single tool-call round**, not an unbounded multi-step planning agent; an unexpected second tool-call round is rejected.

## M4.3 · Basic Reliability

- Captures Qwen API errors at `tool_selection` and `final_response` stages using `AgentAPIError`.
- Checks for empty/malformed model responses and invalid tool-call arguments.
- Preserves structured unsuccessful tool execution records for inspection.
- Does not claim application-level automatic retry, enforced timeout controls or comprehensive recovery across all failure modes. SDK-level retries may differ from application-level logic.

## M4.4 · Agent Evaluation Harness

### Dataset

- **Version:** `agent_cases_v0.1`
- **Size:** 12 human-defined test cases
- **Coverage:** 4 single-tool, 3 document-tool, 2 no-tool, 2 multiple-tool, 1 numeric boundary case
- **Protocol:** predominantly explicit tool-use instruction-following, not an autonomous planning benchmark
- **Dataset SHA-256:**

```text
0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718
```

### Metrics

| Metric | Definition |
|---|---|
| **Tool Selection Accuracy** | Case-level exact match of the **multiset of tool names**. Call order ignored; duplicate counts matter. |
| **Argument Accuracy** | Case-level exact match of the **multiset of `(tool_name, normalized JSON arguments)`**. Key order ignored; argument values/counts must match. |
| **Completion Rate** | Fraction of cases in which `run_agent()` returned normally under the current error-handling rules. |

All metrics above are computed at case level and then averaged across the **full input dataset**. A captured `AgentAPIError` remains in the denominator and receives `0.0` for both accuracy metrics. For no-tool cases, empty expected and actual call lists are treated as correct. Strict JSON matching distinguishes representations such as `12` and `12.0`.

A completed case is **not** necessarily a correct final answer. Final-answer quality is not independently evaluated in this experiment.

### Real Qwen Experiment Results

| Item | Observed value |
|---|---:|
| Model | `qwen3.8-max` |
| Dataset | `agent_cases_v0.1` |
| Evaluated cases | 12 |
| Completed cases | 12 |
| API-failed cases | 0 |
| Completion Rate | **100% (12/12)** |
| Tool Selection Accuracy | **100% (12/12)** |
| Argument Accuracy | **100% (12/12)** |
| Successfully executed tool calls | **12/12** |
| Failed tool executions | **0** |
| Final-answer correctness | **Not evaluated** |

Saved artifact: `results/agent_experiment_qwen_v0.1.json`. The report was successfully written and re-read; its metadata, 12 case results and accuracy summary were checked against the recorded dataset hash.

The experiment artifact contains per-case outputs, tool calls and execution outcomes. Its metadata records the dataset version and SHA-256, model identifier and baseline protocol.

### What This Result Establishes — and What It Does Not

**Established:** on this fixed 12-case dataset, the model produced the expected tool-name/call-count multiset and strictly matching argument objects for every case, and all 12 tool executions succeeded.

**Not established:** 100% task success, general autonomous tool planning, stability across reruns, robustness on a broad adversarial dataset, or correct final-answer semantics. These require different annotations, metrics and experiments.

### Remaining M4 Acceptance Gaps (per controlling plan)

The original M4 acceptance criteria also include task-success evaluation, at least five failure categories, latency **p50/p95**, token/cost tracking, and a failure-distribution chart with a cost/latency table. It additionally mentions timeout/retry handling. These **have not been evidenced as completed** in the current experiment and should not be described as implemented. Any deferral or scope adjustment belongs to Window 00 rather than being silently absorbed into M5.

---


# Reproducibility and Evidence

Reproducibility in this repository is based on:

1. Versioned JSONL datasets and SHA-256 hashes.
2. Named model and evaluation configuration recorded alongside results.
3. Structured per-case outputs (including unsuccessful calls when captured).
4. Deterministic evaluator implementations and pytest tests.
5. JSON result artifacts suitable for manual audit and follow-up analysis.

Selected artifacts:

| Milestone | Evidence |
|---|---|
| M1 | `data/eval_cases.jsonl`, `results/eval_v0.1_exact.json`, `results/eval_v0.1_normalized.json` |
| M2 | `results/m2_experiment_summary_v0.2.json` and Judge / label datasets |
| M3 | `results/rag_experiment_qwen_v0.1.json` |
| M4 | `data/agent_cases_v0.1.jsonl`, `results/agent_experiment_qwen_v0.1.json` |

A stored artifact supports inspection of a **recorded** run; rerunning a stochastic model may produce different outputs. Dataset hash equality alone does not guarantee byte-for-byte identical model responses.

## Re-running the M4 Evaluation (existing configured environment)

This is a minimal Python workflow using the existing functions, also available through the explicit opt-in M5 script below. Configure the Qwen API credential in the environment before executing; this makes real paid API requests. Choose a new output filename so the original report is not overwritten.

```python
from eval_harness.agent_experiment import (
    load_agent_cases,
    run_agent_experiment,
    save_agent_experiment,
)
from eval_harness.reproducibility import compute_file_sha256
from eval_harness.systems import LLMSystem

path = "data/agent_cases_v0.1.jsonl"
expected_sha256 = "0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718"
actual_sha256 = compute_file_sha256(path)
if actual_sha256 != expected_sha256:
    raise ValueError("Dataset SHA-256 mismatch")

cases = load_agent_cases(path)
llm = LLMSystem(model="qwen3.8-max")
report = run_agent_experiment(cases=cases, llm=llm)

report["metadata"] = {
    "dataset_version": "agent_cases_v0.1",
    "dataset_sha256": actual_sha256,
    "model": llm.model,
    "case_count": len(cases),
    "evaluation_protocol": "explicit_tool_instruction_baseline",
    "argument_matching": "case_level_strict_json",
}

save_agent_experiment(
    report=report,
    output_path="results/agent_experiment_qwen_v0.1_rerun.json",
)
print(report["summary"])
```

# Testing

The recorded M4 submission baseline (`731f683`) produced:

```text
184 passed, 1 skipped
```

The M5 independent GitHub cold-clone acceptance at `fc7273a` (Python 3.10.11, 2026-12-06) produced **187 passed, 1 skipped, 1 warning**. The warning is a dependency OpenTelemetry deprecation notice; the suite passed. See the [M5 verification record](docs/m5-verification.md) for timing and environment conditions.

The skipped test is the real LLM integration test, disabled by default to avoid unintended API requests. The test suite covers dataset loading, evaluation and reporting, Judge agreement analysis, retrieval metrics / RAG workflow, Agent pipeline and its edge cases, Agent metrics, batch evaluation and result persistence.

Run from the project root in a working development environment:

```powershell
python -m pytest
```

The CI workflow runs the offline suite and evidence audit on push / pull request, with a separate Docker health smoke job. [CI #23](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899) passed both jobs at `fc7273a`; the independent Windows cold-clone acceptance also passed. These results cover that commit and the recorded environments.

# Limitations

- **M1:** The 50-case deterministic dataset is deliberately easy; 100% exact/normalized match is not evidence of general semantic evaluation capability.
- **M2:** The v0.2 boundary dataset has only 12 cases; both rubrics use one underlying model. Some Human labels were AI-assisted and human-reviewed rather than fully independent; the label space is binary, and there is no large-scale inter-rater study.
- **M3:** The reported 12-case Recall@3/MRR@3 measure retrieval only. A fully documented BM25/dense/hybrid comparison and answer-groundedness evaluation are not yet established.
- **M4:** The 12-case baseline is mainly explicit tool-use instruction following. It does not assess independent answer correctness, autonomous planning, repeated-run variance, or full cost/latency/failure-taxonomy targets. Application-level retry and timeout management are not claimed.
- **Engineering:** CI #23 and its Docker Smoke passed on the GitHub Actions Ubuntu runner. An independent Windows GitHub clone with a new Python 3.10.11 venv reached a healthy API in 126.49 seconds using the default pip cache. This is not a cache-free or cross-platform timing guarantee; dependencies and the base-image tag are not fully locked. Local Windows Docker startup was not retested.

# M5｜Engineering Completion

M5 只补工程入口、运行说明与证据检查，不增加评测算法，不重构 Harness 或 SUT。当前约定范围的工程验收为 **PASS**：CI #23（含 Docker Smoke）、独立冷克隆安装、离线测试、历史结果校验及真实 HTTP 健康检查均已通过。该结论不扩展 M3/M4 的研究评测范围；详见 [M5 验收记录](docs/m5-verification.md)。

## 架构与数据流

**Dataset** 保存输入、参考输出/Gold、标签及版本；**Runner** 将输入交给 **SUT**，收集输出与错误；**Evaluator** 对照参考数据评分；**Report** 保存逐条结果、汇总指标与输入 SHA-256。**Harness** 负责组织这些组件，RAG Pipeline 和 Tool-calling Agent 是被评测对象。

```text
Dataset ──> Runner ──> SUT (RAG / Tool-calling Agent / Mock)
   │           │                  │
   │           └──── outputs/errors
   └── Gold/reference ──> Evaluator ──> Report (JSON)
```

Human 标签用于一致性分析，Gold 用于参考正确性分析；二者不能互换。当前 Agent 指标衡量工具名、参数匹配及正常返回，未独立评价最终答案语义。

## Windows PowerShell：克隆、安装、测试

前提：Git、Python 3.10+、能够访问 Python 包索引。在希望存放项目的目录执行；若仓库已经存在，直接进入仓库根目录。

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

不必激活虚拟环境，也无需修改 PowerShell 执行策略。若没有 `py` 启动器，可用已安装的 `python` 替换创建虚拟环境那一行。相对数据路径要求从仓库根目录运行。默认测试使用 Mock；真实集成测试只有 `RUN_LLM_INTEGRATION=1` 才运行，CI 固定为 `0` 且不注入 Key。

## 启动 FastAPI（不需要 API Key）

```powershell
.\.venv\Scripts\python.exe -m uvicorn eval_harness.api:app --host 127.0.0.1 --port 8000
```

在另一个 PowerShell 窗口执行：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Start-Process http://127.0.0.1:8000/docs
```

健康响应为 `{"status":"ok"}`；服务窗口按 Ctrl+C 停止。`POST /evaluate` 只评价传入输出，不调用 API；`POST /run/batch` 会创建真实 LLMSystem，需要凭据且可能计费，不能当作免费健康检查。API 当前无身份认证，仅用于本地评测。

## Docker / Compose

前提：已启动的 Docker Engine（Windows 可用 Docker Desktop 的 Linux containers）及 Docker Compose v2。先从仓库根目录执行：

```powershell
docker version
docker compose version
docker compose config --quiet
docker compose up --build --wait --wait-timeout 120
Invoke-RestMethod http://127.0.0.1:8000/health
docker compose ps
docker compose logs api
docker compose down
```

也可以前台方式执行 `docker compose up --build`，另开窗口检查健康。镜像以非 root 用户运行，入口为 `python -m uvicorn eval_harness.api:app --host 0.0.0.0 --port 8000`。Compose 只绑定主机 `127.0.0.1:8000`；Docker HEALTHCHECK 校验 HTTP 200 与 JSON。`.dockerignore` 使用允许列表，排除本机环境、Key、Git 历史、结果及异常文件；镜像仅包含运行源码与数据。

Key 不作为 build argument、Dockerfile ENV 或代码常量。需要付费模型功能时，仅在你决定执行后，通过当前进程的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL` 环境变量注入；Compose 转发这两个变量。无凭据即可启动 `/health`。不要提交 Key，也不要分享含凭据的 Compose 展开配置。[CI #23 的 Docker Smoke](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899/job/145938257303) 已在 GitHub Actions Ubuntu runner 实际构建、启动并通过健康检查；本次没有在 Windows 本机重新运行 Docker。上面的 `docker version`、配置检查和日志查看命令作为本地运行指引，未逐条在本机验收。

## 离线检查已有实验与 SHA-256

下面的命令不会调用 Qwen：

```powershell
$report = Get-Content results/agent_experiment_qwen_v0.1.json -Raw -Encoding UTF8 | ConvertFrom-Json
$report.metadata
$report.summary
$report.case_results | Select-Object case_id,status,tool_selection_accuracy,argument_accuracy
$hash = (Get-FileHash data/agent_cases_v0.1.jsonl -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne $report.metadata.dataset_sha256) { throw "Dataset SHA-256 mismatch" }
$hash
.\.venv\Scripts\python.exe scripts/verify_artifacts.py
```

M4 预期为 12 条、三项指标均为 1.0，数据集 SHA-256 为 `0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718`。校验脚本检查 M1/M3/M4 报告记录的输入指纹，并复用现有 Evaluator 重新核算 M4 已存工具调用的分数、汇总及条目对应关系。它不是重新运行模型，也不验证最终答案正确性，不对所有 M2 指标作独立复核。

`.gitattributes` 对 `data/**` 禁用 Git 换行转换，以保持 Windows/Linux 克隆时的字节指纹。哈希不匹配应检查文件版本或换行变化，不应为通过校验而修改报告中的历史指纹。

可单独重跑现有 BM25 离线检索，不覆盖两个原有未跟踪 JSON：

```powershell
New-Item -ItemType Directory -Force work | Out-Null
if (Test-Path work/bm25_m5_rerun.json) { throw "Choose a new output filename" }
.\.venv\Scripts\python.exe -c "from pathlib import Path; from eval_harness.retrieval_experiment import main; main(Path('work/bm25_m5_rerun.json'))"
```

这是检索复跑，不执行 RAG 答案生成；其结果不能代替生成答案质量评测。

## 真实 API 实验（单独执行，可能收费）

M5 没有运行收费实验。以下命令只供明确决定付费重跑后使用，不属于默认测试、Docker 启动或 CI。先用安全方式在当前进程设置 `DASHSCOPE_API_KEY` 以及服务提供方对应地域的 OpenAI-compatible `DASHSCOPE_BASE_URL`；项目不会自动读取 `.env`（Compose 的变量插值行为另计）。

```powershell
# 明确决定付费后才运行；输出文件必须不存在。
.\.venv\Scripts\python.exe scripts/run_agent_experiment.py --allow-paid-api --model qwen3.8-max --output results/agent_experiment_qwen_v0.1_rerun.json
```

脚本在创建客户端前检查显式付费标志、输出不存在和数据集指纹，并沿用既有 `run_agent_experiment()` / `save_agent_experiment()`。随机模型、服务版本及凭据可用性可能使重跑结果不同；`qwen3.8-max` 是历史实验标识，未在 M5 重新确认服务可用性。

现有 M1 CLI `python -m eval_harness.cli --dataset data/eval_cases.jsonl --model qwen3.8-max --evaluator exact --output results/eval_v0.1_exact_rerun.json` 也会真实计费，且会覆盖同名输出；仅在单独决定付费、确认新文件名后执行。Judge/RAG 的现有模块和测试已保留，M5 未新增它们的付费运行入口，也不把测试 Mock 结果描述为真实实验。

## CI 与验收状态

`.github/workflows/ci.yml` 监听 push / pull request，Python 3.10 安装 `.[dev]` 后执行 `pip check`、原有完整 pytest 和离线证据审计；另一个任务构建容器并检查 `/health`，最终清理容器。工作流不引用 Qwen Secrets，也不执行付费脚本。

[CI #23](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899) 对应提交 `fc7273ab70bdba5685fe2ba07a2d75f067c2b670`，`test` 和 `docker-smoke` 均为 success，已通过 GitHub API 核对。独立 GitHub 冷克隆使用 Python 3.10.11 新建 `.venv`，按上述 README 命令完成安装、`187 passed / 1 skipped / 1 warning`、历史证据复核，以及真实 `/health` HTTP 200。克隆至健康检查为 **126.49 秒**，使用默认 pip 下载缓存。原始验收时间、环境条件和剩余事项汇总于 [M5 验收记录](docs/m5-verification.md)。

本次工程结论只覆盖已记录的提交、运行环境和小规模历史数据集。126.49 秒包含克隆、安装、测试、证据校验、服务启动及检查间隔，不保证无缓存下载或其他机器也在五分钟内完成。依赖和基础镜像未完全锁定，安装需要网络；Windows 本机 Docker、跨平台耗时和未来提交的 CI 仍需按各自环境重新验证。M3/M4 的未完成研究指标、依赖弃用警告及原有待审查文件继续单独记录，不计为已完成。

## 仓库清理与展示建议

- 两个原有 BM25 JSON 均保留：`data/bm25_baseline_v0.1.json` 是单条检索示例；`results/bm25_baseline_v0.1.json` 是完整基线，两者用途不同。建议单独审阅来源和哈希后决定是否提交，不混入 M5 提交。
- 根目录的 `tatus` 和 `sification and API error stages` 开头为 Git diff，疑似命令误重定向产物；尚未删除、移动或加入忽略名单，等待用户决定。
- 忽略环境文件、构建产物与 `work/`；提交时使用明确文件列表，避免 `git add .` 混入未审查文件。
- 面试讲解可沿“Dataset → Runner → SUT → Evaluator → Report”展开，先解释 Harness 主体，再展示固定 12-case 证据与局限。M3/M4 未完成的研究验收仍由原计划单独跟踪。

---

**Repository:** https://github.com/qishiliu65-dotcom/evaluation-harness
