# Evaluation Harness

一个用于评测 AI 系统的可复现、可测试的 **LLM Evaluation Harness**。本项目的主体是评测框架；RAG Pipeline 与 Tool-calling Agent 作为 **Systems Under Test (SUTs)** 接入，而非将项目演变成聊天机器人或 Agent Demo。

核心目标：**可运行 → 可复现 → 可比较 → 可解释 → 可验证**。

- 统一管理测试数据、人工/参考标签、模型输出和评测结果。
- 支持 deterministic evaluation、LLM-as-a-Judge、一致性及分歧分析。
- 将 BM25/RAG 和 native tool-calling Agent 作为被测对象，记录结构化实验结果。
- 使用 pytest、版本化数据集及 SHA-256 保留可追溯的工程证据。

> **项目状态（截至 2026-12-05）**：M0–M2 已完成；M3 已完成 BM25/RAG 基线但原计划的三种检索变体对比尚无完整验收证据；M4 的核心 Agent 工程与真实 12-case 评测已完成，但原计划的 Task Success、延迟/成本和系统性失败分类尚未完成；M5 尚未开始。阶段状态与原计划验收标准分开记录，避免过度声称。

## Milestone Overview

| Milestone | 当前状态 | 主要产出 |
|---|---|---|
| **M0 · Skeleton** | 完成 | FastAPI `/health`、pytest、Git/GitHub、GitHub Actions CI 基础 |
| **M1 · Deterministic Evaluation** | 完成 | SUT 抽象、CLI/API、50-case 数据集、两类匹配评测器、结果文件 |
| **M2 · Judge Consistency** | 完成 | LLM-as-a-Judge、Human/Gold/Judge、κ/混淆矩阵/分歧分析、rubric 实验 |
| **M3 · RAG SUT** | 基线完成；全项待核验 | 文档/Chunk、BM25、RAG Pipeline、Recall@K/MRR；三变体比较未证实 |
| **M4 · Agent SUT** | 核心实现与基线实验完成；全项待补 | Native Qwen Tool Calling、两种工具、batch metrics、12-case 真实实验 |
| **M5 · Engineering Completion** | 待开始 | Docker Compose、一键复现、CI 核验、README/架构/技术文章、冷启动验收 |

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

The fully documented **fresh-clone dependency setup**, Docker Compose startup and a single-command experiment rerun are **M5 deliverables**, not yet claimed as verified. Live Qwen experiments require valid credentials configured through environment variables and incur API charges; never commit credentials.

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

This is a minimal Python workflow using the existing functions, **not yet a single-command M5 entry point**. Configure the Qwen API credential in the environment before executing; this makes real paid API requests. Choose a new output filename so the original report is not overwritten.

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

The latest recorded full test run at the M4 submission (`731f683`) produced:

```text
184 passed, 1 skipped
```

The skipped test is the real LLM integration test, disabled by default to avoid unintended API requests. The test suite covers dataset loading, evaluation and reporting, Judge agreement analysis, retrieval metrics / RAG workflow, Agent pipeline and its edge cases, Agent metrics, batch evaluation and result persistence.

Run from the project root in a working development environment:

```powershell
python -m pytest
```

The GitHub Actions workflow was established during M0; verifying a **fresh** CI run and clean-environment setup remains part of M5 acceptance.

# Limitations

- **M1:** The 50-case deterministic dataset is deliberately easy; 100% exact/normalized match is not evidence of general semantic evaluation capability.
- **M2:** The v0.2 boundary dataset has only 12 cases; both rubrics use one underlying model. Some Human labels were AI-assisted and human-reviewed rather than fully independent; the label space is binary, and there is no large-scale inter-rater study.
- **M3:** The reported 12-case Recall@3/MRR@3 measure retrieval only. A fully documented BM25/dense/hybrid comparison and answer-groundedness evaluation are not yet established.
- **M4:** The 12-case baseline is mainly explicit tool-use instruction following. It does not assess independent answer correctness, autonomous planning, repeated-run variance, or full cost/latency/failure-taxonomy targets. Application-level retry and timeout management are not claimed.
- **Engineering:** Fresh-clone setup and Docker Compose boot have not yet passed M5 verification.

# M5｜Engineering Completion (next milestone)

M5 is **engineering closure**, not a new AI framework or an additional RAG/Agent capability sprint. The controlling plan sets a clear acceptance outcome: **a new developer can clone the repository and get the project running within five minutes**.

### Priority 0 · Runnable and Reproducible

1. **Docker / Compose:** provide a minimal `Dockerfile` and `compose.yaml` or `docker-compose.yml` for one-command `docker compose up`, with the existing FastAPI health endpoint available. Never bake API credentials into an image.
2. **Fresh-clone verification:** document dependency setup, environment variables, health check and pytest commands. Actually test the setup in a clean environment and record steps / blockers.
3. **Experiment commands:** add a clear, repeatable invocation for deterministic / Judge / RAG / Agent evaluation as supported by current modules. Keep live-API runs explicit and opt-in, and preserve dataset hash/model/outputs.
4. **CI:** verify that push / pull request automation runs the offline test suite without needing real API secrets. Do not treat an old successful local run as proof of current CI success.

### Priority 1 · Evidence and Presentation

5. **README six questions:** explain the problem, system architecture, how to run it, real evaluation tables, limitations, and next steps. Keep metric meanings and dataset size visible.
6. **Architecture / interview narrative:** provide a compact flow diagram and be able to explain the data path, Judge-vs-Gold distinction, what the RAG / Agent SUTs do, and how errors are exposed.
7. **Technical article:** write *Why Agreement Is Not Correctness* (`为什么一致率不等于正确性`) based on the actual M2 strict/lenient results rather than general claims.
8. **Repository cleanup:** investigate stray local files, ensure no API key or sensitive data in committed artifacts, and keep unrelated BM25 baseline JSON files out of accidental commits until reviewed.

### M5 Acceptance Checklist

- [ ] `docker compose up` works from a clean checkout and the health endpoint responds.
- [ ] A fresh reviewer can follow README setup, run offline tests, and inspect a saved experiment within five minutes (measured in a clean environment).
- [ ] CI runs the offline test suite successfully on a fresh commit / PR.
- [ ] Documented experiment commands either reproduce offline results or explicitly disclose live API prerequisites, costs and non-determinism.
- [ ] README answers the six questions above; architecture and limitations are consistent with committed artifacts.
- [ ] Technical article and concise project interview walkthrough are completed.
- [ ] Repository contains no accidental scratch files or exposed credentials.

**Scope control:** Unfinished M3/M4 research or evaluation acceptance items are tracked separately for Window 00 to prioritize. They are not silently marked complete, nor automatically made prerequisites for M5 engineering closure.

---

**Repository:** https://github.com/qishiliu65-dotcom/evaluation-harness
