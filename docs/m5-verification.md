# M5 Engineering Completion 验收记录

更新日期：2026-12-06（Asia/Shanghai）。工程验收目标提交：`fc7273ab70bdba5685fe2ba07a2d75f067c2b670`。

**结论：约定范围内的 M5 工程验收 PASS。** CI、Docker Smoke、独立 GitHub 冷克隆安装、默认离线测试、历史证据校验和真实 HTTP 健康检查均通过。该结论不表示 M3/M4 所有研究验收已完成，不表示通用任务成功率为 100%。运行入口见 [README](../README.md)。

## 证据来源与阶段结果

本记录合并 2026-12-05 的本机工程验收记录、2026-12-06 的独立冷克隆报告及 CI #23 运行信息。初次记录中的 Docker 缺失、GitHub 查询限流及尚未冷克隆是当时的阻塞；下表反映后续已取得的证据，不将此前的 PARTIAL 误写为当时就通过。

| 验收项 | 结果 | 实际证据与范围 |
|---|---|---|
| 初始离线基线 | PASS | M4 提交 `731f683` 的记录为 184 passed / 1 skipped；M5 增加 3 项付费入口拒绝路径测试，保留原测试 |
| GitHub Actions CI #23 | PASS | 对应 `fc7273a`，`test` 任务 success；通过 GitHub API 独立核对 |
| Docker Smoke | PASS | 同次运行的 `docker-smoke` 任务 success；Ubuntu runner 构建并启动 Compose，实际请求健康接口；不代表 Windows 本机 Docker 已重测 |
| 独立 GitHub 冷克隆 | PASS | 从 GitHub HTTPS 地址全新克隆，HEAD 为目标提交，初始/最终 Git 状态均干净；未复制旧仓库或复用旧 .venv |
| Python 3.10.11 安装 | PASS | 全新 .venv、系统 site-packages 禁用，按 README 安装 `.[dev]`；pip check 无破损依赖 |
| 完整默认 pytest | PASS | 冷克隆环境收集 188 项：187 passed / 1 skipped / 1 warning，pytest 内部耗时 20.42 秒 |
| 历史证据校验 | PASS | `scripts/verify_artifacts.py` 通过，未调用模型 |
| 实际 FastAPI /health | PASS | Uvicorn 监听 127.0.0.1:8000，HTTP 200，响应 `{"status":"ok"}`；检查后停止本次服务进程 |
| 克隆到健康检查计时 | PASS（本次条件） | 126.49 秒，包含默认 pip 缓存、检查与编排间隔；不是任意环境的五分钟保证 |

远端可访问证据：

- [CI #23 完整运行](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899)
- [test 任务](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899/job/145938256990)
- [docker-smoke 任务](https://github.com/qishiliu65-dotcom/evaluation-harness/actions/runs/47603962899/job/145938257303)
- [验收目标提交](https://github.com/qishiliu65-dotcom/evaluation-harness/commit/fc7273ab70bdba5685fe2ba07a2d75f067c2b670)

这次文档修订尚未提交或推送；以上远端成功记录属于 `fc7273a`，不冒充未来文档提交的 CI 结果。原始冷克隆日志、计时 JSON 与依赖列表保留在本地验收归档中；本文件内嵌必要结果，不依赖读者访问作者电脑上的绝对路径。

## 独立冷克隆的环境与耗时

冷克隆发生在独立临时目录，由 `git clone https://github.com/qishiliu65-dotcom/evaluation-harness.git` 获取仓库；不是本地 clone、worktree 或目录复制。

- 操作系统/终端：Windows / PowerShell；Python 3.10.11，64-bit。
- 新建环境：`py -3.10 -m venv .venv`；`include-system-site-packages = false`。Python prefix 和 eval_harness 导入路径都指向本次克隆目录。
- 安装命令：`.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`。没有为通过测试临时补装或修改项目依赖。
- 使用默认 pip 下载缓存，日志包含 `Using cached`；软件包重新安装进全新 .venv，未复用旧虚拟环境。这不是无缓存或全新操作系统验收。
- `RUN_LLM_INTEGRATION=0`，移除执行进程继承的 DASHSCOPE Key/Base URL 和 OPENAI Key。真实 API 测试跳过，没有运行付费实验或 `/run/batch`。

| 时间点（Asia/Shanghai） | 时间 |
|---|---|
| 开始克隆 | 2026-12-06 11:40:03.104 +08:00 |
| 健康检查成功 | 2026-12-06 11:42:09.598 +08:00 |
| 墙钟总耗时 | **126.49 秒（2 分 6.49 秒）** |

| 步骤 | 命令进程耗时（秒） |
|---|---:|
| GitHub clone | 3.83 |
| 创建 .venv | 6.57 |
| 安装 `.[dev]` | 45.32 |
| pip check | 0.59 |
| 完整默认 pytest | 23.74 |
| verify_artifacts.py | 0.64 |
| 服务启动到 HTTP 健康检查 | 2.61 |

命令耗时合计约 83.31 秒；总耗时还包含读取 README、核对离线保护和工具编排间隔，没有扣除这些时间。pytest 自身报告的 20.42 秒不包含全部进程启动开销。总时间按原始起止时间戳相减并保留小数精度计算。

安装版本包括 FastAPI 0.162.5、OpenAI 3.65.0、pytest 9.2.0、httpx 0.29.0、uvicorn 0.54.0、rank-bm25 0.2.2 和 OpenTelemetry API 1.46.1。这是一次依赖解析快照，不是新增版本锁定。

## 离线测试与历史实验复核的含义

冷克隆实跑结果：

```text
187 passed, 1 skipped, 1 warning in 20.42s
```

跳过的是默认禁用的真实 LLM 集成测试。没有通过 `-k` / `-m` 筛掉其他测试。唯一 warning 来自 FastAPI telemetry 对 `opentelemetry._logs` 的弃用导入，未影响测试或服务；未为去除警告修改核心代码或依赖。

证据脚本检查 [M1 exact](../results/eval_v0.1_exact.json) / [normalized](../results/eval_v0.1_normalized.json)、[M3 RAG](../results/rag_experiment_qwen_v0.1.json) 和 [M4 Agent](../results/agent_experiment_qwen_v0.1.json) 报告中的输入 SHA-256，并复用现有指标函数复核 M4 case ID、数量、已存工具调用和汇总。

M4 的 12 条历史记录仍为 completed 12/12、Tool Selection Accuracy 1.0、Argument Accuracy 1.0、Completion Rate 1.0。Agent 数据集 SHA-256：

```text
0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718
```

这是对已记录实验的本地审计，不是重新运行 Qwen。最终答案正确性未被独立评估；小规模数据上的准确率和正常完成率不能作为通用 Task Success，也不能替代 RAG 生成答案质量评测。M1–M4 实验数据未修改。

## README 运行命令的实际一致性

从仓库根目录按 README 执行创建环境、安装、pip check、设置离线开关、完整 pytest 和证据校验，均通过。Uvicorn 使用相同 Python、模块、host 和 port；为自动验收采用隐藏后台进程管理，实际调用 `Invoke-RestMethod`，另加 `Invoke-WebRequest` 记录 HTTP 状态。不是仅使用 TestClient。

冷克隆曾发现 README 的 `docs/m5-verification.md` 引用断链，以及 CI/Docker/冷克隆状态过时。本次将本文件纳入明确暂存范围，并同步 README。文档在本次获准提交、推送后才会出现在 GitHub；当前没有擅自提交或推送。

## 未完成事项与适用限制

- Docker 的成功证据来自 GitHub Actions Ubuntu runner，没有把它写成 Windows 本机 Docker 的实跑结果。
- 无缓存安装、多平台/多机器耗时、未来依赖版本与未来提交仍需分别验证。依赖和基础镜像 tag 未完全锁定，安装需要网络；126.49 秒不能推广为任意环境保证。
- OpenTelemetry 弃用警告仍存在，没有声称已修复。
- M3 的 BM25/dense/hybrid 完整比较、生成答案质量；M4 的独立最终答案/Task Success、成本、token、延迟 p50/p95、系统性失败分类及应用层 timeout/retry 等未完成或未有完整证据，继续按原研究计划跟踪。
- 原有两个未跟踪 BM25 JSON 与两个异常文件不在本次处理或暂存范围内，未删除、移动或改写。它们的去留仍需单独审阅，不把仓库清理宣称为全部完成。
- 这次只修订 README 与本验收记录，不开发新功能，不改核心代码，不调用收费 API。

## 本轮文档收尾复查（2026-12-06）

在原仓库 Python 3.10.11 / pytest 9.1.1 环境重新运行默认离线 pytest，结果为 `187 passed, 1 skipped in 1.84s`，此次原环境未出现冷克隆环境中的依赖 warning；两次环境的依赖版本不同，不据此宣称弃用问题已修复。`scripts/verify_artifacts.py` 再次通过。

README 与本文件的全部相对链接目标均存在；`git diff --check` 和暂存差异空白检查通过。M1–M4 实验章节与基准提交保持一致，核心代码、数据及实验结果没有 Git 差异。本轮只将 `README.md` 和 `docs/m5-verification.md` 纳入暂存范围，不提交或推送。GitHub 上的断链将在这两个文件经授权提交、推送后消除。
