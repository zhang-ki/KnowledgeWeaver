# KnowledgeWeaver

Multi-source Knowledge Intelligence, Agentic Retrieval, and Knowledge Evolution Platform — 多源异构知识理解、13 工具自主调查与知识演化分析引擎。

## 核心能力

- **多源结构化入库与仓库联合索引**：支持本地目录与 GitHub 仓库（branch / tag / commit）、PDF、DOCX、Markdown/TXT/HTML；`python_repo` 知识源默认联合索引 Python 代码（`.py` AST 与符号/调用图）及同仓库 README、Markdown/TXT/HTML 设计文档，支持跨 Generation 复用未变更块向量。
- **显式意图识别与动态路由（`agent/intent/`）**：在 13 工具原生 Function Calling 前新增单次结构化意图识别与动态路由层，支持 10 类主/次意图、实体大小写保护、多轮指代消解/独立话题去噪、`QNA` vs `INVESTIGATION` 差异化执行预算（`NON_KNOWLEDGE=0` / `LIGHT=3` / `STANDARD=6` / `DEEP=12` 工具上限）、异常 fail-open 降级与 `intentTrace` 可观测轨迹；可通过 `KW_INTENT_RECOGNITION_ENABLED`（默认 `true`）、`KW_INTENT_TIMEOUT_SECONDS`、`KW_INTENT_MAX_OUTPUT_TOKENS` 配置。
- **13 工具原生 Function Calling Agent**：
  - 6 个多通道检索工具：`bm25`、`dense`、`symbol`、`entity`、`graph`、`hybrid`
  - 4 个知识发现与精读工具：`list_sources`、`get_document_outline`、`read_context`（`parent`/`surrounding`/`range`，支持代码行号与 PDF 页码）、`grep_text`（字面与正则，支持历史版本）
  - 3 个知识演化与调用链工具：`list_source_revisions`（支持分支、Commit 前缀、ISO 日期范围 `since`/`until` 与 `offset`/`limit` 分页）、`diff_versions`（文件、文本 Hunk、Python AST 签名/默认值、调用关系、语义摘要五层 Diff 与上游影响分析，支持双版本证据引用）、`trace_call_graph`（跨文件/跨版本调用方与被调方追踪）
- **版本追踪与证据闭环**：`SourceRevision` 与 `Generation` 严格绑定，支持历史快照只读检索、双版本可校验引用（`allow_historical=true`）与完整 Agent Investigation Trace。
- **独立产品与 KnowSphere 平台联调**：提供 FastAPI（`/v1/*`）、CLI（`kw`）、Streamlit 工作台及 RabbitMQ `kw-external-v1` 双队列隔离桥接（`kw.commands` 问答任务通道与 `kw.commands.mutations` 资源变更通道独立消费，防止变更占满预取阻塞问答）。

## 入口与文档

- **显式意图识别架构与评测报告**：
  - [docs/implementation/INTENT_ROUTING_ARCHITECTURE.md](docs/implementation/INTENT_ROUTING_ARCHITECTURE.md)
  - [docs/implementation/INTENT_EVAL_REPORT_2026-12-23.md](docs/implementation/INTENT_EVAL_REPORT_2026-12-23.md)（150 题 dev/test 独立测试集实测 + 真实模型 A/B 评测）
- **Agent 工具与知识演化指南**：[docs/user/AGENT_TOOLS_AND_EVOLUTION.md](docs/user/AGENT_TOOLS_AND_EVOLUTION.md)
- **本地部署与日常使用**：[docs/user/LOCAL_USAGE.md](docs/user/LOCAL_USAGE.md)
- **阶段交付与独立验收记录**：
  - [docs/deliveries/AGENT-TOOLS-EVOLUTION-DELIVERY-20261208.md](docs/deliveries/AGENT-TOOLS-EVOLUTION-DELIVERY-20261208.md)
  - [docs/deliveries/AGENT-TOOLS-EVOLUTION-ACCEPTANCE-20261208.md](docs/deliveries/AGENT-TOOLS-EVOLUTION-ACCEPTANCE-20261208.md)
- **历史冻结规划基线（KW-P0-2026-11-18）**：[docs/planning/RESTART_PLAN.md](docs/planning/RESTART_PLAN.md)、[docs/planning/ARCHITECTURE.md](docs/planning/ARCHITECTURE.md)、[docs/planning/INTERFACES.md](docs/planning/INTERFACES.md)、[PLAN_MANIFEST.json](PLAN_MANIFEST.json)

## 快速启动与 CLI

- **联合启停（KnowSphere + KnowledgeWeaver + 本地模型 + MQ Bridge）**：`D:\agent\KnowSphere\scripts\start-all.ps1` / `stop-all.ps1`
- **KW 独立启停**：[scripts/start-kw.ps1](scripts/start-kw.ps1) / [scripts/stop-kw.ps1](scripts/stop-kw.ps1)（前台轻量入口：[infra/start-local.ps1](infra/start-local.ps1)）
- **CLI 命令**：
  - 基础运维与检索：`kw doctor` / `kw serve` / `kw ui` / `kw mq-bridge` / `kw sources` / `kw ingest` / `kw search` / `kw investigate` / `kw evaluate`
  - 演化与深度探索：`kw github-add` / `kw source-refresh` / `kw revisions` / `kw diff` / `kw outline` / `kw read-context` / `kw grep` / `kw call-graph`

## 边界说明

- **受保护契约文件**：`src/knowledge_weaver/models/contracts.py`、`src/knowledge_weaver/ports/__init__.py`、`pyproject.toml`、`uv.lock`、`tests/fixtures/**` 与 `PLAN_MANIFEST.json` 保持冻结；严格扩展 Ruff 扫描中剩余诊断仅存在于上述受保护文件及顶层 `models` 导出模块中。
- **诚实范围边界**：正式 Gold G3 与研究 Benchmark 评测保持 `DEFERRED`；在线 `github.com` 私有仓库实机闭环需用户提供授权私有测试仓库及服务端 `KW_GITHUB_TOKEN`。
