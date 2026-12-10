# KnowledgeWeaver Agent 工具体系扩展与知识演化能力最终交付报告

- **交付日期**：`2026-12-08`
- **关联 CR**：[CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md](file:///D:/codex/1190/KnowledgeWeaver/docs/changes/CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md)
- **功能使用文档**：[AGENT_TOOLS_AND_EVOLUTION.md](file:///D:/codex/1190/KnowledgeWeaver/docs/user/AGENT_TOOLS_AND_EVOLUTION.md)
- **仓库与分支**：`D:\codex\1190\KnowledgeWeaver`（`task/b08-product`；前置基线 `2a523d3` 已推至 `origin/task/b08-product`，KnowSphere 前置基线 `a43c0cf` 已推至 `origin/integration`）

---

## 1. B01–B15 工作项完成清单

| 编号 | 工作内容 | 交付模块与核心产出 | 状态 |
|---|---|---|---|
| **B01** | 现有工具与数据模型梳理 | [CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md](file:///D:/codex/1190/KnowledgeWeaver/docs/changes/CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md) | 已完成 |
| **B02** | 统一工具注册与调用扩展 | [registry.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/registry.py)、[workspace_reader.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/workspace_reader.py)、[models.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/evolution/models.py)（Draft202012 JSON Schema 校验 + 作用域越权 fail-closed 拦截） | 已完成 |
| **B03** | `list_sources` | [discovery_and_reading.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/discovery_and_reading.py)（类型/状态/来源过滤、分页、Generation/文档/文件/版本统计、GitHub 元数据） | 已完成 |
| **B04** | `get_document_outline` | [discovery_and_reading.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/discovery_and_reading.py)（Markdown 标题层级、PDF 页码/章节、DOCX 章节层级、Python AST 类/方法/函数大纲） | 已完成 |
| **B05** | `read_context` | [discovery_and_reading.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/discovery_and_reading.py)（`parent` / `surrounding` / `range` 行号与 PDF 页码读取、长度预算截断） | 已完成 |
| **B06** | `grep_text` | [discovery_and_reading.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/discovery_and_reading.py)（真实字面与正则匹配、大小写开关、`path_glob`、`revision_id` 历史搜索、上下文行与 `evidence_id`） | 已完成 |
| **B07** | `SourceRevision` 数据模型 | [schema.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/storage/schema.py)、[0003_source_revisions_and_github.py](file:///D:/codex/1190/KnowledgeWeaver/migrations/versions/0003_source_revisions_and_github.py)（`github_sources`、`source_revisions`、`generation_source_revisions`） | 已完成 |
| **B08** | GitHub Repository Source | [github_source.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/evolution/github_source.py)（URL 校验、公私库支持、安全 `git` 参数、Branch/Tag/Commit 解析、裸镜像增量 `fetch origin`、ZipSlip 防护快照提取与历史版本恢复、Token 脱敏） | 已完成 |
| **B09** | `Generation` 与 `SourceRevision` 关联 | [pipeline.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/storage/pipeline.py)（首次/刷新导入按 `(source_id, manifest_hash)` 去重落库 `SourceRevision` 并维护父版本链，每次发布 `Generation` 自动写入 `generation_source_revisions`，兼容本地 PDF/DOCX/MD/Python 来源） | 已完成 |
| **B10** | `list_source_revisions` | [evolution_tools.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/evolution_tools.py)（历史版本列表、Commit SHA/分支/Tag/导入时间/父版本/关联 Generation 查询） | 已完成 |
| **B11** | `diff_versions`（5 层差异） | [diff_engine.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/evolution/diff_engine.py)、[evolution_tools.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/evolution_tools.py)（文件级+相似度重命名检测、Unified 文本 Hunk、Python AST 结构差异、调用图差异、LLM/确定性双版本证据语义总结） | 已完成 |
| **B12** | `trace_call_graph` & 跨版本影响分析 | [call_graph.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/evolution/call_graph.py)、[evolution_tools.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/tools/evolution_tools.py)（`callers`/`callees`/`both` 多跳跨文件与历史版本追踪 + `analyze_version_impact`） | 已完成 |
| **B13** | Agent 13 工具协作与 Trace 集成 | [service.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/agent/service.py)、[evidence.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/agent/evidence.py)（13 工具原生 Function Calling 注册、工具选择指引、统一 `BudgetLedger`、双版本历史引用校验、目录类问题回答支持、完整 Investigation Trace） | 已完成 |
| **B14** | FastAPI / CLI / Streamlit UI 配套 | [app.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/api/app.py)、[models.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/api/models.py)、[runtime.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/api/runtime.py)、[cli.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/cli.py)、[ui/app.py](file:///D:/codex/1190/KnowledgeWeaver/src/knowledge_weaver/ui/app.py)（新增 8 个 REST 端点、8 个 CLI 子命令、UI 保留全部原有 5 个标签页并新增 GitHub 导入/刷新、`Versions & Diff` 与 `Outline, Grep & Calls` 标签页） | 已完成 |
| **B15** | 端到端场景 A–F 串联与文档交付 | [test_agent_tools_and_evolution.py](file:///D:/codex/1190/KnowledgeWeaver/tests/b08/test_agent_tools_and_evolution.py)、真实云端 `deepseek-v4.1-flash` 实测、用户指南与本交付报告 | 已完成 |

---

## 2. 实际变更文件清单（受保护文件 0 变更）

### 新增文件
- `src/knowledge_weaver/evolution/__init__.py`（60 行）
- `src/knowledge_weaver/evolution/models.py`（271 行）
- `src/knowledge_weaver/evolution/github_source.py`（382 行）
- `src/knowledge_weaver/evolution/diff_engine.py`（688 行）
- `src/knowledge_weaver/evolution/call_graph.py`（316 行）
- `src/knowledge_weaver/tools/__init__.py`（47 行）
- `src/knowledge_weaver/tools/registry.py`（152 行）
- `src/knowledge_weaver/tools/workspace_reader.py`（960 行）
- `src/knowledge_weaver/tools/discovery_and_reading.py`（1013 行）
- `src/knowledge_weaver/tools/evolution_tools.py`（314 行）
- `migrations/versions/0003_source_revisions_and_github.py`（97 行）
- `tests/b08/test_agent_tools_and_evolution.py`（1851 行）
- `docs/changes/CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md`（26 行）
- `docs/user/AGENT_TOOLS_AND_EVOLUTION.md`（194 行）
- `docs/deliveries/AGENT-TOOLS-EVOLUTION-DELIVERY-20261208.md`（本文档）

### 修改文件
- `src/knowledge_weaver/agent/evidence.py`（+1/-1）
- `src/knowledge_weaver/agent/service.py`（+290）
- `src/knowledge_weaver/api/app.py`（+115）
- `src/knowledge_weaver/api/models.py`（+74）
- `src/knowledge_weaver/api/runtime.py`（+531）
- `src/knowledge_weaver/cli.py`（+212）
- `src/knowledge_weaver/storage/pipeline.py`（+115）
- `src/knowledge_weaver/storage/schema.py`（+42）
- `src/knowledge_weaver/ui/app.py`（+452）

### 受保护文件核验
`git diff --name-only -- src/knowledge_weaver/models/contracts.py src/knowledge_weaver/ports/__init__.py pyproject.toml uv.lock PLAN_MANIFEST.json tests/fixtures` 输出为空（**0 修改**）。

---

## 3. 完整场景 A–F 实际运行验证结果

### 3.1 静态质量与数据库迁移核验
- `ruff check src tests migrations/versions/0003_source_revisions_and_github.py`：**0 errors**（`All checks passed!`）
- 严格 `ruff`（`E,F,W,I,B,UP,SIM,C4,ARG,PIE,RET,PERF,BLE,RUF100`）：**0 errors**（`All checks passed!`）
- `mypy src/knowledge_weaver`（`strict = true`）：**0 errors**（`Success: no issues found in 101 source files`）
- Alembic `0003_source_revisions_and_github.py`：`upgrade()` → 幂等复跑 → `downgrade()` → 再次 `upgrade()` 在 SQLite 内存库实测通过。

### 3.2 端到端场景 A–F 自动化测试（`tests/b08/test_agent_tools_and_evolution.py`，11/11 PASSED）
使用真实 `git init --bare` 仓库 + 真实 `ManifestBuilder` / `StructuralParser` / `StructuralChunker` / `KnowledgeExtractor` 流水线验证：
- **场景 A（GitHub 首次导入）**：解析 URL → 克隆裸镜像 → 解析默认分支与 Commit SHA → 安全解压不可变快照 → 运行 Manifest/解析/切块/抽取。
- **场景 B（GitHub 刷新更新）**：推送 v2 提交（新增 `app/audit.py`、修改 `app/auth.py` 与 `app/service.py`、重命名 `app/legacy.py` → `app/compat.py`）→ `fetch origin` 检测 `changed=True` → 生成新 Revision 并保持 `parent_commit == v1_sha`；无变更刷新返回 `changed=False`；支持按 Tag (`v1.0.0`) / Commit SHA 恢复 v1 完整快照；Token 在异常时自动 `[REDACTED]`。
- **场景 C（5 层历史版本差异）**：文件差异（含 `app/legacy.py` → `app/compat.py` 相似度重命名识别）、Unified Text Hunks、Python AST 结构差异（`verify_token` 新增 `strict: bool`、`legacy_check` 删除、`validate_signature`/`record_audit` 新增）、调用图差异（新增 `verify_token → record_audit`、删除 `verify_token → legacy_check`）、LLM 回调与离线确定性语义摘要均通过，附带双版本 `evidence_id`。
- **场景 D（复杂代码分析）**：`get_document_outline`（Python + Markdown + PDF + DOCX 四格式）+ `read_context`（`parent`/`surrounding`/`range` 行号与 PDF 页码）+ `grep_text`（字面 `HTTP_422`/`WINOGRAD_MIN_INPUT_SHAPE`、正则 `KW_MULTI_\w+`、历史 v1 `legacy_check`）+ `trace_call_graph`（2 跳跨文件 `RequestRouter.dispatch → handle_request → verify_token → validate_signature/record_audit` 及历史 v1 调用图对比）。
- **场景 E（跨版本影响分析）**：`analyze_version_impact` 识别出变更符号 `verify_token`、直接调用方 `handle_request`、受影响模块 `app/service.py` 以及新增/移除依赖列表。
- **场景 F（多工具自主协作）**：全量 13 工具接入 `AgentServiceImpl`，完成多轮串行与并行工具调用、双版本引用核验、目录类问答与 Investigation Trace 记录。
- **B14 入口全覆盖**：9 个 FastAPI 端点（`/v1/sources` 过滤 + 8 个新端点）、8 个 CLI 子命令与 `KwApiClient` 全部通过测试。

### 3.3 真实云端模型（`deepseek-v4.1-flash`）13 工具原生 Function Calling 实测记录

通过 `CloudGenerationProvider` 调用真实云端 `deepseek-v4.1-flash`（全部 13 个工具一次性注册进 `tools`），实测三个自然语言任务：

1. **场景 F：`"分析这个仓库最近两个版本的主要架构变化，以及可能影响的模块。"`**
   - 状态：`answered`（`unanswered: []`，耗时 `15.6s`，5 次工具调用）
   - 模型自主调用链：`list_sources()` → `list_source_revisions(source_id=...)` → `diff_versions(..., detail_level="full", include_impact=True)` → `read_context(mode="range", path="app/service.py", line_start=1, line_end=20)`
   - 产出：**9 条结论**，全部绑定 **18 个通过核验的双版本 `evidence_id`**，准确指出文件 4→5 变化、`app/audit.py` 新增、`app/legacy.py → app/compat.py` 重命名、`verify_token(token, strict=True)` 签名破坏性风险以及 `RequestRouter.dispatch → handle_request → verify_token` 影响传导链。
2. **大纲与精读：`"先查看有哪些知识源，再查看 app/service.py 的大纲并读取 handle_request 函数的完整代码。"`**
   - 状态：`answered`（耗时 `8.6s`，3 次工具调用）
   - 模型自主调用链：第 1 轮并行调用 `list_sources()` + `get_document_outline(path="app/service.py")` → 第 2 轮调用 `read_context(mode="range", path="app/service.py", line_start=1, line_end=15)`
   - 产出：**4 条结论**（4 个核验 `evidence_id`），准确列出类/方法/函数行号范围及 `handle_request` 完整逻辑。
3. **精确 Grep + 双向调用图：`"常量 HTTP_422 在哪些文件中出现？另外请分析 verify_token 在当前版本中被谁调用、又调用了哪些函数。"`**
   - 状态：`answered`（耗时 `10.4s`，4 次工具调用）
   - 模型自主调用链：第 1 轮并行调用 `grep_text(pattern="HTTP_422", context_lines=2)` + `trace_call_graph(symbol="verify_token", direction="both", max_depth=2)` → 第 2 轮并行 `read_context` 精读 `app/auth.py` 与 `app/service.py`
   - 产出：**5 条结论**（8 个核验 `evidence_id`），精确指出 `app/auth.py` 第 7 行、`app/service.py` 第 3/13 行、2 跳上游调用链及下游被调函数。

---

## 4. 离线全量回归与运行环境说明

- **离线全量 pytest 回归（12 个测试目录）**：**497 passed，0 failed**（1 skipped 为 Windows 非管理员符号链接测试，9 deselected 为 `@pytest.mark.service` / `@pytest.mark.live_model`）：
  - `tests/contracts` (6) · `tests/b00` (11) · `tests/b01` (35, 1 skipped) · `tests/b02` (63) · `tests/b03` (28) · `tests/b04` (21) · `tests/b05` (16) · `tests/b06` (27) · `tests/b07` (172) · `tests/b08` (63，含新增 B02–B15 & 场景 A–F 共 11 项测试) · `tests/e2e` (1) · `tests/vertical_slice` (54)
- **环境与容器状态如实记录**：
  - 本机 Windows 当前未启用 Hypervisor（`HypervisorPresent = False`），Docker Desktop 容器引擎无法拉起，因此标记为 `@pytest.mark.service` 的实机 PostgreSQL / Qdrant 容器集成测试与实时 `alembic upgrade head`（对 PostgreSQL 实例）需待本机开启 Hyper-V/虚拟化并重启宿主机后执行。
  - Alembic 迁移脚本 `0003_source_revisions_and_github.py`、`GitHubRepoSyncer` 真实 Git 同步/刷新/快照恢复、全部 13 工具及真实云端 `deepseek-v4.1-flash` 端到端自主协作均已实测通过。

---

## 5. API / CLI / UI / MQ Bridge 联调完善补充记录

- **FastAPI 与 `LocalProduct` 完善**：
  - `GET /v1/evidence/{evidence_id}` 支持 `allow_historical`（默认 `true`），对 `diff_versions` / 历史版本 `grep_text` / `trace_call_graph` 产生的跨版本引用回退至同 Corpus 历史快照检索并返回 `is_historical`、`revision_id` 与 `commit_sha`，消除双版本引用 404；
  - `POST /v1/sources/github` 与 `POST /v1/sources/{source_id}/refresh` 仅在入库流水线真正成功后推进 `last_commit_sha`，并支持对同一提交失败任务的幂等重试与遗留未入库提交恢复；
  - `POST /v1/sources/{source_id}/refresh` 增加可选 `corpus_id` 多空间隔离校验与 `parent_commit`/`commit_message`/`author`/`synced_at` 元数据；
  - `GET /v1/sources/{source_id}/revisions` 在尚无已发布 Generation 时平滑返回空版本列表（不再误报 409）；
  - 修复 `submit_investigation` 失败重试时的 `stored_request_payload` 双重嵌套、`/v1/graphs` / `/v1/outline` / `/v1/call-graph` 逗号分隔 `source_ids` 规范化、Starlette `HTTP_422` 弃用告警，并清理 `runtime.py` 中未使用的 `_MAX_INVESTIGATION_SECONDS` 及 `token` 的 `repr=False` 脱敏保护。
- **CLI 与 Streamlit UI 完善**：
  - 修复 `kw doctor` 忽略 `KW_API_URL`、误报可选 `KW_QDRANT_API_KEY` 缺失及硬编码 `external_providers: disabled` 问题；修复 `github-add` / `source-refresh` 的 `--strict` 开关并新增 `kw sources` 与多空间 `--corpus-id` 参数；
  - 修复 `KwApiClient.get_graph` 多来源参数序列化、`KwApiClient.read_context` 缺失 `revision_id` 以及 `Graph Explorer` 超过 API 上限（`max_hops=3`, `max_edges=200`）问题；在 `Outline, Grep & Calls` 新增交互式 **Context Reader**（同时支持代码/Markdown 行号区间与 PDF `Page Start`/`Page End` 页码区间）与 Call-Graph DOT 图渲染，在 `Investigate` 展示 PyArrow 类型安全的 13 工具执行轨迹摘要表（`summarize_investigation_trace` / `sanitize_dataframe_rows`）与历史引用标识。
- **RabbitMQ `kw-external-v1` 联调桥接升级（与 KnowSphere 契约对齐）**：
  - `mq_bridge.py` 新增 `GIT_REPOSITORY_SYNC` / `GIT_REPOSITORY_REFRESH` 消费处理，并在 `RESOURCE_UPLOADED` 与 Git 同步/刷新完成时回传 `RESOURCE_SYNCED` / `RESOURCE_SYNC_FAILED` 事件（`kw.event.resource.synced`），支持 `RESOURCE_DELETED` 携带 `kwSourceId`，支持问答命令合并 `kwSourceIds` 与 `sourceMetadataByKwId`；
  - `COMPLETED` 事件新增结构化 `resultDraft.toolTraces`（覆盖全部 13 工具）与 `resultDraft.references[]` 双版本字段（`isHistorical`、`sourceRevisionId`、`commitSha`，保持 `resourceVersionId` 严格仅填 KnowSphere `ResourceVersionEntity.id` 或 `null`），并保障目录类空引用问答完整返回 `ANSWERED` 及超长摘要安全截断。
