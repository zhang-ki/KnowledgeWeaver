# KnowledgeWeaver 本地使用与部署指南 (Windows)

## 1. 架构与服务边界

KnowledgeWeaver 本地产品由以下组件组成（均仅绑定 `127.0.0.1` 回环地址）：
- **数据服务 (Docker Compose)**：PostgreSQL (`127.0.0.1:55432`) 与 Qdrant (`127.0.0.1:56333`)，配置见 `infra/compose.yaml`。
- **本地模型服务 (`llama-server.exe`，可选自动拉起)**：
  - 对话模型 Qwen3.5-4B：`http://127.0.0.1:56337/v1/chat/completions`（alias `qwen3.5-4b-local`）
  - 向量模型 Qwen3-Embedding-0.6B：`http://127.0.0.1:18638/v1`（alias `kw-acceptance-embedding`）
- **FastAPI 本地服务 (`kw serve`)**：默认监听 `http://127.0.0.1:8000`（支持 `--port` / `-ApiPort` 指定，如联调验收端口 `18082`），提供 `/healthz`、`/readyz` 及 `/v1/*` 能力。联合运行默认启用 `KW_MULTI_CORPUS=true` 多空间严格隔离（不存在的 `corpus_id` 返回 `404 MISSING_REFERENCE`，绝不回退默认库）。
- **Streamlit 本地 UI (`kw ui`)** 与 **CLI (`kw`)**：均通过 `KW_API_URL` 调用 FastAPI `/v1/*` 接口（UI 来源导入按钮为 `Ingest` / `Check Job`）。
- **RabbitMQ 联调桥接 (`kw mq-bridge`)**：与 KnowSphere 通过 `kw-external-v1` 契约联动，处理受控文件同步（`RESOURCE_UPLOADED` → 回传 `RESOURCE_SYNCED`）、GitHub 仓库同步与刷新（`GIT_REPOSITORY_SYNC` / `GIT_REPOSITORY_REFRESH` → 回传 `RESOURCE_SYNCED` / `RESOURCE_SYNC_FAILED`）、资源删除（`RESOURCE_DELETED`）以及 fail-closed 知识库范围问答（`PLATFORM_TASK_SUBMITTED` / `TASK_DISPATCHED`，支持 `kwSourceIds` 合并、13 工具 `toolTraces`、历史版本引用解析与目录类问答）。
  - 2026-12-18 范围校验更新。为防止旧来源重新进入检索，`activeResourceIds` 同时约束本地映射、`kwSourceIds` 和 `sourceIds`。仅通过 HTTP 同步、没有本地映射的来源需要提供对应的 `sourceMetadataByKwId`。空活跃范围返回依据不足。强制要求范围却缺少该字段时，任务返回可重试的 `SCOPE_UNAVAILABLE`。

> [!NOTE]
> 当前问答链路统一采用 OpenAI 兼容 Chat Completions 原生 Function Calling（`tools` → `tool_calls` → `role: "tool"`），由模型自主选择检索工具，已移除旧版 `fixed` / `rule` 与 `action_id` JSON 路由；未加载训练后的 SEGR 权重。默认通过云端 API（`deepseek-v4.1-flash`）执行对话与工具调用，向量检索默认使用本地 `Qwen3-Embedding-0.6B`。正式 Gold G3 与研究 Benchmark 评测状态仍为 `DEFERRED` / `BLOCKED`，产品交付状态为 `PRODUCT_READY_WITH_G3_DEFERRED`。

## 2. 必需环境变量

使用下方一键脚本时，环境变量会自动从 `D:\agent\KnowledgeWeaver\.kw\secrets\compose.env`、可选的 `D:\agent\KnowledgeWeaver\.kw\secrets\local.env`（模板见 `scripts/local.env.example`）以及 `D:\agent\KnowSphere\.env` / `D:\agent\KnowSphere\var\internal_sync_token` 自动装配，无需手工逐条设置。若手动运行 `kw` CLI，关键变量如下：

```powershell
$env:KW_DATABASE_URL = "postgresql://kw:<password>@127.0.0.1:55432/knowledgeweaver"
$env:KW_DATA_DIR = "D:\agent\KnowledgeWeaver\.kw\product_data"
$env:KW_MULTI_CORPUS = "true"
$env:KW_ALLOWED_ROOTS = "D:\agent\KnowledgeWeaver\my_docs;D:\agent\KnowledgeWeaver\.kw\ks_sync_staging"
$env:KW_SYNC_STAGING_ROOT = "D:\agent\KnowledgeWeaver\.kw\ks_sync_staging"
$env:KW_KS_SOURCE_MAP_PATH = "D:\agent\KnowledgeWeaver\.kw\ks_sync_staging\ks_source_map.json"
# 单语料库模式可选默认 corpus UUID（多空间模式按请求中 corpus_id 路由）
# $env:KW_CORPUS_ID = "02f86e70-2d2e-4142-9389-3c1ac0b9bd86"

# Dense 检索与本地 Q&A（本机 llama-server 默认端口）
$env:KW_QDRANT_URL = "http://127.0.0.1:56333"
$env:KW_QDRANT_API_KEY = "<local-qdrant-key>"
$env:KW_EMBEDDING_BASE_URL = "http://127.0.0.1:18638/v1"
$env:KW_EMBEDDING_MODEL = "kw-acceptance-embedding"
$env:KW_LOCAL_CHAT_URL = "http://127.0.0.1:56337/v1/chat/completions"
$env:KW_LOCAL_CHAT_MODEL = "qwen3.5-4b-local"

# 与 KnowSphere 联调运行 kw mq-bridge 时
$env:KW_RABBITMQ_URL = "amqp://<user>:<pass>@127.0.0.1:5672/%2F"
$env:KW_KS_INTERNAL_API_URL = "http://127.0.0.1:8080"
$env:KW_KS_INTERNAL_SYNC_TOKEN = "<shared-internal-token>"
```

**来源映射维护（2026-12-13，格式 v1）**　每个映射文件由一个 MQ Bridge 进程负责写入。桥接服务先写临时文件，再原子替换旧文件。同一次回答的引用共用一份映射快照。若提示映射文件结构无效，请保留原文件并核对备份，避免覆盖历史版本对应关系。

## 3. 启动命令

### 一键启动 / 停止（完整脚本与端口清单见 `D:\agent\KnowSphere\scripts\README.md`）

```powershell
# 一键联合启动（KS + KW + 本地 llama-server 模型 + MQ Bridge + 全部容器）
D:\agent\KnowSphere\scripts\start-all.ps1

# 仅一键启动 KnowledgeWeaver（自动检测/拉起 PG/Qdrant 容器、本地模型、FastAPI、Streamlit UI 与 MQ Bridge）
D:\agent\KnowledgeWeaver\scripts\start-kw.ps1
D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -Restart
D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -ApiPort 18082 -NoUi -WithMqBridge
D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -NoLocalModels

# 一键停止（保留所有数据库与存储卷数据）
D:\agent\KnowSphere\scripts\stop-all.ps1                                 # 联合停止全部服务与容器（加 -StopModels 同时停本地模型）
D:\agent\KnowledgeWeaver\scripts\stop-kw.ps1 -ForceAll                   # 停止 KW 进程
D:\agent\KnowledgeWeaver\scripts\stop-kw.ps1 -StopContainers -StopModels # 同时停止 KW 容器与本地模型
```

### 轻量前台脚本（不含容器与模型拉起）

```powershell
# 同时在前台启动 FastAPI (8000) 和 Streamlit UI (8501)
.\infra\start-local.ps1 -Mode all -PythonExe D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe

# 仅检查环境与就绪度
.\infra\start-local.ps1 -Mode doctor -PythonExe D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe
```

### 使用 `kw` CLI（Python 虚拟环境位于 `D:\agent\KnowledgeWeaver\.venv`）

```powershell
$py = "D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe"
& $py -m knowledge_weaver.cli doctor
& $py -m knowledge_weaver.cli serve --port 8000
& $py -m knowledge_weaver.cli ui --port 8501 --api-url http://127.0.0.1:8000
& $py -m knowledge_weaver.cli mq-bridge --api-url http://127.0.0.1:8000

# 知识源管理、GitHub 导入与检索分析（完整 13 工具与版本演化指南见 docs/user/AGENT_TOOLS_AND_EVOLUTION.md）
& $py -m knowledge_weaver.cli sources
& $py -m knowledge_weaver.cli ingest --path D:\path\to\repo --kind python_repo --display-name "Sample Repo"
& $py -m knowledge_weaver.cli github-add https://github.com/owner/repository --ref-kind branch --ref main
& $py -m knowledge_weaver.cli source-refresh <source_id>
& $py -m knowledge_weaver.cli revisions <source_id>
& $py -m knowledge_weaver.cli diff <source_id> --detail standard
& $py -m knowledge_weaver.cli outline --source-id <source_id>
& $py -m knowledge_weaver.cli read-context --mode parent --evidence-id <evidence_id>
& $py -m knowledge_weaver.cli grep "HTTP_422"
& $py -m knowledge_weaver.cli call-graph verify_token --direction both
& $py -m knowledge_weaver.cli search "authentication token" --channel hybrid --top-k 10
& $py -m knowledge_weaver.cli investigate "How does token validation work?" --max-steps 6
& $py -m knowledge_weaver.cli investigation-status <run_id>
& $py -m knowledge_weaver.cli evaluate
```

## 4. 本地测试与核验命令（纯 D 盘）

```powershell
Set-Location D:\codex\1190\KnowledgeWeaver
& D:\agent\KnowledgeWeaver\.venv\Scripts\ruff.exe check src tests
& D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe -m pytest tests/b08 tests/e2e -q
& D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe -m pytest tests -m "not live_model" -q
```

## 5. FastAPI 接口一览

- `GET /healthz`, `GET /readyz`
- `POST /v1/sources`, `GET /v1/sources`（支持 `?corpus_id=&kind=&status=&origin_type=`）, `DELETE /v1/sources/{source_id}`
- `POST /v1/sources/github`, `POST /v1/sources/{source_id}/refresh`（支持 `corpus_id` 校验与 `retry_failed`）
- `GET /v1/sources/{source_id}/revisions`, `POST /v1/sources/{source_id}/diff`
- `GET /v1/outline`, `POST /v1/context/read`, `POST /v1/grep`, `GET /v1/call-graph`
- `POST /v1/ingestions`, `GET /v1/jobs/{job_id}`
- `POST /v1/retrievals`
- `POST /v1/investigations`, `GET /v1/investigations/{run_id}`
- `GET /v1/evidence/{evidence_id}?generation_id=...&corpus_id=...&allow_historical=true`
- `GET /v1/graphs?query=...&max_hops=2&max_edges=200`
- `GET /v1/experiments`

## Runtime notes (2026-12-13, base 6a5a1dc)

As of 2026-12-13, changing only the embedding port preserves vector identity.
The host, protocol, path, model, revision, dimensions and preprocessing still
participate in validation. Historical local indexes on ports 56338 and 18638
are recognized by their original fingerprint pairs. Other legacy ports require
one publish on the original port before moving, or a rebuild. Use a distinct
model identifier when changing weights behind a shared alias.

The agent loop delegates tool payloads, evidence selection and synthesis messages
to separate modules in `agent/`. The API tracks running jobs in `api/job_execution.py`.
Only the registered task may remove its handle, so a late completion callback cannot
unregister a retry with the same job ID. These changes preserve the external API.
