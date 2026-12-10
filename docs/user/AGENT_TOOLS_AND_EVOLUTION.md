# KnowledgeWeaver Agent 工具体系与知识演化能力使用指南

本文档说明 KnowledgeWeaver 扩展后的 **13 个原生 Function Calling 工具**、**GitHub 仓库知识源接入**、**`SourceRevision` 历史版本管理**、**5 层版本差异分析**、**Python 调用关系与跨版本影响分析**，以及在 **Agent 自然语言问答、FastAPI、CLI 与 Streamlit UI** 中的使用方式。

---

## 1. Agent 工具全景（共 13 个原生 Function Calling 工具）

所有工具统一通过 OpenAI 兼容 Chat Completions `tools` 字段注册给模型，由模型在自主多轮循环中按需串行或并行调用。执行端对所有工具强制实施：
- **只读无副作用**（不执行被索引仓库中的任何代码）；
- **作用域隔离**（`corpus_id`、`generation_id`、`source_ids` 均由执行端注入，禁止模型在参数中覆盖，参数 Schema 均设 `additionalProperties: false`）；
- **统一预算与 Trace 记录**（共享 `BudgetLedger` 步数/调用次数/Token/超时预算，全部步骤写入 Investigation Trace）；
- **引用校验**（正文、大纲、上下文、字面搜索、差异与调用图结果均携带可核验的当前或历史版本 `evidence_id`）。

### 1.1 既有 6 个检索召回工具（保留不变）

| 工具名 | 能力说明 | 底层服务 |
|---|---|---|
| `bm25` | 词法精确关键词检索（含高精度 Python 符号增强） | `_SymbolAugmentedBm25Retriever` / `Bm25Index` |
| `dense` | 语义向量相似检索 | `DenseRetriever` / `QdrantDenseIndex` + `Qwen3-Embedding-0.6B` |
| `symbol` | Python 模块/类/方法/函数定义精确检索 | `SymbolRetriever` / `SymbolIndex` |
| `entity` | 规范实体名称与别名检索 | `EntityRetriever` / `EntityIndex` |
| `graph` | 1–2 跳知识图谱关系路径探索 | `GraphRetriever` / `PostgresGraphStore` |
| `hybrid` | 四通道（BM25+Dense+Symbol+Entity）RRF 融合检索 | `HybridRetriever` |

### 1.2 新增 7 个发现、阅读与知识演化工具

| 工具名 | 类别 | 核心能力 |
|---|---|---|
| `list_sources` | 知识源发现 | 列出当前授权知识库全部知识源、类型、索引状态、活跃 Generation、文档/文件/版本数及 GitHub 元数据 |
| `get_document_outline` | 文档结构浏览 | 提取 Markdown 标题层级、PDF 页码/章节、DOCX 章节层级、Python 类/方法/函数大纲及定位符 |
| `read_context` | 上下文深度阅读 | 基于 `evidence_id` 展开父块/相邻块，或按行号区间、PDF 页码区间阅读完整正文/函数定义 |
| `grep_text` | 精确字面/正则搜索 | 跨文件真实字面或正则匹配（非 BM25 别名），支持大小写、路径通配与历史 `revision_id` 过滤 |
| `list_source_revisions` | 历史版本查询 | 查询知识源全部历史 `SourceRevision`（Commit SHA、分支、Tag、导入时间、父版本、关联 Generation），支持 ISO 日期范围（`since`/`until`）与 `offset`/`limit` 分页 |
| `diff_versions` | 5 层版本差异分析 | 比较同一知识源两个版本的文件、文本 Hunk、Python AST 代码结构、调用关系变化与基于证据的语义总结 |
| `trace_call_graph` | 代码调用与影响分析 | 查询函数/方法的上游调用者（`callers`）、下游被调函数（`callees`）或双向多跳调用图（支持跨文件与历史版本） |

---

## 2. 新增工具参数与返回结构详解

### 2.1 `list_sources`

- **用途**：了解当前授权范围有哪些资料、哪些是 Python 代码/Markdown/PDF/DOCX、是否接入 GitHub 仓库、哪些知识源尚未完成索引。
- **输入参数**：
  - `kind` (`string`, 可选)：过滤资料类型（`python_repo` / `markdown` / `pdf` / `docx`）。
  - `status` (`string`, 可选)：过滤状态（`indexed` / `pending` / `deleted` / `all`）。
  - `origin_type` (`string`, 可选)：过滤来源（`local` / `github`）。
  - `limit` (`integer`, 默认 `50`, 范围 `1..100`)、`offset` (`integer`, 默认 `0`)。
- **返回结构（`SourceListResult`）**：
  ```json
  {
    "corpus_id": "<uuid>",
    "active_generation_id": "<uuid>",
    "total_count": 5,
    "offset": 0,
    "limit": 50,
    "sources": [
      {
        "source_id": "<uuid>",
        "display_name": "weaver-demo",
        "kind": "python_repo",
        "origin_type": "github",
        "index_status": "indexed",
        "active_generation_id": "<uuid>",
        "document_count": 5,
        "file_count": 5,
        "revision_count": 2,
        "latest_revision_id": "<uuid>",
        "latest_commit_sha": "a1b2c3d...",
        "github": {
          "repo_url": "https://github.com/owner/repo",
          "owner": "owner",
          "repo_name": "repo",
          "ref_kind": "branch",
          "ref_name": "main",
          "default_branch": "main",
          "last_commit_sha": "a1b2c3d...",
          "last_synced_at": "2026-12-08T03:00:00Z"
        }
      }
    ]
  }
  ```

### 2.2 `get_document_outline`

- **用途**：先查看资料结构，再定向调用 `read_context` 精读章节、页码或类/函数。
- **输入参数**：
  - `source_id` (`string`, 可选)：指定知识源。
  - `path` (`string`, 可选)：相对路径或子串过滤（如 `app/service.py`）。
  - `revision_id` (`string`, 可选)：查看历史版本的文档大纲。
  - `max_depth` (`integer`, 默认 `3`, 范围 `1..6`)、`limit` (`integer`, 默认 `80`, 范围 `1..200`)。
- **返回结构（`OutlineResult`）**：包含 `total_documents` 与 `documents[]`，每篇文档含 `relative_path`、`line_count`、`page_count` 及 `entries[]`（`structure_id`、`kind`、`title`、`level`、`qualname`、`page`、`line_start`、`line_end`、`evidence_id`）。

### 2.3 `read_context`

- **用途**：展开命中叶子 Chunk 的完整上下文，避免模型只看到零散片段。
- **输入参数**：
  - `mode` (`"parent" | "surrounding" | "range"`, 必填)：
    - `parent`：根据 `evidence_id` 展开父块或完整 Python 函数/类定义；
    - `surrounding`：根据 `evidence_id` 展开前后相邻 `window` 个块；
    - `range`：按 `source_id` + `path` + `line_start..line_end` 或 `page_start..page_end` 精确读取原文。
  - `evidence_id` (`string`, 可选，`parent`/`surrounding` 模式使用)。
  - `source_id` / `path` / `revision_id` (`string`, 可选)。
  - `line_start` / `line_end` / `page_start` / `page_end` (`integer`, 可选，`range` 模式使用)。
  - `window` (`integer`, 默认 `2`, 范围 `1..5`)、`max_chars` (`integer`, 默认 `6000`, 范围 `200..16000`)。
- **返回结构（`ContextReadResult`）**：含 `mode`、`source_id`、`source_name`、`relative_path`、`anchor_evidence_id`、`truncated` 及 `passages[]`（每段含 `chunk_id`、`evidence_id`、`relative_path`、`is_parent`、`locator`、`text`）。

### 2.4 `grep_text`

- **用途**：对环境变量、配置键名、错误码、异常文案、常量（如 `WINOGRAD_MIN_INPUT_SHAPE`、`KW_MULTI_CORPUS`、`HTTP_422`）进行真实字面或正则跨文件定位。
- **输入参数**：
  - `pattern` (`string`, 必填)：字面字符串或正则表达式。
  - `regex` (`boolean`, 默认 `false`)、`case_sensitive` (`boolean`, 默认 `true`)。
  - `source_id` (`string`, 可选)、`path_glob` (`string`, 可选，如 `*.py` 或 `app/*`)、`revision_id` (`string`, 可选)。
  - `context_lines` (`integer`, 默认 `2`, 范围 `0..5`)、`max_matches` (`integer`, 默认 `20`, 范围 `1..50`)。
- **返回结构（`GrepResult`）**：含 `pattern`、`regex`、`case_sensitive`、`total_matches`、`truncated` 及 `matches[]`（每条匹配含 `relative_path`、`revision_id`、`line_number`、`column_start`、`column_end`、`line_text`、`context_before`、`context_after`、`evidence_id`、`locator`）。

### 2.5 `list_source_revisions`

- **用途**：列出指定知识源的全部历史版本（按导入时间倒序），支持按时间区间过滤与翻页浏览完整历史，为 `diff_versions` 或历史 `grep_text`/`trace_call_graph` 选择版本。
- **输入参数**：`source_id`（必填）、`branch`（可选）、`commit_prefix`（可选，至少 4 位）、`since`（可选，含起始日期/ISO 时间戳如 `2026-12-01`）、`until`（可选，含截止日期/ISO 时间戳如 `2026-12-09`）、`offset`（默认 `0`）、`limit`（默认 `20`, 范围 `1..100`）。
- **返回结构（`RevisionListResult`）**：含 `source_id`、`source_name`、`total_revisions`（匹配总数）、`offset`、`limit`、`has_more`、`next_offset`、`current_revision_id` 及 `revisions[]`（每项含 `revision_id`、`origin_type`、`commit_sha`、`tree_sha`、`branch`、`tag`、`parent_commit`、`parent_revision_id`、`manifest_hash`、`imported_at`、`revision_status`、`file_count`、`is_current`、`generation_ids`、`metadata`）。

### 2.6 `diff_versions`

- **用途**：对同一知识源的两个版本执行 5 层差异分析，可选附带跨版本调用者影响分析。
- **输入参数**：
  - `source_id`（必填）。
  - `from_revision_id` / `to_revision_id`（可选，均支持完整 `revision_id` 或 Commit SHA 前缀；缺省时自动对比**上一个版本 → 最新版本**）。
  - `detail_level` (`"summary" | "standard" | "full"`, 默认 `"standard"`)。
  - `path` (`string`, 可选，按文件路径子串过滤)。
  - `include_impact` (`boolean`, 默认 `true`，同时计算修改符号的上游调用者与受影响模块)。
- **返回结构（`VersionDiffReport` + 可选 `impact_analysis`）**：
  1. **文件级差异（`file_diffs`）**：`added` / `deleted` / `modified` / `renamed`（含 `previous_path`、增删行数、双版本 `document_id` 与 `evidence_ids`）；
  2. **文本级差异（`text_hunks`）**：统一 Diff 行块（`old_start`/`old_count`/`new_start`/`new_count`/`lines`）；
  3. **代码结构差异（`code_changes`）**：Python AST 类/函数/方法/Import 增删改与签名变化（`old_signature` → `new_signature`）；
  4. **调用关系差异（`call_changes`）**：函数调用边 `added` / `deleted` / `target_changed`；
  5. **语义变化摘要（`semantic_summary`）**：`functional_changes`、`structural_changes`、`dependency_changes`、`compatibility_risks`、`narrative`（支持 LLM 基于差异证据总结，离线自动退化为确定性摘要）；
  6. **双版本证据与影响报告**：`evidence_ids` 及 `impact_analysis`（`changed_symbols`、`direct_callers`、`affected_modules`、`added_dependencies`、`removed_dependencies`、`summary`）。

### 2.7 `trace_call_graph`

- **用途**：基于 Python AST 与已抽取 `CALLS` 关系进行定向多跳调用关系追踪。
- **输入参数**：
  - `symbol`（必填，函数名、方法名或完整限定名，如 `verify_token`、`RequestRouter.dispatch`）。
  - `source_id`（可选）、`revision_id`（可选，可追溯任意历史版本的调用图）。
  - `direction` (`"callers" | "callees" | "both"`, 默认 `"both"`)。
  - `max_depth` (`integer`, 默认 `2`, 范围 `1..4`)。
- **返回结构（`CallGraphReport`）**：含 `symbol`、`resolved_symbols`、`direction`、`max_depth`、`callers[]`、`callees[]`（每条边含 `caller`、`callee`、`depth`、`path`、`line_start`、`line_end`、`evidence_id`）、`affected_modules[]` 与 `evidence_ids[]`。

---

## 3. GitHub 仓库接入、版本管理与 Generation 关联

### 3.1 数据模型分层

- **`Source`（`sources` + `github_sources`）**：知识源身份（如 `https://github.com/owner/repo`）。`python_repo` 类型默认联合索引仓库内的 Python 代码（`.py`）与伴随文档（`.md` / `.markdown` / `.txt` / `.html`，如 `README.md` 与设计文档）。
- **`SourceRevision`（`source_revisions`）**：某知识源在某一时间点的内容不可变版本（记录 `commit_sha`、`tree_sha`、`branch`、`tag`、`parent_commit`、`parent_revision_id`、`manifest_hash`、`imported_at`、`revision_status`、`file_count`）。
  - 同一 `(source_id, manifest_hash)` 不会重复创建版本；不同 Commit 形成不同 Revision，历史快照保留在 `<KW_DATA_DIR>/github_repos/<source_id>/snapshots/<commit_sha>`，支持随时恢复与历史对比。
  - 非 Git 本地 PDF / DOCX / Markdown / Python 来源同样通过内容 `manifest_hash` 自动生成并记录 `SourceRevision`。
- **`Generation` ↔ `SourceRevision`（`generation_source_revisions`）**：多对多关联表。一个 `Generation` 记录其发布时包含的全部 `SourceRevision`；每次刷新生成新 Revision 后可构建并发布新 Generation，同时保留旧 Generation 与历史 Revision 可追溯。

数据库迁移位于 [0003_source_revisions_and_github.py](file:///D:/codex/1190/KnowledgeWeaver/migrations/versions/0003_source_revisions_and_github.py)（基于 `0002_corpus_active_generation_fk`），使用 Alembic 升级即可：

```powershell
Set-Location D:\codex\1190\KnowledgeWeaver
& D:\agent\KnowledgeWeaver\.venv\Scripts\alembic.exe upgrade head
```

### 3.2 导入 GitHub 仓库（公开 / 私有）

访问私有仓库时，请将 GitHub Personal Access Token 放在本地环境变量中（**禁止写入仓库、日志或账本**）：

```powershell
$env:KW_GITHUB_TOKEN = "<your-github-pat>"   # 或 $env:GITHUB_TOKEN
```

**CLI 导入方式**：

```powershell
$py = "D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe"

# 默认分支导入（自动拉取并立即触发索引流水线）
& $py -m knowledge_weaver.cli github-add https://github.com/owner/repository

# 指定分支 / Tag / Commit SHA
& $py -m knowledge_weaver.cli github-add https://github.com/owner/repository --ref-kind branch --ref dev --display-name "Repo Dev"
& $py -m knowledge_weaver.cli github-add https://github.com/owner/repository --ref-kind tag --ref v1.0.0
& $py -m knowledge_weaver.cli github-add https://github.com/owner/repository --ref-kind commit --ref 8f3e2a1

# 私有仓库（token 通过环境变量 KW_GITHUB_TOKEN 传入）
& $py -m knowledge_weaver.cli github-add https://github.com/owner/private-repo --private
```

**FastAPI 导入方式**：

```http
POST /v1/sources/github
Content-Type: application/json

{
  "repo_url": "https://github.com/owner/repository",
  "ref_kind": "branch",
  "ref_name": "main",
  "kind": "python_repo",
  "is_private": false,
  "ingest_immediately": true
}
```

### 3.3 刷新仓库与检测变化

```powershell
# CLI 刷新（若远端无新提交，返回 changed=false 且不重复创建 Revision）
& $py -m knowledge_weaver.cli source-refresh <source_id>

# 切换分支或 Tag 刷新
& $py -m knowledge_weaver.cli source-refresh <source_id> --ref-kind tag --ref v2.0.0
```

对应 FastAPI：`POST /v1/sources/{source_id}/refresh`（支持可选 `corpus_id` 多空间校验与 `retry_failed` 失败重试；有变化时自动创建新 `SourceRevision`、增量解析变化文件并提交新索引 `Generation`，返回 `202 Accepted`）。

> [!NOTE]
> CLI 子命令 `sources`、`github-add`、`source-refresh`、`revisions`、`diff`、`outline`、`read-context`、`grep`、`call-graph`、`search`、`investigate` 均支持可选 `--corpus-id <uuid>` 用于多空间联调；`github-add` 与 `source-refresh` 默认容忍仓库中的二进制/非索引文件（`strict=false`），如需严格拦截可显式传入 `--strict`。

---

## 4. 查看历史版本、比较差异与代码分析（CLI & FastAPI）

```powershell
$py = "D:\agent\KnowledgeWeaver\.venv\Scripts\python.exe"

# 0. 列出知识源（GET /v1/sources）
& $py -m knowledge_weaver.cli sources --origin-type github

# 1. 查看历史版本（GET /v1/sources/{source_id}/revisions）
& $py -m knowledge_weaver.cli revisions <source_id> --limit 20

# 2. 比较两个版本（POST /v1/sources/{source_id}/diff；省略 --from-rev/--to-rev 默认对比上一版与最新版）
& $py -m knowledge_weaver.cli diff <source_id> --from-rev <rev1_or_sha> --to-rev <rev2_or_sha> --detail full

# 3. 浏览文档/代码结构大纲（GET /v1/outline）
& $py -m knowledge_weaver.cli outline --source-id <source_id> --max-depth 3

# 4. 读取完整上下文（POST /v1/context/read）
& $py -m knowledge_weaver.cli read-context --mode parent --evidence-id <evidence_id>
& $py -m knowledge_weaver.cli read-context --mode range --source-id <source_id> --path app/auth.py --line-start 1 --line-end 40

# 5. 精确字面 / 正则搜索（POST /v1/grep）
& $py -m knowledge_weaver.cli grep "WINOGRAD_MIN_INPUT_SHAPE" --context-lines 2
& $py -m knowledge_weaver.cli grep "HTTP_\d{3}" --regex --path-glob "*.py"

# 6. 调用关系分析（GET /v1/call-graph）
& $py -m knowledge_weaver.cli call-graph verify_token --source-id <source_id> --direction both --max-depth 2
```

---

## 5. Streamlit UI 操作指南

启动方式不变：`kw serve` + `kw ui`（默认 `http://127.0.0.1:8501`）。在保留原有 5 个标签页（`Sources & Ingestion`、`Search`、`Investigate`、`Graph Explorer`、`Experiments`）的基础上，新增：

1. **`Sources & Ingestion` 标签页增强**：
   - 展示知识源列表时新增来源类型（`local`/`github`）、版本数与最新 Commit SHA；
   - 新增 **Import GitHub Repository** 表单（输入 URL、Ref 类型/名称、Source Kind、私有标识）及 **Refresh** 一键刷新按钮。
2. **`Versions & Diff` 标签页（版本管理与比较界面）**：
   - 展示选中知识源的全部历史 Revision 列表（Revision ID、Commit SHA、Branch/Tag、导入时间、当前版本标识、关联 Generation）；
   - 选择旧版本（From）与新版本（To）、Detail Level、可选路径过滤及 LLM 语义摘要开关，点击 **Compare Revisions**；
   - 分类展示：**文件差异统计与列表**、**Unified Text Diff**、**Python AST 代码结构差异**、**调用关系差异**、**跨版本影响分析（受影响模块与直接调用者）** 与 **语义变化摘要**。
3. **`Outline, Grep & Calls` 标签页**：
   - 交互式查看文档大纲（支持指定 `revision_id`）、**Context Reader**（支持按 `evidence_id` 展开上下文，或在 `range` 模式下按代码/Markdown 的 `Line Start`/`Line End` 或 PDF 的 `Page Start (PDF)`/`Page End (PDF)` 精确读取正文）、跨文件字面/正则 Grep 以及符号双向调用图（附 Graphviz 调用图可视化）。
4. **`Investigate` 标签页与 KnowSphere `kw-external-v1` 联调**：
   - 展示 13 工具执行轨迹摘要表（Step/Turn/Tool/Hits/Evidence IDs/Elapsed ms）与历史版本引用回溯（`GET /v1/evidence/{evidence_id}?allow_historical=true`，`generation_id` 可选，缺省自动解析当前活跃 Generation）；
   - `kw mq-bridge` 支持 `GIT_REPOSITORY_SYNC`、`GIT_REPOSITORY_REFRESH`、`RESOURCE_DELETED`（含 `kwSourceId`）命令并回传 `RESOURCE_SYNCED` / `RESOURCE_SYNC_FAILED` 事件；`COMPLETED` 事件携带结构化 `toolTraces` 与双版本引用字段（`isHistorical` / `sourceRevisionId` / `commitSha`），并完整保留目录类无引用问答结果。

---

## 6. 通过 Agent 自然语言触发新能力

在 `Investigate` 页面、`kw investigate` CLI 或 KnowSphere 对话框中，直接用自然语言提问即可触发模型自主 Function Calling：

| 用户自然语言示例 | 模型优先自主选择的工具组合 |
|---|---|
| “当前知识库里有哪些资料？哪些是 Python 仓库、哪些还未索引？” | `list_sources` |
| “总结 architecture manual 的结构，第四章具体讲了什么？” | `list_sources` → `get_document_outline` → `read_context(mode="range", page_start=4, page_end=4)` |
| “常量 `HTTP_422` 和 `WINOGRAD_MIN_INPUT_SHAPE` 在哪些文件出现？” | `grep_text` |
| “`verify_token` 的完整实现是什么？它被哪些函数调用、又调用了哪些函数？” | `symbol` / `get_document_outline` → `read_context` → `trace_call_graph(direction="both")` |
| “这个仓库最近一次更新（v1 到 v2）修改了什么？” | `list_sources` → `list_source_revisions` → `diff_versions` |
| “分析这个仓库最近两个版本的主要架构变化，以及可能影响的模块。” | `list_sources` → `list_source_revisions` → `diff_versions(include_impact=True)` + `trace_call_graph` → `read_context` → 汇总带双版本引用的结论 |

每一次调查的完整工具调用顺序、参数、命中数、引用 ID 与预算消耗均可直接在 Investigation Trace 中查看。
