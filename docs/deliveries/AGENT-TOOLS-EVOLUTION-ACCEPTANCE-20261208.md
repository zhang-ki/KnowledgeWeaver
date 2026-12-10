# KnowledgeWeaver B01–B15 运行验收报告

- 日期为 2026-12-08（Asia/Shanghai）
- 工作树为 `D:\codex\1190\KnowledgeWeaver`，分支 `task/b08-product`，基线 `2a523d3fcb0f0125398a33bc9ef3b1775d1b9fd5`
- 验收依据包括 [交付报告](AGENT-TOOLS-EVOLUTION-DELIVERY-20261208.md)、[功能指南](../user/AGENT_TOOLS_AND_EVOLUTION.md)、[变更记录](../changes/CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208.md)
- **验收状态**  已验证公开 GitHub 流程、回环应用和本机模型的部分真实场景。PostgreSQL、Qdrant 与其上的生产形态端到端验收为 `WAITING_EXTERNAL`。
- **验收记录**  `KW-ACCEPT-EVOLUTION-20261208 / v1`。本轮只做验收与缺陷修复。指定工作树已有 9 个受跟踪文件的修改和 7 项未跟踪交付路径。验收期间工作树仍有其他写入，保留原有交付和其他写入。指定工作树未暂存、提交或推送，未写运行账本。

## 验收范围与结果

| 工作项 | 已运行与通过的验证 | 边界 |
| --- | --- | --- |
| B01–B02 盘点与注册 | 对照 CR、用户指南及实现。工具注册、JSON Schema 参数校验和作用域拒绝通过自动化。真实 Qwen 请求含全部 13 个工具 Schema。 | 编号沿用 12 月 8 日的专项交付清单。 |
| B03–B06 发现与阅读 | 知识源过滤/分页，Markdown、PDF、DOCX、Python 大纲，父块、邻域、行范围与 PDF 页码，字面/正则及历史 Grep 通过。公开 GitHub 的 Outline、读取、Grep 已经走过真实 HTTP 与 CLI。 | 四种文档格式覆盖来自 A–F 套件。在线公开仓库测试使用 Python。 |
| B07–B10 迁移、同步与历史 | 完整 Alembic 命令在 SQLite 执行 `base → 0002 → head → 0002 → head`。GitHub 实际 HTTPS clone、fetch、Tag 与短 SHA 解析、无变化刷新、旧快照重建和 Revision/Generation 关联通过。 | PostgreSQL 的 DDL、约束与完整降级尚待实机。远端使用已有公开标签。移动分支、重指向 Tag 和损坏镜像恢复由本地裸 Git 夹具覆盖。 |
| B11–B12 差异与影响 | A–F 覆盖相似度重命名、文本 Hunk、AST 参数签名、调用边增删、上下游多跳、影响模块与双版引用、确定性摘要和模型回调。实际公开仓库差异产生 3 项文件变化、3 个文本 Hunk、4 项 AST 变化、3 项调用变化和 14 个 Evidence ID，并返回影响与语义摘要。 | 公开仓库 SQL 持久化使用隔离 SQLite 适配器，生成式语义摘要回调由自动化覆盖。 |
| B13 Agent | A–F 模拟模型覆盖并行、串行、预算、Trace 和双版本引用。原生协议回归覆盖越权参数、伪造或未提供的 Evidence ID。实际 Qwen 接受 13 个 Schema，并产出经过验证的事实问答。 | 模型复杂场景结果见下。真实 Qdrant、embedding 和生产检索通道待验。 |
| B14 三个入口 | 启动真实 Uvicorn，调用 8 个 CLI 子命令，经 HTTP 到实际 `LocalProduct`。Streamlit 服务的健康端点和主页返回 200。AppTest 经相同 HTTP 验证 7 个标签页，以及 GitHub 导入和刷新、版本比较、大纲、行范围读取、Grep 与调用图交互。REST 核验现行和历史 Evidence，并断言 `allow_historical=false` 拒绝历史证据。 | 应用只替换数据库连接边界，使用迁移后的 SQLite 和现有 SQLAlchemy ORM 持久化流程。无 Dense/Qdrant 实机。 |
| B15 综合验收 | A–F 测试、公开数据回环、故障注入修复回归、真实 Qwen 补测均实际运行。 | 云模型的既有交付记录仍为前次证据。 |

### 真实 GitHub 样本

使用公开仓库 [pallets/itsdangerous](https://github.com/pallets/itsdangerous)，标签 `2.1.0` 的实际提交为 `bfafa6541acd8c7573661d6b1545ff8e8133a43e`，`2.1.2` 为 `49d263f60b6f78df8924be51262eeb5216ab1468`。逐文件 SHA-256 验证旧快照的 57 个文件恢复成功。两个版本分别纳入 16 个可索引文件并生成 16 篇结构文档。应用流水线写入两条 Revision、两个独立 Generation 和相应关联，第二条 Revision 指向第一条导入记录。刷新同一 Tag 无新任务。未执行被导入仓库的代码。

### 真实模型

使用现有 Qwen3.5-4B Q4_K_M、llama.cpp 本机 OpenAI 兼容 HTTP 和测试知识源。6 路检索接入测试夹具，演化工具使用生产工具实现及内存工作区，测试模型真实执行所收到的工具协议。

| 场景 | 结果 |
| --- | --- |
| 大纲精读 | `list_sources → get_document_outline → read_context`，有真实多轮调用，原场景最终 `insufficient`。 |
| 仓库演化 | `list_sources → list_source_revisions → diff_versions`，有真实多轮调用，原场景最终 `insufficient`。 |
| Grep 与双向图 | 原生并行调用 `grep_text` 与 `trace_call_graph`，随后有上下文读取，原场景最终 `insufficient`。 |
| 精确取证补测 | 成功调用 Grep 和行范围读取，回答 `HTTP_422 = 422`，1 条结论、2 条经核验的当前版本 Evidence。模型还请求了若干无效或零命中的调用，达到步数预算后由最终综合回合完成。 |
| 双版本 Evidence 补测 | 在限定一次工具调用后，Qwen 调用 `diff_versions` 并正确指出 `verify_token` 增加默认值为 `True` 的 `strict` 参数。1 条结论，旧版和新版各 1 条引用通过核验。在最新 Agent 上复测通过。 |

## 发现并修复的问题

| 缺陷 | 修复和回归 |
| --- | --- |
| 单独导入 `knowledge_weaver.evolution` 会因为工具包反向依赖而失败。 | 将 Diff 与调用图的 Workspace DTO 导入移至类型检查。新 Python 进程直接导入演化模块通过，真实 GitHub 同步入口恢复。 |
| AST 签名丢失位置、普通或关键字专用参数的默认值，默认值变化会被归入实现变更。 | 基于 Python AST 的参数反解析保留默认值。回归验证 `strict=True → strict=False` 进入签名，原五层 Diff 样例仍通过。 |
| 0001 用实时 ORM 全量建表，0002 阶段已经含有应由 0003 管理的演化表。 | 0001 固定原 B03 表集合。Alembic 分阶段升级、0003 降级与再升级验证了表归属和保留旧表。 |
| 真实刷新已拉取新 SHA 后，若索引失败，随后带 `retry_failed=true` 的同一 SHA 刷新返回空任务。 | 显式重试复用原任务 ID，普通无变化刷新保持去重。真实 HTTP 注入 CAS 后故障，确认事务失败后再次刷新能成功完成任务。 |
| 并发改动引入的 Streamlit Trace 摘要使用重复的字典读取，strict mypy 报七处可空类型错误。 | 使用读取完成的局部值进行类型判断，保留 Trace 结果、计数和展示方式。最终静态结果见下。 |

## 最终回归与未通过测试

| 检查 | 初始结果 | 最终结果 |
| --- | --- | --- |
| 完整 `pytest`（含验证目录） | 502 通过，8 跳过，0 失败 | **522 通过，8 跳过，0 失败**，74.86 秒。最终运行前后关键文件哈希一致。 |
| 项目默认 `ruff check` | 通过 | **通过**，覆盖 `src tests migrations verification`。 |
| 额外规则 `ruff check --select …` | 1,210 项诊断 | **1,281 项诊断**，主要为 1,154 项 E501 行长问题。 |
| `mypy src/knowledge_weaver`（严格） | 通过 | **通过**，101 个源文件。 |
| 本轮新增的独立缺陷回归 | 修复前复现 | **5 项通过**，已计入全量。 |
| 真实公开 GitHub、回环端到端与故障注入 | 初次故障恢复测试复现失败 | **通过**。回环应用检查，另完成独立 Streamlit HTTP 启动和独立快照哈希核验。 |
| 工作树检查 | HEAD 已核对 | HEAD 保持 `2a523d3f`，受保护文件路径差异为空。 `git diff --check` 仍报告原有 `storage/schema.py` 末尾多一个空行。 |

- 额外规则的 Ruff 检查在初始工作树已有 1,210 项诊断，交付报告的“严格 Ruff 0 错误”本轮无法复现。额外规则命令使用相同的规则选择 `E,F,W,I,B,UP,SIM,C4,ARG,PIE,RET,PERF,BLE,RUF100`，涉及已有模块与本次未提交代码。
- 三个原始真实模型复杂任务最终均为 `insufficient`。多轮自主选工具已经实测。复杂问题的带引用回答仍有质量缺口。执行端针对历史版本的引用校验有自动化与真实 HTTP 证据。
- 工作树在测试期间出现过中间态接口不一致，包括 `AstFileAnalysis` 导入和 `allow_historical` 调用，分别被 pytest fresh-process 检查与 mypy 捕获。并发改动补齐接口后，重新验证了工具导入及历史 Evidence。新增用例还复现了 Windows 裸镜像遗留只读文件的问题，后续并发修复通过边界用例。其余中间失败来自新测试的空 Chunk、请求 ID、ORM 会话和历史 Evidence 夹具，调整夹具后复跑。

## 因环境未执行的项目

- PostgreSQL 16.16、Qdrant 1.17.1 Docker 容器启动及服务验收。Docker Desktop 已实际尝试启动。`HypervisorPresent=False`，`wsl -d docker-desktop` 返回 `HCS_E_HYPERV_NOT_INSTALLED`。Linux Docker API 从找不到命名管道到启动后返回 HTTP 500。标准和项目回环端口 5432、55432、6333、56333 均拒绝连接。
- 实机 PostgreSQL `base → head`、降至 0002/0001/基线、重升，实机索引与 Qdrant 向量查询。完整 pytest 自带的 4 个 B03、1 个 B04、2 个 B06 服务用例因缺少可用配置跳过。
- Windows 符号链接用例因运行身份无法创建链接跳过。测试源码与断言保留原样。
- 自动审批因安装限制拒绝下载并解压 Qdrant 官方便携版。用户确认保留限制，本轮使用已安装的工具和模型，未下载或安装便携服务。
- 私有 GitHub 端到端认证缺少指定的私有测试仓库和授权凭据，覆盖限于本地授权参数与脱敏用例。云模型 DeepSeek 未调用，真实模型验收使用已安装的本机模型。

## 文档一致性与剩余问题

- Python 仓库的正常导入目前仍只纳入 `.py`，其 README 不会随 `python_repo` 自动索引。Markdown 大纲覆盖已经索引的 Markdown 知识源，以及独立的混合工作区夹具。
- [用户指南](../user/AGENT_TOOLS_AND_EVOLUTION.md)描述 Streamlit 可以按页码精读。最新页面已提供按行和 Evidence ID 的 Context Reader，当前表单仍只有行号输入项，页码参数可通过 FastAPI 和 CLI 使用。
- [交付报告](AGENT-TOOLS-EVOLUTION-DELIVERY-20261208.md)的严格 Ruff 零诊断与本轮结果不同。报告中的 497 项是此前的子集合，本轮 `pytest` 使用 `pyproject.toml` 默认目录完整收集。
- [根 README](../../README.md)开头的 Phase 0 “当前仅交付文档”与该分支已有可运行实现不一致。该段属于留存的初始规划说明。
- 项目尚缺 PostgreSQL/Qdrant、真实 Dense 检索、服务条件齐备下的自然语言端到端签收，以及本机模型在较长复合场景中的稳定性证据。

## 复核位置

- 工程回归：`python -m pytest -p no:cacheprovider -o faulthandler_timeout=45`，`python -m ruff check --no-cache src tests migrations verification`，`python -m mypy src/knowledge_weaver`。
- 可复用的缺陷回归：[test_evolution_acceptance_regressions.py](../../tests/b08/test_evolution_acceptance_regressions.py)。
- 本机测试脚本与日志保存在 `D:\agent\KnowledgeWeaver\.kw\runtime\acceptance-evolution-20261208`。包括 `github_probe.py`、`loopback_evolution_probe.py`、`model_focused.py`、`model_diff_citations.py`、`pytest-final-stable.log`、`loopback-ui-final.log`、`mypy-delivery.log` 和 `ruff-delivery.log`。
- 按运行协议检查 READY、IN_PROGRESS、可解除的 BLOCKED、候选集成提交、失败回归、下游启动和人工事项。本轮范围内的离线和隔离验证已完成，实机剩余条件记为 `WAITING_EXTERNAL`。

