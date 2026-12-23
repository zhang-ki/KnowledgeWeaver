# KnowledgeWeaver 显式意图识别与动态路由架构说明

> - **版本**：`2026-12-23`（基于 KW 基线 `4459084` / KS 基线 `cdbcf54` 演进）
> - **目标**：在保留原生 Function Calling（13 工具）、多轮工具规划、证据校验、知识库/空间隔离与冲突检测的前提下，引入模块化显式意图识别与动态预算路由层，提升决策可解释性、多轮上下文理解与工具调用效率。

---

## 一、端到端处理链路

```text
KnowSphere (身份权限 + 活跃资源范围 + QNA / INVESTIGATION + 会话摘要/历史)
    │
    ▼  RabbitMQ (kw.command.task.dispatch, 含 operation / scopeChanged / activeResourceIds)
KnowledgeWeaver MQ Bridge (mq_bridge.py)
    │  - 权限与活跃范围保持 fail-closed（绝不由意图层决定）
    │  - 空知识库直接返回 COMPLETED / INSUFFICIENT（0 模型调用）
    │  - 解析 operation -> QNA / INVESTIGATION 差异化预算上限
    ▼
AgentServiceImpl (agent/service.py)
    ├── 1. 输入预处理 (agent/intent/preprocessor.py)
    │       - 过滤空白、纯标点(???)、重复字符噪声(aaaaaa/00000000)
    │       - 保留有效数字/版本号/业务编号(404/2025/3.11/v2.0/PORT-762)与大小写敏感符号
    │
    ├── 2. 显式 LLM 意图识别 (agent/intent/recognizer.py)
    │       - 单次结构化 JSON 调用合并：主/次意图 + 实体提取 + 必要改写 + 复杂度评估
    │       - 复用现有 GenerationProvider + BudgetLedger (purpose="router")
    │       - 独立超时(默认 8s) / 输出上限(384 tokens)
    │       - 异常/超时/非法 JSON/枚举/预算不足 -> fail-open 降级为 UNKNOWN 通用规划
    │
    ├── 3. 动态路由与执行策略 (agent/intent/router.py + policy.py)
    │       - 纯 CHITCHAT（严控安全门禁）：0 检索、0 引用直返 ANSWERED
    │       - 混合闲聊 / Prompt Injection / scope_changed=true：强制有依据检索
    │       - 噪声或独立新问题(requires_context=false)：不挂载历史记忆
    │       - 程序化预算档位（只限缩不突破调用方和系统硬上限）：
    │           NON_KNOWLEDGE (0 工具) / LIGHT (3) / STANDARD (6) / DEEP (12)
    │
    ├── 4. Agent Planner (原生 Function Calling: tool_choice=required/auto/none)
    │       - 接收非强制性 intent_guidance，保留 13 工具自主多轮/并行规划能力
    │       - 保留 original_query 原文不变
    │
    ├── 5. 工具执行 + 证据校验 + 冲突复核 + 切库无记忆二次核验 + 答案合成
    └── 6. 结构化执行轨迹 (stage="intent_recognition" -> kw-external-v1 intentTrace)
```

---

## 二、模块分层（`src/knowledge_weaver/agent/intent/`）

| 文件 | 职责 |
|---|---|
| `models.py` | 严格 Pydantic v2 模型（`IntentType` 10 类意图、`QueryComplexity`、`TaskMode`、`ExecutionTier`、`PreprocessedInput`、`IntentResult`、`ExecutionPolicy`、`IntentRouteDecision`）、工具白名单清洗及 `to_trace_entry()` |
| `preprocessor.py` | 确定性输入清洗与关键词元保护（`preprocess_input`、`has_semantic_query`），完全替代旧 `_has_semantic_query` |
| `prompts.py` | 单次意图识别 System Prompt、`INTENT_RESPONSE_SCHEMA`、防 Prompt Injection / 切库泄漏封装及非强制 Planner 提示 |
| `recognizer.py` | 异步单次 `LLMIntentRecognizer`、兼容 Markdown Fence JSON 解析、精确大小写恢复与全故障 fail-open 降级 |
| `policy.py` | `QNA` vs `INVESTIGATION` 模式默认预算、`select_execution_tier`、`build_execution_policy` 与硬上限钳制 `clamp_budget_to_policy` |
| `router.py` | `IntentRouter`、10 类意图候选工具映射、严格非知识闲聊安全门禁、多轮记忆门控 |
| `evaluation.py` | T11/T13 评测数据集校验、测试集 Prompt 防泄漏检测、准确率/Macro-F1/工具 F1/降级率指标计算 |

---

## 三、运行配置与 A/B 开关

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `KW_INTENT_RECOGNITION_ENABLED` | `true` | 全局开关；设为 `false` 可一键回退至改造前纯通用 Agent，同时用于 T13 A/B 评测 |
| `KW_INTENT_TIMEOUT_SECONDS` | `8.0` | 单次意图识别超时（自动钳制在 `1.0–30.0` 秒） |
| `KW_INTENT_MAX_OUTPUT_TOKENS` | `384` | 单次意图识别输出 Token 上限（自动钳制在 `128–1024`） |

---

## 四、安全边界与不可变原则

1. **权限与范围 fail-closed**：空间 `corpus_id`、知识库 `knowledgeBaseIds` 与活跃资源 `activeResourceIds` 校验发生在意图层之前，意图识别结果永远不能扩大访问权限或绕过归档/空库阻断。
2. **识别失败 fail-open**：任何模型超时、空响应、非法 JSON/枚举或上游不可用均平滑降级至 `UNKNOWN` + 原有通用 13 工具 Agent，不会使任务卡死在 `DISPATCHED`。
3. **非硬编码工具链**：推荐工具仅作参考，全部 13 个已注册工具保持可用，模型可据实际中间结果自主改道。
4. **隐私与展示克制**：`intentTrace` 仅记录结构化决策字段与耗时/Token，不含凭据、原始 Prompt 或隐藏推理过程；前端默认折叠调查过程并以自然语言呈现「理解问题」。

当前工具推荐和执行分开计分，详见 [v2 评测与离线复算](INTENT_EVAL_V2.md)。
