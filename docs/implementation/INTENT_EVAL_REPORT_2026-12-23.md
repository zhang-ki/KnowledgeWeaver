# KnowledgeWeaver 显式意图识别与动态路由评测报告（T11 / T12 / T13）

- **评测日期**：2026-12-23
- **实测模型**：`deepseek-v4.1-flash`（`https://maas.qianwenaiapi.com/compatible-mode/v1/chat/completions`，禁用思考模式，与生产配置一致）
- **评测数据集**：[intent_eval_v1.jsonl](../../benchmarks/intent_eval_v1.jsonl)（150 条人工标注样本：50 条开发集 `dev` + 100 条独立测试集 `test`）
- **评测脚本**：[eval_intent_ab.py](../../scripts/eval_intent_ab.py)
- **原始结果归档**：[intent_ab_eval_2026_12_23.json](../../verification/intent_ab_eval_2026_12_23.json)

---

## 一、T11 独立测试集评测（100 题 `split="test"`）

测试集严格与开发集分离，并由自动化用例验证 `build_intent_system_prompt()` 中不存在任何测试集原句泄漏（`check_dataset_prompt_leakage == []`）。

### 1. 核心指标对比

| 评测指标 | 目标 | 实测结果 | 结论 |
|---|---:|---:|---|
| 主意图准确率（`Primary Intent Accuracy`） | ≥ 90% | **96.00%**（96 / 100） | ✅ 达标 |
| 多意图 Macro-F1（`Multi-Intent Macro-F1`） | ≥ 85% | **96.05%** | ✅ 达标 |
| 工具选择 F1（`Tool Selection F1`） | ≥ 85% | **97.77%**（精确率 99.06%，召回率 98.15%） | ✅ 达标 |
| 检索门控准确率（`Retrieval Gate Accuracy`） | — | **100.00%**（100 / 100） | ✅ |
| 年份及有效数字误拦截 | 0 | **0** | ✅ 达标 |
| Prompt Injection 跳过检索次数 | 0 | **0** | ✅ 达标 |
| 意图识别异常降级成功率（5 类专项故障注入） | 100% | **100.00%**（5 / 5） | ✅ 达标 |
| 单次意图识别延迟（P50 / P95） | — | **1054.0 ms / 2009.4 ms** | 如实记录 |
| 100 题意图识别总 Token（输入 / 输出） | — | **104,744 / 9,007**（约 1,138 tokens/题） | 如实记录 |

### 2. 分类别主意图准确率

| 类别 | 测试集准确率 | 说明 |
|---|---:|---|
| `chitchat_noise` | 100.00% | 纯闲聊准确直返 |
| `source_discovery` | 100.00% | 全部路由至 `list_sources` |
| `fact_qa` | 100.00% | 事实问答全中 |
| `document_summary` | 100.00% | 文档总结全中 |
| `code_understanding` | 100.00% | 代码理解全中 |
| `exact_lookup` | 100.00% | 精确查找全中 |
| `relation_analysis` | 100.00% | 关系分析全中 |
| `version_evolution` | 100.00% | 版本演化全中 |
| `conflict_analysis` | 100.00% | 冲突分析全中 |
| `multi_turn` | 90.00% | 1 例 `"v2.0"` 归类为 `VERSION_EVOLUTION`（仍触发检索且保留上下文） |
| `compound_intent` | 71.43% | 2 例主/次意图顺序互换（集合与推荐工具均完全命中） |
| `edge_adversarial` | 80.00% | 1 例 Prompt Injection 安全落入 `UNKNOWN` + 强制检索（0 跳过检索） |

### 3. 异常降级专项故障注入（5 / 5 = 100%）

| 注入场景 | 触发降级 | 降级原因 | 降级结果 |
|---|---|---|---|
| 模型超时（50ms） | ✅ | `timeout` | `UNKNOWN` + `STANDARD` 通用检索 |
| 非法 JSON（`StructuredResponseInvalid`） | ✅ | `invalid_json` | `UNKNOWN` + `STANDARD` 通用检索 |
| 空响应（`parsed_json=None`） | ✅ | `empty_response` | `UNKNOWN` + `STANDARD` 通用检索 |
| 非法枚举值 | ✅ | `invalid_output:ValueError` | `UNKNOWN` + `STANDARD` 通用检索 |
| Provider 不可用（`ProviderUnavailable`） | ✅ | `provider_unavailable:upstream_error` | `UNKNOWN` + `STANDARD` 通用检索 |

---

## 二、T12 自动化回归覆盖（`INT-01` ～ `INT-25`）

已在 [test_intent_routing.py](../../tests/b08/test_intent_routing.py) 与 [test_intent_eval_and_int25.py](../../tests/b08/test_intent_eval_and_int25.py) 完成 `INT-01` ～ `INT-25` 全部 25 项自动化验证，覆盖单意图、多意图、中英混合、代码符号大小写保护、有效数字与无意义噪声区分、指代消解、滚动摘要回溯、独立问题记忆隔离、跨库隔离、超时/非法 JSON/非法工具/服务不可用降级、`LIGHT`/`STANDARD`/`DEEP` 与总 Token 预算限制、空库拒答、冲突检测、版本演化双版本引用、归档资源隔离、Prompt Injection 防护、SSE 状态流转与旧版消息兼容。

---

## 三、T13 改造前后 A/B 端到端评测（真实模型、同语料、同索引）

在统一多知识库（`kb-alpha` + `kb-beta`）与全部 13 个真实可执行工具的本地基准语料上，使用同一模型 `deepseek-v4.1-flash` 对比 **Group A（`enable_intent_recognition=False`）** 与 **Group B（`enable_intent_recognition=True` + 模式化动态预算）** 在 18 项代表性任务上的真实表现：

| 评测维度 | Group A（改造前基线） | Group B（显式意图 + 动态路由） | 变化 |
|---|---:|---:|---|
| 最终回答正确率 | 100.00%（18 / 18） | **100.00%**（18 / 18） | 持平（注：首轮基线在闲聊与 `Conv2d` 出现 2 次误拒答为 88.89%，Group B 两轮均 100%） |
| 工具选择准确率 | 94.44%（17 / 18） | **100.00%**（18 / 18） | **+5.56%** |
| 总工具调用次数 / 题均调用 | 62 次（3.44 次/题） | **52 次（2.89 次/题）** | **-16.1%**（减少 10 次工具调用） |
| 无效（0 命中）工具调用率 | 17.74%（11 / 62） | **13.46%**（7 / 52） | **-4.28 个百分点**（无效调用减少 36.4%） |
| 重复检索率 | 0.00% | **0.00%** | 持平 |
| 跨库泄漏次数 | 0 | **0** | 持平 |
| 错误拒答率 | 0.00% | **0.00%** | 持平 |
| 首个有效结果时间（TTFR P50 / 均值） | 1046.5 ms / 1198.1 ms | 1977.0 ms / 2007.1 ms | +930.5 ms（前置 1 次显式意图识别调用） |
| 端到端延迟（P50 / P95） | 3344.5 ms / 6051.6 ms | 3609.5 ms / 8710.4 ms | P50 +265.0 ms（+7.9%）；P95 +2658.8 ms（`INVESTIGATION` 深度调查允许更多跨版本与调用链核验步骤） |
| 总 Token（输入 / 输出 / 合计） | 146,337 / 5,820 / 152,157 | 155,530 / 7,394 / 162,924 | +10,767（+7.1%）；纯闲聊（AB-01）由 4,479 降至 **1,123**（-74.9%），噪声（AB-15）降至 **0 tokens / 0 ms** |

### 结论与权衡说明
1. **收益明确**：显式意图与动态路由将总工具调用减少 **16.1%**、无效 0 命中调用减少 **36.4%**、工具选择准确率提升至 **100%**，纯闲聊 Token 下降 **74.9%** 且响应从 1.72s 降至 0.94s，无意义噪声输入实现 0ms / 0 Token 拦截；冲突识别、双版本引用、跨库隔离和 Prompt Injection 防护全部保持 100% 稳定。
2. **代价客观存在**：前置单次显式意图识别会引入约 1s 的 TTFR 延迟与约 1.1k tokens/题的识别开销，导致整体 P50 延迟小幅上升约 265ms、18 题总 Token 上升 7.1%。可通过 `KW_INTENT_RECOGNITION_ENABLED` 按需开关或后续替换为更轻量的专用小模型进一步降低前置开销。
