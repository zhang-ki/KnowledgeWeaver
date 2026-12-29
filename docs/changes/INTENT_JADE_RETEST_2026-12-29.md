# KW 证据复核调整后配对回归记录

2026-12-29 · 基线 f0b65c3 · deepseek-v4.1-flash

## 同题重跑，结果独立于首次盲测

两组均开启按需识别。A 为原始版本，B 为候选修复。100 道题各执行三轮，每对按预定顺序先后执行，150 对 AB、150 对 BA，共 600 次。并行度为 6 对。新题与此前 457 道题经 NFKC 标准化和标点清理后无完全相同问题，但部分题型和模板相近。合成语料与固定规则可测回归，不能代表线上所有问题。

真实云端模型负责规划与合成。dense 经测试适配器调用本地 1024 维 kw-acceptance-embedding 和真实 Qdrant，按知识库过滤。其余检索通道、文档及工具由基准脚本提供。耗时为 Agent 调用，不含浏览器、KS 和 RabbitMQ。

正确性要求状态、关键词、引用数量和禁止词全部符合预期。严格完整要求所有必需工具组覆盖、无额外工具和失败调用。另列各必需组有正命中的可回答样本。

|指标|A|B|
|---|---:|---:|
|正确 / 300|297|300|
|误拒答 / 264|3|0|
|应拒答且正确 / 36|36|36|
|严格完整 / 300|286|300|
|必要组平均覆盖率|0.97667|1.0|
|必要组均正命中 / 264|256|264|
|有额外工具的样本|14|0|
|有工具错误的样本|0|0|
|零命中调用|58|13|
|实际 dense 调用|70|51|
|使用 dense 的样本|70|51|
|工具调用|471|417|
|Token 总量|1896285|1710006|
|命中跨库禁词|0|0|
|整单 毫秒（均值 / P50 / P95）|2836.01 / 2484.0 / 5359.0|2497.08 / 2219.0 / 4485.0|
|首个有效响应 毫秒（均值 / P50 / P95）|1524.28 / 1328.0 / 2781.0|1361.63 / 1266.0 / 2187.0|
|路由 毫秒（均值 / P50 / P95）|627.49 / 594.0 / 1063.0|600.38 / 594.0 / 875.0|
|规划 毫秒（均值 / P50 / P95）|1167.96 / 782.0 / 3061.0|970.47 / 703.0 / 2266.0|
|工具 毫秒（均值 / P50 / P95）|41.01 / 0.0 / 187|31.0 / 0.0 / 172|
|合成 毫秒（均值 / P50 / P95）|993.25 / 773.5 / 2079.0|889.41 / 750.0 / 1703.0|

## 分题型核验

|题型|A 正确|B 正确|
|---|---:|---:|
|code|15/15|15/15|
|code_pair|15/15|15/15|
|compound|30/30|30/30|
|conflict|9/12|12/12|
|cross_language|45/45|45/45|
|direct|105/105|105/105|
|followup|30/30|30/30|
|scope_change|6/6|6/6|
|two_steps|12/12|12/12|
|unanswerable|30/30|30/30|

## 配对差异

按题聚类抽样 5000 次，B 减 A 的均值差及 95% 百分位区间。区间跨零时不能断言统计意义上的提升或不退化。

- answer_correct  0.01  [0.0, 0.03]
- strict  0.04667  [0.01333, 0.09]
- elapsed_ms  -338.93  [-459.99, -226.76667]
- total_tokens  -620.93  [-974.14333, -297.9]
- ttfr_ms  -162.64333  [-255.61333, -72.70667]

## 逐项偏差

|组别|题号 / 轮次|实际状态|回答合格|严格完整|工具|
|---|---|---|---|---|---|
|A|J082 / 1|answered|True|False|trace_call_graph, trace_call_graph, grep_text, dense, entity|
|A|J090 / 1|answered|True|False|trace_call_graph, trace_call_graph, grep_text, entity|
|A|J089 / 1|answered|True|False|trace_call_graph, graph|
|A|J081 / 1|answered|True|False|trace_call_graph, graph|
|A|J094 / 1|insufficient|False|True|dense|
|A|J087 / 2|answered|True|False|trace_call_graph, graph|
|A|J090 / 2|answered|True|False|trace_call_graph, trace_call_graph, grep_text, read_context|
|A|J082 / 2|answered|True|False|trace_call_graph, trace_call_graph, graph, graph|
|A|J081 / 2|answered|True|False|trace_call_graph, grep_text, grep_text, read_context|
|A|J094 / 2|insufficient|False|True|dense|
|A|J089 / 2|answered|True|False|trace_call_graph, entity|
|A|J090 / 3|answered|True|False|trace_call_graph, trace_call_graph, grep_text, read_context|
|A|J081 / 3|answered|True|False|trace_call_graph, graph|
|A|J094 / 3|insufficient|False|True|dense|
|A|J086 / 3|answered|True|False|symbol, read_context, trace_call_graph, bm25, get_document_outline|
|A|J082 / 3|answered|True|False|trace_call_graph, trace_call_graph, symbol|
|A|J089 / 3|answered|True|False|trace_call_graph, entity|

## 证据排序修复后、短标签修复前的旧题复测（不计入盲测）

|题号|正确|严格完整|
|---|---:|---:|
|H061|3/3|3/3|
|H067|3/3|3/3|
|H094|3/3|3/3|
|Z042|3/3|3/3|
|Z094|3/3|3/3|

## 中间版本与环境记录

首轮 Atoll 同为 600 次。原脚本 dense 使用词面匹配，两组均 295/300，严格完整 284 → 299，误拒答 4 → 5。H061 与 H067 因此进入复查。独立真实向量服务按标题加三行切分，29 题首位命中 24 题、前四位命中全部。接回 Agent 后 17 题各三轮配对，A 正确 48/51，B 50/51，B 的 H067 仍偶发拒答。终版加强资料定位后读取正文的指引，并修正调用链被误判为直接被调函数的回归。中间结果与最终结果完全分开。

最初沙箱离线测试停在 PDF 用例，经终止后在正常环境重新跑。首轮正常环境全套回归 T11 路由一致性失败，修复后重新执行。真实向量复测使用独立临时容器，不读取持久化 Qdrant 的凭据。

## 首次 Jade 盲测与同题配对回归

首次 Jade 使用未见题，A 和 B 回答正确 297 和 300 次，严格工具完整 287 和 300 次。整单均值 2789.45 → 2741.67 毫秒，P95 从 4781 升至 5266 毫秒。无答案题在多渠道检索和阅读后，仍会追加目录和搜索请求。随后对简单独立事实查询增加停滞判断。第二次测得整单均值 3109.09 → 2932.54 毫秒，P95 6344 → 5390 毫秒，正确 297 → 300，严格完整 285 → 300。但旧题 H067 再现 2 次误拒答。此后调整了事实复核阶段已验证证据的阅读顺序及同节引用提示。第三次 A 正确 297、B 正确 299，严格完整 287 → 300，整单均值 2800.11 → 2646.01 毫秒，P95 5187 → 4765 毫秒。B 的 J091 第三次正确列出了两个数值，但将明确表示不一致的双来源回答标成 answered。按原规则记录为失败。补充识别句首带冒号的明确不一致声明，保留独立证据门槛与否定语句测试。终轮是按相同题目和顺序重新执行的回归，不是另一套独立盲测。

终轮 P95 差值的 95% 按题聚类重采样区间为 [-1406.0, -172.0] 毫秒。各轮使用相同基准版本重新请求，不跨轮合并计分。

## 自动化和范围

KS 在 b83ed57 的现有工作区运行，未改动 KS 源文件。Maven 97/97、Vitest 17 文件 140/140、OpenAPI、TS、Vite 构建通过。KW 运行 pytest -m "not service and not live_model and not e2e" 得到 793 通过、1 跳过、9 排除、22 项警告。警告涉及 Alembic 配置弃用和 Qdrant 客户端版本探测。Ruff、严格 MyPy（117 文件）与端口切换脚本通过。合计 1030 项自动化通过，云端试验独立计数。

既有 Docker 服务中途退出，仅重新启动已有 Qdrant。未在当前版本重新跑 56 项浏览器交互测试。临时实例使用相同 Docker 镜像，未写入既有业务集合。

## 运行开销与证据

本次所有轮次合计 3147 条云端问答记录，脚本统计 10,731 次模型调用、19,352,755 Token。实际计费以服务商账单为准。

逐题结果见 KS 本机 var/holdout-jade-verdict-29 下的 cases.csv、stats.json、code-hashes.json 和 trace.jsonl。仅 B 组记录了额外工具诊断字段，该字段不参与严格评分。

## 校验值

- frozen.json  e3b2fa0278f90d6a7c3780a98a697459d125ed81b41b720d068d79472ccb4e1a
- trace.jsonl  62a0d796ccb75b1aeeda5aca8e85ab564af4144d40a4444dd7058b085348557f
