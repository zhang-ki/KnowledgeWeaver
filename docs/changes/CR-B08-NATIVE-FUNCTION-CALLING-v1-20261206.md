# CR-B08-NATIVE-FUNCTION-CALLING-v1-20261206

- **Change ID**: `CR-B08-NATIVE-FUNCTION-CALLING-v1-20261206`
- **Version**: `v1`
- **Date**: `2026-12-06`
- **Authority**: User explicit instruction (`2026-12-06`, supersedes legacy `fixed`/`rule`/`action_id` routing in KS→KW Q&A per `AGENTS.md`: *"用户最新指令优先，变更须留下版本与决定记录"*)
- **Status**: `APPROVED_BY_USER_DIRECTIVE`

## 1. Decision Summary

Refactor the KnowSphere → KnowledgeWeaver (`KS→KW`) Q&A / Investigation execution path to **OpenAI-compatible Chat Completions Native Function Calling (`tools` / `tool_calls` / `role: "tool"`)**:

1. **Delete legacy routing policies and fallbacks**:
   - Remove `FixedPolicy`, `FixedAgentPolicy`, `RulePolicy`, `_preferred_rule`, `_LLM_ROUTER_SCHEMA` (`action_id` + `reason_code`), and `LLMRoutingPolicy` (including all fallback branches to `RulePolicy` / `fixed`).
   - Remove `policy` selection (`"fixed"` / `"rule"`) from `InvestigationCreate` (`/v1/investigations`), `mq_bridge.py`, `KwApiClient`, Streamlit UI (`ui/app.py`), and `cli.py`.
   - Reject `PolicyKind.fixed` and `PolicyKind.rule` (and non-model routing) in `AgentServiceImpl`; tool selection is performed exclusively by the chat model.

2. **Model-native Function Calling loop**:
   - Register KnowledgeWeaver retrieval tools (`bm25`, `dense`, `symbol`, `entity`, `graph`, and optional `hybrid`) via Chat Completions `tools`.
   - Parse `message.tool_calls` from model responses, strictly validate tool names and JSON arguments (`additionalProperties: false`, bounded `top_k` / `max_hops`, forbidding caller/model injection of `corpus_id`, `generation_id`, or `source_ids`), execute retrievers within the authorized `QueryContext`, and append `{"role": "tool", "tool_call_id": ..., "content": ...}` messages until the model produces a final grounded JSON answer or reaches step/tool/LLM/token limits.

3. **Executor-side enforcement & fail-fast capability check**:
   - Preserve strict enforcement of KB/source scope (`corpus_id`, `generation_id`, `source_ids`), `BudgetLedger` call/token/deadline limits, and citation grounding (`EvidenceLedger` + `KnowledgeStore.validate_citations`).
   - Raise an explicit `ProviderUnavailable` (`category="tool_calling_unsupported"`, `retryable=False`) whenever the configured provider/model lacks tool-calling support, rejects `tools` over HTTP, or ignores `tool_choice="required"`.

4. **Protected files**:
   - Protected contracts (`src/knowledge_weaver/models/contracts.py`, `src/knowledge_weaver/ports/__init__.py`, `pyproject.toml`, `uv.lock`, `tests/fixtures/**`, `PLAN_MANIFEST.json`) remain untouched.
