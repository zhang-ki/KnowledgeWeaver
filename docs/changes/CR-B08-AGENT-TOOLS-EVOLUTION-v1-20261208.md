# CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208

- **Change ID**: `CR-B08-AGENT-TOOLS-EVOLUTION-v1-20261208`
- **Version**: `v1`
- **Date**: `2026-12-08`
- **Authority**: User explicit milestone directive (`2026-12-08`, *KnowledgeWeaver — Agent 工具体系扩展与知识演化能力建设*)
- **Status**: `APPROVED_BY_USER_DIRECTIVE`

## 1. Stage 1 (B01) Codebase Audit Summary

1. **Existing 6 Retrieval Tools** (`src/knowledge_weaver/agent/service.py:_build_tool_specs`):
   - `bm25` → `_SymbolAugmentedBm25Retriever` (`Bm25Index` + high-precision `SymbolIndex` hits)
   - `dense` → `DenseRetriever` (`QdrantDenseIndex` + local `Qwen3-Embedding-0.6B`)
   - `symbol` → `SymbolRetriever` (`SymbolIndex` over extracted classes/functions/methods)
   - `entity` → `EntityRetriever` (`EntityIndex` over canonical names & aliases)
   - `graph` → `GraphRetriever` (`PostgresGraphStore` 1–2 hop entity/relation traversal)
   - `hybrid` → `HybridRetriever` (RRF fusion over `bm25`, `dense`, `symbol`, `entity`)
2. **Existing Data Models & Reuse**:
   - `sources`, `source_versions`, `documents` (with `normalized_text` & `blocks`), `chunks` (with `parent_id`, `is_leaf`, `spans`), `evidence`, `entities`, `mentions`, `relations`, `generations` (`0001_b03_fact_store`, `0002_corpus_active_generation_fk`).
   - Protected contracts (`models/contracts.py`, `ports/__init__.py`, `pyproject.toml`, `uv.lock`, `tests/fixtures/**`, `PLAN_MANIFEST.json`) remain untouched.
3. **New Capabilities & Modules**:
   - `src/knowledge_weaver/evolution/`: `models.py`, `github_source.py`, `diff_engine.py`, `call_graph.py`.
   - `src/knowledge_weaver/tools/`: `registry.py`, `workspace_reader.py`, `discovery_and_reading.py`, `evolution_tools.py` implementing 7 new tools:
     `list_sources`, `get_document_outline`, `read_context`, `grep_text`, `list_source_revisions`, `diff_versions`, `trace_call_graph`.
   - Additive DB tables (`github_sources`, `source_revisions`, `generation_source_revisions`) in `storage/schema.py` and `migrations/versions/0003_source_revisions_and_github.py`.
   - Full integration into `AgentServiceImpl`, FastAPI `/v1/*`, `kw` CLI, and Streamlit UI (`Versions & Diff`, GitHub registration/refresh, `Outline, Grep & Calls`).
