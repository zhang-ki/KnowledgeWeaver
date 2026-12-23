"""Streamlit local product UI for KnowledgeWeaver backed by FastAPI /v1 endpoints."""

from __future__ import annotations

import ipaddress
import json
import os
import time
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
CHANNELS = ("hybrid", "bm25", "dense", "symbol", "entity", "graph")
SOURCE_KINDS = ("python_repo", "pdf", "docx", "markdown")


def _validate_loopback_api_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    host = parsed.hostname
    try:
        is_loopback = bool(host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        is_loopback = host == "localhost"
    if (
        parsed.scheme != "http"
        or not is_loopback
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("FastAPI URL must be a loopback http:// endpoint.")
    return cleaned


class ApiError(RuntimeError):
    """Raised when the local KnowledgeWeaver API returns an error response."""

    def __init__(
        self, status_code: int, code: str, message: str, request_id: str | None = None
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        detail = f"[{status_code} {code}] {message}"
        if request_id:
            detail += f" (request_id={request_id})"
        super().__init__(detail)


class KwApiClient:
    """Thin synchronous HTTP client for the KnowledgeWeaver FastAPI service."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("KW_API_URL") or DEFAULT_API_URL).rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(
                0, "CONNECTION_ERROR", f"Cannot reach KnowledgeWeaver API at {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            err = payload.get("error") if isinstance(payload, dict) else None
            if (
                not isinstance(err, dict)
                and isinstance(payload, dict)
                and "code" in payload
                and "message" in payload
            ):
                err = payload
            if isinstance(err, dict):
                raise ApiError(
                    response.status_code,
                    str(err.get("code", "API_ERROR")),
                    str(err.get("message", response.text)),
                    err.get("request_id"),
                )
            raise ApiError(
                response.status_code, "HTTP_ERROR", response.text or f"HTTP {response.status_code}"
            )
        return response.json()

    def _request_dict(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        return cast(dict[str, Any], self._request(method, path, **kwargs))

    def _request_list(self, method: str, path: str, **kwargs: Any) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], self._request(method, path, **kwargs))

    def healthz(self) -> dict[str, Any]:
        return self._request_dict("GET", "/healthz")

    def readyz(self) -> dict[str, Any]:
        return self._request_dict("GET", "/readyz")

    def list_sources(
        self,
        *,
        corpus_id: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        origin_type: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if corpus_id:
            params["corpus_id"] = corpus_id
        if kind:
            params["kind"] = kind
        if status:
            params["status"] = status
        if origin_type:
            params["origin_type"] = origin_type
        return self._request_list("GET", "/v1/sources", params=params or None)

    def register_source(
        self,
        *,
        path: str,
        kind: str,
        display_name: str | None = None,
        corpus_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"path": path, "kind": kind}
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if display_name and display_name.strip():
            payload["display_name"] = display_name.strip()
        return self._request_dict("POST", "/v1/sources", json=payload)

    def submit_ingestion(
        self,
        *,
        source_id: str,
        idempotency_key: str | None = None,
        retry_failed: bool = False,
        corpus_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_id": source_id,
            "idempotency_key": idempotency_key or f"ui-ingest-{uuid4()}",
        }
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if retry_failed:
            payload["retry_failed"] = True
        return self._request_dict("POST", "/v1/ingestions", json=payload)

    def get_job(self, job_id: str, *, corpus_id: str | None = None) -> dict[str, Any]:
        params = {"corpus_id": corpus_id.strip()} if corpus_id and corpus_id.strip() else None
        return self._request_dict("GET", f"/v1/jobs/{job_id}", params=params)

    def delete_source(
        self,
        *,
        source_id: str,
        idempotency_key: str | None = None,
        retry_failed: bool = False,
        corpus_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"idempotency_key": idempotency_key or f"ui-delete-{uuid4()}"}
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if retry_failed:
            payload["retry_failed"] = True
        return self._request_dict(
            "DELETE",
            f"/v1/sources/{source_id}",
            json=payload,
        )

    def retrieve(
        self,
        *,
        query: str,
        channel: str = "hybrid",
        top_k: int = 10,
        source_ids: list[str] | None = None,
        generation_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "channel": channel, "top_k": top_k}
        if source_ids:
            payload["source_ids"] = source_ids
        if generation_id:
            payload["generation_id"] = generation_id
        return self._request_dict("POST", "/v1/retrievals", json=payload)

    def submit_investigation(
        self,
        *,
        query: str,
        source_ids: list[str] | None = None,
        max_steps: int = 6,
        max_tool_calls: int | None = None,
        max_llm_calls: int | None = None,
        max_total_tokens: int | None = None,
        operation: str | None = None,
        enable_intent_recognition: bool | None = None,
        idempotency_key: str | None = None,
        corpus_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        conversation_summary: str | None = None,
        previous_conversation_summary: str | None = None,
        turns_to_compress: list[dict[str, str]] | None = None,
        scope_changed: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "max_steps": max_steps,
            "idempotency_key": idempotency_key or f"ui-inv-{uuid4()}",
        }
        if max_tool_calls is not None:
            payload["max_tool_calls"] = max_tool_calls
        if max_llm_calls is not None:
            payload["max_llm_calls"] = max_llm_calls
        if max_total_tokens is not None:
            payload["max_total_tokens"] = max_total_tokens
        if operation is not None:
            payload["operation"] = operation
        if enable_intent_recognition is not None:
            payload["enable_intent_recognition"] = enable_intent_recognition
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if source_ids is not None:
            payload["source_ids"] = source_ids
        if conversation_history:
            payload["conversation_history"] = conversation_history
        if conversation_summary:
            payload["conversation_summary"] = conversation_summary
        if previous_conversation_summary:
            payload["previous_conversation_summary"] = previous_conversation_summary
        if turns_to_compress:
            payload["turns_to_compress"] = turns_to_compress
        if scope_changed:
            payload["scope_changed"] = True
        return self._request_dict("POST", "/v1/investigations", json=payload)

    def get_investigation(self, run_id: str, *, corpus_id: str | None = None) -> dict[str, Any]:
        params = {"corpus_id": corpus_id.strip()} if corpus_id and corpus_id.strip() else None
        return self._request_dict("GET", f"/v1/investigations/{run_id}", params=params)

    def get_evidence(
        self,
        *,
        evidence_id: str,
        generation_id: str,
        corpus_id: str | None = None,
        allow_historical: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"generation_id": generation_id}
        if corpus_id:
            params["corpus_id"] = corpus_id
        if allow_historical is not None:
            params["allow_historical"] = "true" if allow_historical else "false"
        return self._request_dict("GET", f"/v1/evidence/{evidence_id}", params=params)

    def get_graph(
        self,
        *,
        query: str,
        generation_id: str | None = None,
        source_ids: list[str] | None = None,
        max_hops: int = 2,
        max_edges: int = 200,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"query": query, "max_hops": max_hops, "max_edges": max_edges}
        if generation_id:
            params["generation_id"] = generation_id
        if source_ids:
            params["source_ids"] = list(source_ids)
        return self._request_dict("GET", "/v1/graphs", params=params)

    def list_experiments(self) -> list[dict[str, Any]]:
        return self._request_list("GET", "/v1/experiments")

    def register_github_source(
        self,
        *,
        repo_url: str,
        ref_kind: str | None = "branch",
        ref_name: str | None = None,
        kind: str = "python_repo",
        display_name: str | None = None,
        is_private: bool = False,
        ingest_immediately: bool = True,
        corpus_id: str | None = None,
        idempotency_key: str | None = None,
        strict: bool = False,
        retry_failed: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "repo_url": repo_url,
            "kind": kind,
            "is_private": is_private,
            "ingest_immediately": ingest_immediately,
            "strict": strict,
        }
        if ref_kind:
            payload["ref_kind"] = ref_kind
        if ref_name and ref_name.strip():
            payload["ref_name"] = ref_name.strip()
        if display_name and display_name.strip():
            payload["display_name"] = display_name.strip()
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if idempotency_key and idempotency_key.strip():
            payload["idempotency_key"] = idempotency_key.strip()
        if retry_failed:
            payload["retry_failed"] = True
        return self._request_dict("POST", "/v1/sources/github", json=payload)

    def refresh_source(
        self,
        *,
        source_id: str,
        corpus_id: str | None = None,
        ref_kind: str | None = None,
        ref_name: str | None = None,
        idempotency_key: str | None = None,
        strict: bool = False,
        retry_failed: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "idempotency_key": idempotency_key or f"ui-refresh-{uuid4()}",
            "strict": strict,
        }
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if ref_kind:
            payload["ref_kind"] = ref_kind
        if ref_name and ref_name.strip():
            payload["ref_name"] = ref_name.strip()
        if retry_failed:
            payload["retry_failed"] = True
        return self._request_dict("POST", f"/v1/sources/{source_id}/refresh", json=payload)

    def list_revisions(
        self,
        *,
        source_id: str,
        corpus_id: str | None = None,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: str | None = None,
        until: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if offset > 0:
            params["offset"] = offset
        if corpus_id and corpus_id.strip():
            params["corpus_id"] = corpus_id.strip()
        if branch and branch.strip():
            params["branch"] = branch.strip()
        if commit_prefix and commit_prefix.strip():
            params["commit_prefix"] = commit_prefix.strip()
        if since and since.strip():
            params["since"] = since.strip()
        if until and until.strip():
            params["until"] = until.strip()
        return self._request_dict("GET", f"/v1/sources/{source_id}/revisions", params=params)

    def diff_versions(
        self,
        *,
        source_id: str,
        corpus_id: str | None = None,
        from_revision_id: str | None = None,
        to_revision_id: str | None = None,
        detail_level: str = "standard",
        path: str | None = None,
        include_impact: bool = True,
        use_llm_summary: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "detail_level": detail_level,
            "include_impact": include_impact,
            "use_llm_summary": use_llm_summary,
        }
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if from_revision_id:
            payload["from_revision_id"] = from_revision_id
        if to_revision_id:
            payload["to_revision_id"] = to_revision_id
        if path and path.strip():
            payload["path"] = path.strip()
        return self._request_dict("POST", f"/v1/sources/{source_id}/diff", json=payload)

    def get_outline(
        self,
        *,
        source_id: str | None = None,
        path: str | None = None,
        revision_id: str | None = None,
        max_depth: int = 3,
        limit: int = 80,
        corpus_id: str | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"max_depth": max_depth, "limit": limit}
        if corpus_id and corpus_id.strip():
            params["corpus_id"] = corpus_id.strip()
        if source_id:
            params["source_id"] = source_id
        if path and path.strip():
            params["path"] = path.strip()
        if revision_id:
            params["revision_id"] = revision_id
        if source_ids:
            params["source_ids"] = list(source_ids)
        return self._request_dict("GET", "/v1/outline", params=params)

    def read_context(
        self,
        *,
        mode: str = "surrounding",
        evidence_id: str | None = None,
        source_id: str | None = None,
        path: str | None = None,
        revision_id: str | None = None,
        line_start: int | None = None,
        line_end: int | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        window: int = 2,
        max_chars: int = 6000,
        corpus_id: str | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": mode,
            "window": window,
            "max_chars": max_chars,
            **{
                key: val
                for key, val in (
                    ("evidence_id", evidence_id),
                    ("source_id", source_id),
                    ("path", path),
                    ("revision_id", revision_id),
                    ("line_start", line_start),
                    ("line_end", line_end),
                    ("page_start", page_start),
                    ("page_end", page_end),
                    ("corpus_id", corpus_id.strip() if corpus_id and corpus_id.strip() else None),
                    ("source_ids", source_ids),
                )
                if val is not None
            },
        }
        return self._request_dict("POST", "/v1/context/read", json=payload)

    def grep_text(
        self,
        *,
        pattern: str,
        regex: bool = False,
        case_sensitive: bool = True,
        source_id: str | None = None,
        path_glob: str | None = None,
        revision_id: str | None = None,
        context_lines: int = 2,
        max_matches: int = 20,
        corpus_id: str | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pattern": pattern,
            "regex": regex,
            "case_sensitive": case_sensitive,
            "context_lines": context_lines,
            "max_matches": max_matches,
        }
        if corpus_id and corpus_id.strip():
            payload["corpus_id"] = corpus_id.strip()
        if source_id:
            payload["source_id"] = source_id
        if path_glob and path_glob.strip():
            payload["path_glob"] = path_glob.strip()
        if revision_id:
            payload["revision_id"] = revision_id
        if source_ids:
            payload["source_ids"] = source_ids
        return self._request_dict("POST", "/v1/grep", json=payload)

    def trace_call_graph(
        self,
        *,
        symbol: str,
        direction: str = "both",
        max_depth: int = 2,
        source_id: str | None = None,
        revision_id: str | None = None,
        corpus_id: str | None = None,
        source_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "symbol": symbol,
            "direction": direction,
            "max_depth": max_depth,
        }
        if corpus_id and corpus_id.strip():
            params["corpus_id"] = corpus_id.strip()
        if source_id:
            params["source_id"] = source_id
        if revision_id:
            params["revision_id"] = revision_id
        if source_ids:
            params["source_ids"] = list(source_ids)
        return self._request_dict("GET", "/v1/call-graph", params=params)


def build_call_graph_dot(report: dict[str, Any]) -> str | None:
    """Build a Graphviz DOT string from a CallGraphReport payload."""
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for bucket in ("callers", "callees"):
        for item in report.get(bucket) or []:
            if not isinstance(item, dict):
                continue
            caller = str(item.get("caller") or "").strip()
            callee = str(item.get("callee") or "").strip()
            if caller and callee and (caller, callee) not in seen:
                seen.add((caller, callee))
                edges.append((caller, callee))
    if not edges:
        return None
    lines = ["digraph CallGraph {", "  rankdir=LR;", "  node [shape=box, style=rounded];"]
    for caller, callee in edges:
        s_esc = caller.replace('"', '\\"')
        d_esc = callee.replace('"', '\\"')
        lines.append(f'  "{s_esc}" -> "{d_esc}" [label="calls"];')
    lines.append("}")
    return "\n".join(lines)


def _safe_int(value: Any, *, default: int = 0) -> int:
    """Coerce numeric trace fields to homogeneous ints (rejecting bools/dicts)."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned and (cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit())):
            return int(cleaned)
    return default


def _safe_text(value: Any, *, max_chars: int = 300) -> str:
    """Coerce arbitrary trace/table values to safe single-line display strings."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, dict):
        code = value.get("code")
        msg = value.get("message")
        if code and msg:
            text = f"{code}: {msg}"
        else:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
        if all(isinstance(item, (str, int, float, bool)) for item in items):
            text = ", ".join(str(item) for item in items)
        else:
            text = json.dumps(items, ensure_ascii=False, sort_keys=True, default=str)
    else:
        text = str(value).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def sanitize_dataframe_rows(rows: Any) -> list[dict[str, Any]]:
    """Normalize dict rows so Streamlit/PyArrow never fails on mixed/nested column types."""
    if not isinstance(rows, list):
        return []
    dict_rows = [row for row in rows if isinstance(row, dict)]
    if not dict_rows:
        return []
    all_keys: list[str] = []
    seen: set[str] = set()
    for row in dict_rows:
        for key in row:
            key_str = str(key)
            if key_str not in seen:
                seen.add(key_str)
                all_keys.append(key_str)

    col_is_bool: dict[str, bool] = {}
    col_is_int: dict[str, bool] = {}
    for key in all_keys:
        values = [row.get(key) for row in dict_rows if row.get(key) is not None]
        col_is_bool[key] = bool(values) and all(isinstance(v, bool) for v in values)
        col_is_int[key] = bool(values) and all(
            isinstance(v, int) and not isinstance(v, bool) for v in values
        )

    normalized: list[dict[str, Any]] = []
    for row in dict_rows:
        clean_row: dict[str, Any] = {}
        for key in all_keys:
            val = row.get(key)
            if col_is_bool[key]:
                clean_row[key] = bool(val) if val is not None else False
            elif col_is_int[key]:
                clean_row[key] = _safe_int(val, default=0)
            else:
                clean_row[key] = _safe_text(val, max_chars=500)
        normalized.append(clean_row)
    return normalized


def build_read_context_kwargs(
    *,
    mode: str,
    evidence_id: str | None = None,
    source_id: str | None = None,
    path: str | None = None,
    revision_id: str | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    window: int = 2,
    max_chars: int = 6000,
) -> dict[str, Any]:
    """Normalize Streamlit Context Reader inputs (supporting both line and PDF page ranges)."""
    ls = int(line_start) if line_start is not None and int(line_start) > 0 else None
    le = int(line_end) if line_end is not None and int(line_end) > 0 else None
    ps = int(page_start) if page_start is not None and int(page_start) > 0 else None
    pe = int(page_end) if page_end is not None and int(page_end) > 0 else None
    return {
        "mode": mode,
        "evidence_id": evidence_id.strip()
        if isinstance(evidence_id, str) and evidence_id.strip()
        else None,
        "source_id": source_id.strip()
        if isinstance(source_id, str) and source_id.strip()
        else None,
        "path": path.strip() if isinstance(path, str) and path.strip() else None,
        "revision_id": revision_id.strip()
        if isinstance(revision_id, str) and revision_id.strip()
        else None,
        "line_start": ls,
        "line_end": le,
        "page_start": ps,
        "page_end": pe,
        "window": max(1, min(5, int(window))),
        "max_chars": max(200, min(16000, int(max_chars))),
    }


def summarize_investigation_trace(trace: Any) -> list[dict[str, Any]]:
    """Extract PyArrow-safe per-tool-call summary rows from an Investigation trace."""
    if not isinstance(trace, list):
        return []
    rows: list[dict[str, Any]] = []
    for entry in trace:
        if not isinstance(entry, dict):
            continue
        tc = entry.get("tool_call")
        action = entry.get("selected_action")
        if not isinstance(tc, dict) and not isinstance(action, dict):
            continue
        raw_tool = (
            tc.get("name")
            if isinstance(tc, dict) and tc.get("name") is not None
            else (action.get("tool") or action.get("channel"))
            if isinstance(action, dict)
            else None
        )
        tool_name = _safe_text(raw_tool, max_chars=120)
        if not tool_name:
            continue
        raw_args = (
            tc.get("arguments")
            if isinstance(tc, dict) and tc.get("arguments") is not None
            else action.get("arguments")
            if isinstance(action, dict)
            else None
        )
        result_data = entry.get("tool_result_returned")
        observation_data = entry.get("observation")
        res: dict[str, Any] = result_data if isinstance(result_data, dict) else {}
        obs: dict[str, Any] = observation_data if isinstance(observation_data, dict) else {}
        usage_data = obs.get("usage")
        usage: dict[str, Any] = usage_data if isinstance(usage_data, dict) else {}
        offered_data = res.get("offered_evidence_ids")
        offered_count = (
            len(offered_data)
            if isinstance(offered_data, (list, tuple, set))
            else _safe_int(offered_data, default=0)
        )
        raw_err = entry.get("error_code") or res.get("error") or obs.get("error")
        rows.append(
            {
                "step": _safe_int(entry.get("step"), default=len(rows) + 1),
                "turn": _safe_int(entry.get("turn"), default=0),
                "tool": tool_name,
                "arguments": _safe_text(raw_args, max_chars=240) if raw_args else "{}",
                "hits": _safe_int(res.get("hit_count"), default=0),
                "evidence_ids": offered_count,
                "new_evidence": _safe_int(obs.get("new_evidence_count"), default=0),
                "elapsed_ms": _safe_int(usage.get("elapsed_ms"), default=0),
                "stop_reason": _safe_text(entry.get("stop_reason"), max_chars=80),
                "error": _safe_text(raw_err, max_chars=240),
            }
        )
    return rows


def build_graph_dot(paths: list[dict[str, Any]]) -> str | None:
    """Build a Graphviz DOT string from RetrievalResult.paths payloads."""
    edges: list[tuple[str, str, str]] = []
    for path in paths:
        steps = path.get("edges") or path.get("relations") or path.get("steps") or []
        for step in steps:
            if not isinstance(step, dict):
                continue
            src = str(
                step.get("source_name")
                or step.get("source_entity_id")
                or step.get("subject")
                or "?"
            )
            pred = str(step.get("predicate") or step.get("relation_type") or "related_to")
            dst = str(
                step.get("target_name") or step.get("target_entity_id") or step.get("object") or "?"
            )
            edges.append((src, pred, dst))
    if not edges:
        return None
    lines = ["digraph KnowledgeGraph {", "  rankdir=LR;", "  node [shape=box, style=rounded];"]
    for src, pred, dst in edges:
        s_esc = src.replace('"', '\\"')
        p_esc = pred.replace('"', '\\"')
        d_esc = dst.replace('"', '\\"')
        lines.append(f'  "{s_esc}" -> "{d_esc}" [label="{p_esc}"];')
    lines.append("}")
    return "\n".join(lines)


def _render_evidence_details(
    st: Any, client: KwApiClient, evidence_id: str, generation_id: str
) -> None:
    try:
        ev = client.get_evidence(
            evidence_id=evidence_id,
            generation_id=generation_id,
            allow_historical=True,
        )
    except ApiError as exc:
        st.error(str(exc))
        return
    hist_badge = ""
    if ev.get("is_historical"):
        sha_part = f" @ `{str(ev['commit_sha'])[:10]}`" if ev.get("commit_sha") else ""
        rev_part = f" rev `{str(ev['revision_id'])[:8]}`" if ev.get("revision_id") else ""
        hist_badge = f" — **[Historical{rev_part}{sha_part}]**"
    st.markdown(
        f"**Evidence `{ev.get('evidence_id')}`** — Source: `{ev.get('source_name')}`{hist_badge}"
    )
    if ev.get("relative_path"):
        st.caption(f"Path: `{ev.get('relative_path')}`")
    st.code(ev.get("quote") or "", language="text")
    st.json(ev.get("locator") or {})


def main() -> None:
    """Render the Streamlit KnowledgeWeaver application."""
    import streamlit as st

    st.set_page_config(page_title="KnowledgeWeaver Local Agent", layout="wide")
    st.title("KnowledgeWeaver — Local Multi-Source Knowledge Agent")

    api_url = st.sidebar.text_input(
        "FastAPI URL", value=os.environ.get("KW_API_URL", DEFAULT_API_URL)
    )
    try:
        validated_api_url = _validate_loopback_api_url(api_url)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        st.stop()
    client = KwApiClient(base_url=validated_api_url)
    try:
        _render_streamlit_app(st, client)
    finally:
        client.close()


def _render_inspection(
    st: Any,
    client: KwApiClient,
    source_options: dict[str, str],
    tab_versions: Any,
    tab_explore: Any,
    corpus_id: str | None,
) -> None:
    with tab_versions:
        st.subheader("Source Revision History & Version Diff")
        if not source_options:
            st.info("Register and ingest a source first to inspect revisions and version diffs.")
        else:
            ver_src_label = st.selectbox(
                "Select Source", options=list(source_options.keys()), key="ver_src"
            )
            ver_src_id = source_options[ver_src_label]
            vf1, vf2, vf3, vf4 = st.columns([1.5, 1.5, 1, 1])
            ver_since = vf1.text_input(
                "Since (YYYY-MM-DD / ISO)", key="ver_since", placeholder="2026-12-01"
            )
            ver_until = vf2.text_input(
                "Until (YYYY-MM-DD / ISO)", key="ver_until", placeholder="2026-12-09"
            )
            ver_offset = int(vf3.number_input("Offset", min_value=0, value=0, key="ver_offset"))
            ver_limit = int(
                vf4.number_input("Limit", min_value=1, max_value=100, value=20, key="ver_limit")
            )
            try:
                rev_data = client.list_revisions(
                    corpus_id=corpus_id,
                    source_id=ver_src_id,
                    since=ver_since.strip() or None,
                    until=ver_until.strip() or None,
                    offset=ver_offset,
                    limit=ver_limit,
                )
                revs = rev_data.get("revisions", [])
            except ApiError as exc:
                st.error(str(exc))
                rev_data = {}
                revs = []

            if not revs:
                st.info("No revisions recorded yet for this source (or matching filters).")
            else:
                total_revs = int(rev_data.get("total_revisions", len(revs)))
                has_more = bool(rev_data.get("has_more", False))
                next_off = rev_data.get("next_offset")
                st.markdown("#### Revision List")
                st.caption(
                    f"Showing {ver_offset + 1}-{ver_offset + len(revs)} of {total_revs} revisions"
                    + (f" (next_offset={next_off})" if has_more else "")
                )
                rev_rows = [
                    {
                        "revision_id": r["revision_id"],
                        "commit_sha": (r.get("commit_sha") or "-")[:12],
                        "branch": r.get("branch") or r.get("tag") or "-",
                        "imported_at": r.get("imported_at"),
                        "files": r.get("file_count", 0),
                        "current": r.get("is_current", False),
                        "generations": ", ".join(g[:8] for g in r.get("generation_ids", [])),
                    }
                    for r in revs
                ]
                st.dataframe(sanitize_dataframe_rows(rev_rows), use_container_width=True)

                rev_labels = {
                    (
                        f"{(r.get('commit_sha') or r['revision_id'])[:10]} "
                        f"[{r['revision_id'][:8]}] | "
                        f"{str(r.get('imported_at', ''))[:19]}"
                        f"{' [CURRENT]' if r.get('is_current') else ''}"
                    ): r["revision_id"]
                    for r in revs
                }
                label_list = list(rev_labels.keys())
                dc1, dc2, dc3 = st.columns([2, 2, 1])
                from_lbl = dc1.selectbox(
                    "From Revision (Older)",
                    options=label_list,
                    index=min(1, len(label_list) - 1),
                    key="diff_from",
                )
                to_lbl = dc2.selectbox(
                    "To Revision (Newer)",
                    options=label_list,
                    index=0,
                    key="diff_to",
                )
                detail_lvl = dc3.selectbox(
                    "Detail", options=["standard", "summary", "full"], key="diff_detail"
                )
                diff_opt_a, diff_opt_b = st.columns([2, 1])
                diff_path_filter = diff_opt_a.text_input("Path filter (optional)", key="diff_path")
                llm_sum = diff_opt_b.checkbox(
                    "Generate LLM semantic summary", value=False, key="diff_llm"
                )

                if st.button("Compare Revisions", key="run_diff_btn"):
                    try:
                        diff_res = client.diff_versions(
                            corpus_id=corpus_id,
                            source_id=ver_src_id,
                            from_revision_id=rev_labels[from_lbl],
                            to_revision_id=rev_labels[to_lbl],
                            detail_level=detail_lvl,
                            path=diff_path_filter or None,
                            include_impact=True,
                            use_llm_summary=llm_sum,
                        )
                        st.session_state["last_diff_result"] = diff_res
                    except ApiError as exc:
                        st.error(str(exc))

                diff_data = st.session_state.get("last_diff_result")
                if diff_data:
                    sem = diff_data.get("semantic_summary") or {}
                    st.markdown("### Version Change Summary")
                    st.info(sem.get("narrative") or "No changes detected.")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Added Files", diff_data.get("files_added", 0))
                    m2.metric("Modified Files", diff_data.get("files_modified", 0))
                    m3.metric("Deleted Files", diff_data.get("files_deleted", 0))
                    m4.metric("Renamed Files", diff_data.get("files_renamed", 0))

                    if diff_data.get("file_diffs"):
                        st.markdown("#### File Differences")
                        st.dataframe(
                            sanitize_dataframe_rows(diff_data["file_diffs"]),
                            use_container_width=True,
                        )

                    if diff_data.get("code_changes"):
                        st.markdown("#### Code Structure Changes")
                        st.dataframe(
                            sanitize_dataframe_rows(diff_data["code_changes"]),
                            use_container_width=True,
                        )

                    if diff_data.get("call_changes"):
                        st.markdown("#### Call-Graph Changes")
                        st.dataframe(
                            sanitize_dataframe_rows(diff_data["call_changes"]),
                            use_container_width=True,
                        )

                    impact = diff_data.get("impact_analysis")
                    if isinstance(impact, dict):
                        st.markdown("#### Change Impact Analysis")
                        st.write(impact.get("summary", ""))
                        if impact.get("direct_callers"):
                            st.dataframe(
                                sanitize_dataframe_rows(impact["direct_callers"]),
                                use_container_width=True,
                            )

                    if diff_data.get("text_hunks"):
                        st.markdown("#### Unified File Diff")
                        for idx, hunk in enumerate(diff_data["text_hunks"], start=1):
                            hunk_title = (
                                f"#{idx} {hunk['path']} "
                                f"(old L{hunk['old_start']} -> new L{hunk['new_start']})"
                            )
                            with st.expander(hunk_title):
                                st.code("\n".join(hunk.get("lines", [])), language="diff")

    with tab_explore:
        st.subheader("Document Outline, Read Context, Exact Grep & Call Graph")
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            st.markdown("#### Document Outline")
            out_src = st.selectbox(
                "Source (optional)",
                options=["(All)", *list(source_options.keys())],
                key="out_src",
            )
            out_path = st.text_input("Path filter (optional)", key="out_path")
            out_rev = st.text_input("Revision ID (optional)", key="out_rev")
            if st.button("Load Outline", key="load_outline_btn"):
                try:
                    st.session_state["last_outline"] = client.get_outline(
                        corpus_id=corpus_id,
                        source_id=None if out_src == "(All)" else source_options[out_src],
                        path=out_path or None,
                        revision_id=out_rev.strip() or None,
                    )
                except ApiError as exc:
                    st.error(str(exc))
            if st.session_state.get("last_outline"):
                st.json(st.session_state["last_outline"])

        with exp_c2:
            st.markdown("#### Exact Grep Search")
            grep_pat = st.text_input(
                "Pattern (e.g. WINOGRAD_MIN_INPUT_SHAPE, KW_MULTI_CORPUS)", key="grep_pat"
            )
            grep_src = st.selectbox(
                "Grep Source (optional)",
                options=["(All)", *list(source_options.keys())],
                key="grep_src",
            )
            grep_glob = st.text_input("Path glob (optional, e.g. *.py)", key="grep_glob")
            grep_rev = st.text_input("Revision ID (optional)", key="grep_rev")
            gc_a, gc_b = st.columns(2)
            grep_rx = gc_a.checkbox("Regex", key="grep_rx")
            grep_cs = gc_b.checkbox("Case sensitive", value=True, key="grep_cs")
            if st.button("Run Grep", key="run_grep_btn") and grep_pat.strip():
                try:
                    st.session_state["last_grep"] = client.grep_text(
                        corpus_id=corpus_id,
                        pattern=grep_pat.strip(),
                        regex=grep_rx,
                        case_sensitive=grep_cs,
                        source_id=None if grep_src == "(All)" else source_options[grep_src],
                        path_glob=grep_glob or None,
                        revision_id=grep_rev.strip() or None,
                    )
                except ApiError as exc:
                    st.error(str(exc))
            if st.session_state.get("last_grep"):
                st.json(st.session_state["last_grep"])

        st.markdown("#### Context Reader")
        st.caption(
            "In range mode, specify Line Start / Line End for code & Markdown, "
            "or Page Start / Page End for PDF documents (0 = unset)."
        )
        rc1, rc2, rc3 = st.columns([1.2, 2, 2])
        ctx_mode = rc1.selectbox(
            "Mode",
            options=["surrounding", "parent", "range"],
            key="ctx_mode",
        )
        ctx_src = rc2.selectbox(
            "Context Source (optional)",
            options=["(All)", *list(source_options.keys())],
            key="ctx_src",
        )
        ctx_ev = rc3.text_input("Evidence ID (parent / surrounding)", key="ctx_ev")
        rc4, rc5, rc6, rc7 = st.columns([2, 1, 1, 1.5])
        ctx_path = rc4.text_input("Path (range mode)", key="ctx_path")
        ctx_line_start = rc5.number_input("Line Start", min_value=0, value=0, key="ctx_ls")
        ctx_line_end = rc6.number_input("Line End", min_value=0, value=0, key="ctx_le")
        ctx_rev = rc7.text_input("Revision ID (optional)", key="ctx_rev")
        rc8, rc9, rc10, rc11 = st.columns([1, 1, 1, 1.5])
        ctx_page_start = rc8.number_input("Page Start (PDF)", min_value=0, value=0, key="ctx_ps")
        ctx_page_end = rc9.number_input("Page End (PDF)", min_value=0, value=0, key="ctx_pe")
        ctx_window = rc10.number_input(
            "Window",
            min_value=1,
            max_value=5,
            value=2,
            key="ctx_win",
        )
        ctx_max_chars = rc11.number_input(
            "Max Chars",
            min_value=200,
            max_value=16000,
            value=6000,
            step=500,
            key="ctx_mc",
        )
        if st.button("Read Context", key="run_ctx_btn"):
            try:
                read_kwargs = build_read_context_kwargs(
                    mode=ctx_mode,
                    evidence_id=ctx_ev,
                    source_id=None if ctx_src == "(All)" else source_options[ctx_src],
                    path=ctx_path,
                    revision_id=ctx_rev,
                    line_start=int(ctx_line_start),
                    line_end=int(ctx_line_end),
                    page_start=int(ctx_page_start),
                    page_end=int(ctx_page_end),
                    window=int(ctx_window),
                    max_chars=int(ctx_max_chars),
                )
                st.session_state["last_ctx"] = client.read_context(
                    corpus_id=corpus_id, **read_kwargs
                )
            except ApiError as exc:
                st.error(str(exc))
        if st.session_state.get("last_ctx"):
            ctx_res = st.session_state["last_ctx"]
            for passage in ctx_res.get("passages") or []:
                st.caption(
                    f"{passage.get('relative_path') or ''} | "
                    f"evidence `{passage.get('evidence_id')}`"
                )
                st.code(passage.get("text") or "", language="text")
            with st.expander("Raw Context Payload"):
                st.json(ctx_res)

        st.markdown("#### Python Call-Graph Tracer")
        cg_c1, cg_c2, cg_c3, cg_c4, cg_c5 = st.columns([2.2, 1.3, 0.9, 1.8, 1.5])
        cg_sym = cg_c1.text_input("Symbol (e.g. Conv2d.forward)", key="cg_sym")
        cg_dir = cg_c2.selectbox("Direction", options=["both", "callers", "callees"], key="cg_dir")
        cg_depth = cg_c3.number_input("Depth", min_value=1, max_value=4, value=2, key="cg_depth")
        cg_src = cg_c4.selectbox(
            "Call-Graph Source (optional)",
            options=["(All)", *list(source_options.keys())],
            key="cg_src",
        )
        cg_rev = cg_c5.text_input("Revision ID (optional)", key="cg_rev")
        if st.button("Trace Call Graph", key="run_cg_btn") and cg_sym.strip():
            try:
                st.session_state["last_cg"] = client.trace_call_graph(
                    corpus_id=corpus_id,
                    symbol=cg_sym.strip(),
                    direction=cg_dir,
                    max_depth=int(cg_depth),
                    source_id=None if cg_src == "(All)" else source_options[cg_src],
                    revision_id=cg_rev.strip() or None,
                )
            except ApiError as exc:
                st.error(str(exc))
        if st.session_state.get("last_cg"):
            cg_dot = build_call_graph_dot(st.session_state["last_cg"])
            if cg_dot:
                st.graphviz_chart(cg_dot)
            st.json(st.session_state["last_cg"])


def _reset_inspection_scope(state: Any, api_url: str, corpus_id: str | None) -> None:
    scope = (api_url, corpus_id)
    if state.get("inspection_scope") != scope:
        for key in list(state):
            if key.startswith(("last_", "ctx_", "grep_", "out_", "cg_", "ver_", "diff_")):
                del state[key]
        state["inspection_scope"] = scope


def _render_streamlit_app(st: Any, client: KwApiClient) -> None:

    with st.sidebar:
        st.subheader("System Health")
        if st.button("Refresh Health", key="refresh_health"):
            st.rerun()
        try:
            health = client.healthz()
            ready = client.readyz()
            st.success(
                f"API: {health.get('status', 'ok')} | Runtime: {ready.get('status', 'unknown')}"
            )
            st.json(ready.get("services", {}))
            st.caption(
                f"Q&A ready: {ready.get('can_answer')} | "
                f"Local-only Q&A: {ready.get('can_answer_with_local_model')}"
            )
        except ApiError as exc:
            st.error(str(exc))

    raw_corpus = st.sidebar.text_input(
        "Inspect corpus UUID (optional)", help="Leave blank for the default workspace."
    ).strip()
    try:
        corpus_id = str(UUID(raw_corpus)) if raw_corpus else None
    except ValueError:
        st.error("Enter a valid corpus UUID.")
        return
    _reset_inspection_scope(st.session_state, client.base_url, corpus_id)
    try:
        sources = client.list_sources(corpus_id=corpus_id)
    except ApiError as exc:
        st.error(str(exc))
        if corpus_id:
            return
        sources = []

    source_options = {
        f"{s['display_name']} ({s['kind']}) [{s['id'][:8]}]": s["id"] for s in sources
    }

    if corpus_id:
        st.caption(f"Inspecting corpus {corpus_id} · source management disabled")
        versions, explore = st.tabs(["Versions & Diff", "Outline, Grep & Calls"])
        _render_inspection(st, client, source_options, versions, explore, corpus_id)
        return

    (
        tab_sources,
        tab_versions,
        tab_explore,
        tab_search,
        tab_investigate,
        tab_graph,
        tab_experiments,
    ) = st.tabs(
        [
            "Sources & Ingestion",
            "Versions & Diff",
            "Outline, Grep & Calls",
            "Search",
            "Investigate",
            "Graph Explorer",
            "Experiments",
        ]
    )

    with tab_sources:
        col_local, col_gh = st.columns(2)
        with col_local:
            st.subheader("Register Local Source")
            with st.form("register_source_form"):
                src_path = st.text_input("Local Path (inside KW_ALLOWED_ROOTS)")
                src_kind = st.selectbox("Source Kind", options=list(SOURCE_KINDS))
                src_name = st.text_input("Display Name (optional)")
                submitted = st.form_submit_button("Register Source")
                if submitted and src_path.strip():
                    try:
                        created = client.register_source(
                            path=src_path.strip(),
                            kind=src_kind,
                            display_name=src_name or None,
                        )
                        st.success(
                            f"Registered source `{created['id']}` ({created['display_name']})"
                        )
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc))

        with col_gh:
            st.subheader("Import GitHub Repository")
            with st.form("register_github_form"):
                gh_url = st.text_input("GitHub URL (https://github.com/owner/repo)")
                gh_c1, gh_c2, gh_c3 = st.columns(3)
                gh_ref_kind = gh_c1.selectbox("Ref Type", options=["branch", "tag", "commit"])
                gh_ref_name = gh_c2.text_input("Branch / Tag / Commit (blank = default)")
                gh_kind = gh_c3.selectbox(
                    "Source Kind", options=["python_repo", "markdown"], key="gh_kind"
                )
                gh_name = st.text_input("Display Name (optional)", key="gh_disp_name")
                gh_private = st.checkbox("Private repository (uses KW_GITHUB_TOKEN / GITHUB_TOKEN)")
                gh_submitted = st.form_submit_button("Import GitHub Repository")
                if gh_submitted and gh_url.strip():
                    try:
                        res = client.register_github_source(
                            repo_url=gh_url.strip(),
                            ref_kind=gh_ref_kind,
                            ref_name=gh_ref_name or None,
                            kind=gh_kind,
                            display_name=gh_name or None,
                            is_private=gh_private,
                            ingest_immediately=True,
                        )
                        if isinstance(res.get("job"), dict):
                            st.session_state["last_job_id"] = res["job"]["job_id"]
                        commit_short = str(res["sync"].get("commit_sha", ""))[:10]
                        st.success(
                            f"Imported `{res['source']['display_name']}` @ `{commit_short}`"
                        )
                        st.rerun()
                    except ApiError as exc:
                        st.error(str(exc))

        st.subheader("Registered Sources")
        if not sources:
            st.info("No sources registered yet.")
        else:
            for src in sources:
                is_gh = src.get("origin_type") == "github"
                cols = st.columns([4, 2, 1.5, 1.5, 1.5])
                badge = (
                    f"GitHub `{str(src.get('latest_commit_sha') or '')[:8]}`" if is_gh else "Local"
                )
                cols[0].markdown(
                    f"**{src['display_name']}** (`{src['kind']}`, {badge}) — `{src['id']}`"
                )
                cols[1].write(
                    f"Indexed: `{src.get('indexed')}` | Revs: `{src.get('revision_count', 0)}`"
                )
                if cols[2].button("Ingest", key=f"ingest_{src['id']}"):
                    try:
                        job = client.submit_ingestion(source_id=src["id"])
                        st.session_state["last_job_id"] = job["job_id"]
                        st.success(f"Ingestion job `{job['job_id']}` submitted ({job['state']})")
                    except ApiError as exc:
                        st.error(str(exc))
                if is_gh and cols[3].button("Refresh", key=f"refresh_{src['id']}"):
                    try:
                        ref_res = client.refresh_source(source_id=src["id"])
                        if isinstance(ref_res.get("job"), dict):
                            st.session_state["last_job_id"] = ref_res["job"]["job_id"]
                        ref_sha_short = str(ref_res.get("commit_sha", ""))[:10]
                        st.info(
                            f"Changed={ref_res.get('changed')} | Commit `{ref_sha_short}`"
                        )
                    except ApiError as exc:
                        st.error(str(exc))
                if cols[4].button("Delete", key=f"delete_{src['id']}"):
                    try:
                        job = client.delete_source(source_id=src["id"])
                        st.session_state["last_job_id"] = job["job_id"]
                        st.warning(f"Delete job `{job['job_id']}` submitted ({job['state']})")
                    except ApiError as exc:
                        st.error(str(exc))

        st.subheader("Job Status")
        job_id_input = st.text_input("Job ID", value=st.session_state.get("last_job_id", ""))
        if st.button("Check Job", key="check_job_btn") and job_id_input.strip():
            try:
                job_data = client.get_job(job_id_input.strip())
                st.json(job_data)
            except ApiError as exc:
                st.error(str(exc))

    _render_inspection(st, client, source_options, tab_versions, tab_explore, None)

    with tab_search:
        st.subheader("Multi-Channel Retrieval")
        query_text = st.text_input("Search Query", key="search_query")
        col1, col2, col3 = st.columns([2, 1, 3])
        channel = col1.selectbox("Channel", options=list(CHANNELS), key="search_channel")
        top_k = col2.number_input("Top K", min_value=1, max_value=50, value=10, key="search_top_k")
        selected_labels = col3.multiselect(
            "Filter Sources (optional)", options=list(source_options.keys()), key="search_sources"
        )
        selected_ids = [source_options[lbl] for lbl in selected_labels]

        if st.button("Run Search", key="run_search_btn") and query_text.strip():
            try:
                res = client.retrieve(
                    query=query_text.strip(),
                    channel=channel,
                    top_k=int(top_k),
                    source_ids=selected_ids or None,
                )
                st.session_state["last_search_result"] = res
            except ApiError as exc:
                st.error(str(exc))

        search_res = st.session_state.get("last_search_result")
        if search_res:
            gen_id = search_res.get("generation_id")
            result_body = search_res.get("result", {})
            hits = result_body.get("hits", [])
            st.caption(
                f"Channel: `{search_res.get('channel')}` | "
                f"Generation: `{gen_id}` | Hits: {len(hits)}"
            )
            for idx, hit in enumerate(hits, start=1):
                with st.expander(f"#{idx} score={hit.get('score')} chunk={hit.get('chunk_id')}"):
                    st.write(hit.get("text") or hit.get("snippet") or "")
                    ev_ids = hit.get("evidence_ids") or (
                        [hit["evidence_id"]] if hit.get("evidence_id") else []
                    )
                    for ev_id in ev_ids:
                        if gen_id and st.button(
                            f"Inspect Evidence {ev_id[:8]}", key=f"search_ev_{idx}_{ev_id}"
                        ):
                            _render_evidence_details(st, client, ev_id, gen_id)
                    st.json(hit)

    with tab_investigate:
        st.subheader("Multi-Source Investigation")
        inv_query = st.text_area("Investigation Question", key="inv_query")
        c1, c2 = st.columns([1, 4])
        max_steps = c1.number_input("Max Steps", min_value=1, max_value=6, value=6, key="inv_steps")
        inv_labels = c2.multiselect(
            "Filter Sources (optional)", options=list(source_options.keys()), key="inv_sources"
        )
        inv_source_ids = [source_options[lbl] for lbl in inv_labels]

        if st.button("Start Investigation", key="start_inv_btn") and inv_query.strip():
            try:
                submitted_job = client.submit_investigation(
                    query=inv_query.strip(),
                    source_ids=inv_source_ids or None,
                    max_steps=int(max_steps),
                )
                run_id = submitted_job["run_id"]
                st.session_state["last_run_id"] = run_id
                with st.spinner(f"Running investigation `{run_id}`..."):
                    for _ in range(120):
                        inv_state = client.get_investigation(run_id)
                        if inv_state.get("state") in {"succeeded", "failed"}:
                            st.session_state["last_investigation"] = inv_state
                            break
                        time.sleep(0.5)
                    else:
                        st.session_state["last_investigation"] = client.get_investigation(run_id)
            except ApiError as exc:
                st.error(str(exc))

        col_poll_a, col_poll_b = st.columns([3, 1])
        run_id_box = col_poll_a.text_input(
            "Investigation Run ID", value=st.session_state.get("last_run_id", "")
        )
        if col_poll_b.button("Refresh Run", key="refresh_inv_btn") and run_id_box.strip():
            try:
                st.session_state["last_investigation"] = client.get_investigation(
                    run_id_box.strip()
                )
            except ApiError as exc:
                st.error(str(exc))

        inv_data = st.session_state.get("last_investigation")
        if inv_data:
            st.write(
                f"Run: `{inv_data.get('run_id')}` | "
                f"State: `{inv_data.get('state')}` | "
                f"Routing: `{inv_data.get('routing', 'native_function_calling')}`"
            )
            answer = inv_data.get("answer")
            if isinstance(answer, dict):
                gen_id = (answer.get("context") or {}).get("generation_id")
                st.markdown(f"### Answer Status: `{answer.get('status')}`")
                claims = answer.get("claims", [])
                if not claims:
                    st.warning("No grounded claims returned.")
                for idx, claim in enumerate(claims, start=1):
                    st.markdown(f"**Claim {idx}:** {claim.get('text')}")
                    for ev_id in claim.get("evidence_ids", []):
                        if gen_id:
                            with st.expander(f"Evidence `{ev_id}`"):
                                _render_evidence_details(st, client, ev_id, gen_id)
                if answer.get("unanswered"):
                    st.info(f"Unanswered: {answer.get('unanswered')}")
            if inv_data.get("trace"):
                trace_summary = summarize_investigation_trace(inv_data.get("trace"))
                if trace_summary:
                    st.markdown("#### Tool Calls (13-Tool Agent Trace)")
                    st.dataframe(trace_summary, use_container_width=True)
                with st.expander("Raw Execution Trace"):
                    st.json(inv_data.get("trace"))

    with tab_graph:
        st.subheader("Graph Explorer")
        g_query = st.text_input("Graph Query", key="graph_query")
        gc1, gc2, gc3 = st.columns([1, 1, 3])
        g_hops = gc1.number_input("Max Hops", min_value=1, max_value=3, value=2, key="graph_hops")
        g_edges = gc2.number_input(
            "Max Edges", min_value=1, max_value=200, value=200, key="graph_edges"
        )
        g_labels = gc3.multiselect(
            "Filter Sources (optional)", options=list(source_options.keys()), key="graph_sources"
        )
        g_source_ids = [source_options[lbl] for lbl in g_labels]

        if st.button("Query Graph", key="query_graph_btn") and g_query.strip():
            try:
                g_res = client.get_graph(
                    query=g_query.strip(),
                    source_ids=g_source_ids or None,
                    max_hops=int(g_hops),
                    max_edges=int(g_edges),
                )
                st.session_state["last_graph_result"] = g_res
            except ApiError as exc:
                st.error(str(exc))

        g_data = st.session_state.get("last_graph_result")
        if g_data:
            result_body = g_data.get("result", {})
            paths = result_body.get("paths", [])
            st.caption(f"Generation: `{g_data.get('generation_id')}` | Paths: {len(paths)}")
            dot = build_graph_dot(paths)
            if dot:
                st.graphviz_chart(dot)
            st.json(result_body)

    with tab_experiments:
        st.subheader("Internal Evaluation & Experiment Provenance")
        try:
            exps = client.list_experiments()
            for exp in exps:
                st.markdown(f"### {exp.get('evidence_set')} (`{exp.get('status')}`)")
                st.write(exp.get("summary"))
                st.caption(
                    f"Provenance: `{exp.get('provenance')}` | "
                    f"SHA256: `{exp.get('provenance_sha256')}`"
                )
                st.caption(f"Training Policy: {exp.get('training_policy')}")
                if exp.get("rows"):
                    st.json(exp["rows"])
                if exp.get("limitations"):
                    st.warning("\n".join(f"- {item}" for item in exp["limitations"]))
        except ApiError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
