"""Unit and route tests for KnowledgeWeaver B08 FastAPI app, config, and CLI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Self

import httpx
import pytest

from knowledge_weaver import cli
from knowledge_weaver.api.app import create_app
from knowledge_weaver.api.config import AppConfig
from knowledge_weaver.api.models import (
    ExperimentEvidence,
    GitHubSourceCreate,
    JobView,
    SourceRefreshCreate,
    SourceView,
)
from knowledge_weaver.api.runtime import LocalProduct, validate_source_path
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.ingestion.paths import PathSafetyError


class _FakeProduct:
    """In-memory stub of LocalProduct for isolated API contract testing."""

    def __init__(self) -> None:
        self.started = False
        self.closed = False
        self.sources: dict[str, SourceView] = {}
        self.jobs: dict[str, JobView] = {}

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def capabilities(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "services": {
                "postgres": "healthy",
                "qdrant": "healthy",
                "local_embedding": "configured",
                "local_chat": "configured",
                "external_providers": "disabled",
                "routing": "native_function_calling",
            },
            "can_answer_with_local_model": True,
        }

    async def register_source(self, body: Any) -> SourceView:
        source_id = "11111111-1111-1111-1111-111111111111"
        view = SourceView(
            id=source_id,
            corpus_id="local-default",
            kind=body.kind,
            display_name=body.display_name or "Test Source",
            indexed=False,
        )
        self.sources[source_id] = view
        return view

    async def list_sources(
        self,
        *,
        corpus_id: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        origin_type: str | None = None,
    ) -> list[SourceView]:
        del corpus_id, kind, status
        if origin_type is not None:
            return [s for s in self.sources.values() if s.origin_type == origin_type]
        return list(self.sources.values())

    async def register_github_source(self, body: GitHubSourceCreate) -> dict[str, Any]:
        src_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
        view = SourceView(
            id=src_id,
            corpus_id=body.corpus_id or "local-default",
            kind=body.kind,
            display_name=body.display_name or "demo-repo",
            origin_type="github",
            latest_commit_sha="1111111abcdef",
        )
        self.sources[src_id] = view
        return {
            "source": view.model_dump(mode="json"),
            "sync": {"commit_sha": "1111111abcdef", "changed": True},
            "job": JobView(job_id="job-gh-1", operation="ingestion", state="running").model_dump(
                mode="json"
            ),
        }

    async def refresh_source(self, source_id: str, body: SourceRefreshCreate) -> dict[str, Any]:
        if source_id not in self.sources:
            raise KnowledgeWeaverError(ErrorCode.MISSING_REFERENCE, "Source not found.")
        return {
            "source_id": source_id,
            "corpus_id": body.corpus_id,
            "changed": True,
            "previous_commit_sha": "1111111abcdef",
            "commit_sha": "2222222abcdef",
            "job": JobView(job_id="job-ref-1", operation="ingestion", state="running").model_dump(
                mode="json"
            ),
        }

    async def list_source_revisions(self, source_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "source_name": "demo-repo",
            "total_revisions": 2,
            "current_revision_id": "rev-2",
            "revisions": [
                {"revision_id": "rev-2", "is_current": True},
                {"revision_id": "rev-1", "is_current": False},
            ],
            "filters": kwargs,
        }

    async def diff_source_versions(self, source_id: str, body: Any) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "from_revision_id": body.from_revision_id or "rev-1",
            "to_revision_id": body.to_revision_id or "rev-2",
            "detail_level": body.detail_level,
            "file_diffs": [],
        }

    async def get_outline(self, **kwargs: Any) -> dict[str, Any]:
        return {"total_documents": 1, "documents": [], "params": kwargs}

    async def read_context(self, body: Any) -> dict[str, Any]:
        return {"mode": body.mode, "passages": []}

    async def grep_text(self, body: Any) -> dict[str, Any]:
        return {"pattern": body.pattern, "total_matches": 0, "matches": []}

    async def trace_call_graph(self, **kwargs: Any) -> dict[str, Any]:
        return {"symbol": kwargs["symbol"], "callers": [], "callees": [], "params": kwargs}

    async def submit_ingestion(self, body: Any) -> JobView:
        if body.source_id not in self.sources:
            raise KnowledgeWeaverError(ErrorCode.MISSING_REFERENCE, "Source not found.")
        job = JobView(
            job_id="22222222-2222-2222-2222-222222222222",
            operation="ingestion",
            state="succeeded",
            result={"chunks": 4},
        )
        self.jobs[job.job_id] = job
        return job

    async def get_job(self, job_id: str) -> JobView:
        if job_id not in self.jobs:
            raise KnowledgeWeaverError(ErrorCode.MISSING_REFERENCE, "Job not found.")
        return self.jobs[job_id]

    async def submit_delete(self, source_id: str, body: Any) -> JobView:
        del source_id, body
        job = JobView(
            job_id="44444444-4444-4444-4444-444444444444",
            operation="delete",
            state="succeeded",
            result={"deleted": True},
        )
        self.jobs[job.job_id] = job
        return job

    async def retrieve(self, body: Any) -> dict[str, Any]:
        return {
            "channel": body.channel,
            "generation_id": "33333333-3333-3333-3333-333333333333",
            "result": {
                "hits": [
                    {
                        "chunk_id": "55555555-5555-5555-5555-555555555555",
                        "score": 0.91,
                        "text": "Token validation uses PyJWT.",
                        "evidence_ids": ["66666666-6666-6666-6666-666666666666"],
                    }
                ],
                "paths": [],
            },
        }

    async def submit_investigation(self, body: Any) -> JobView:
        del body
        job = JobView(
            job_id="77777777-7777-7777-7777-777777777777",
            operation="investigation",
            state="succeeded",
            result={
                "investigation_id": "88888888-8888-8888-8888-888888888888",
                "status": "answered",
                "answer": {
                    "id": "99999999-9999-9999-9999-999999999999",
                    "investigation_id": "88888888-8888-8888-8888-888888888888",
                    "context": {"generation_id": "33333333-3333-3333-3333-333333333333"},
                    "status": "answered",
                    "claims": [
                        {
                            "text": "Token validation uses PyJWT.",
                            "evidence_ids": ["66666666-6666-6666-6666-666666666666"],
                            "relation_ids": [],
                        }
                    ],
                    "unanswered": [],
                },
                "trace": [{"step": 1, "protocol": "openai_chat_tools"}],
                "routing": "native_function_calling",
            },
        )
        self.jobs[job.job_id] = job
        return job

    async def get_investigation(self, run_id: str) -> dict[str, Any]:
        job = await self.get_job(run_id)
        return {"run_id": run_id, "state": job.state, **(job.result or {})}

    async def evidence(
        self,
        evidence_id: str,
        corpus_id: str | None,
        generation_id: str | None = None,
        *,
        allow_historical: bool = True,
    ) -> dict[str, Any]:
        del corpus_id
        if not allow_historical and evidence_id == "hist-ev":
            raise KnowledgeWeaverError(ErrorCode.MISSING_REFERENCE, "Outside active generation.")
        return {
            "evidence_id": evidence_id,
            "generation_id": generation_id or "33333333-3333-3333-3333-333333333333",
            "source_id": "11111111-1111-1111-1111-111111111111",
            "source_name": "Test Source",
            "relative_path": "auth.py",
            "locator": {"path": "auth.py", "line_start": 10, "line_end": 12},
            "quote": "def validate_token(): ...",
            "chunk_id": "55555555-5555-5555-5555-555555555555",
            "is_historical": evidence_id == "hist-ev",
        }

    async def graph(self, body: Any) -> dict[str, Any]:
        return {
            "channel": "graph",
            "generation_id": "33333333-3333-3333-3333-333333333333",
            "source_ids": body.source_ids,
            "result": {
                "hits": [],
                "paths": [
                    {
                        "edges": [
                            {
                                "source_name": "PyJWT.decode_complete",
                                "predicate": "calls",
                                "target_name": "PyJWS.decode_complete",
                            }
                        ]
                    }
                ],
            },
        }

    @staticmethod
    def experiments() -> list[ExperimentEvidence]:
        from knowledge_weaver.api.runtime import LocalProduct

        return LocalProduct.experiments()


def test_internal_experiment_provenance_matches_delivery_file() -> None:
    experiments = LocalProduct.experiments()
    assert len(experiments) == 1
    experiment = experiments[0]
    provenance_path = Path(__file__).resolve().parents[2] / experiment.provenance

    assert hashlib.sha256(provenance_path.read_bytes()).hexdigest() == experiment.provenance_sha256
    assert len(experiment.rows) == 3
    assert experiment.rows[0]["status"] == "answered"
    assert experiment.rows[1]["status"] == "insufficient"
    assert experiment.rows[1]["claims"] == 0
    assert experiment.rows[1]["citations"] == 0
    assert experiment.rows[2]["status"] == "PASS_INTERNAL_SINGLE_HOP_ONLY"
    assert any("不是正式 B07" in item for item in experiment.limitations)
    assert "未训练" in experiment.training_policy


def test_app_config_rejects_non_loopback_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("KW_DATABASE_URL", "postgresql+asyncpg://kw:pw@10.0.0.5:5432/kw")
    monkeypatch.setenv("KW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KW_ALLOWED_ROOTS", str(allowed))
    with pytest.raises(ValueError, match="loopback"):
        AppConfig.from_environment()


def test_validate_source_path_blocks_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(PathSafetyError):
        validate_source_path(str(outside), (allowed,))


def test_fastapi_routes_and_error_envelopes() -> None:
    async def _run() -> None:
        product = _FakeProduct()
        app = create_app(product=product)  # type: ignore[arg-type]
        app.state.product = product
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as client:
            health = await client.get("/healthz")
            assert health.status_code == 200
            assert health.headers["X-Request-ID"]

            ready = await client.get("/readyz")
            assert ready.status_code == 200
            assert ready.json()["can_answer_with_local_model"] is True

            created = await client.post(
                "/v1/sources",
                json={"path": "D:/fixtures/repo", "kind": "python_repo", "display_name": "Repo"},
            )
            assert created.status_code == 201
            source_id = created.json()["id"]

            listed = await client.get("/v1/sources")
            assert listed.status_code == 200
            assert len(listed.json()) == 1

            ingested = await client.post(
                "/v1/ingestions",
                json={"source_id": source_id, "idempotency_key": "ingest-1"},
            )
            assert ingested.status_code == 202
            job_id = ingested.json()["job_id"]

            job = await client.get(f"/v1/jobs/{job_id}")
            assert job.status_code == 200
            assert job.json()["state"] == "succeeded"

            search = await client.post(
                "/v1/retrievals",
                json={"query": "token validation", "channel": "hybrid", "top_k": 5},
            )
            assert search.status_code == 200
            assert search.json()["channel"] == "hybrid"

            inv = await client.post(
                "/v1/investigations",
                json={"query": "How does token validation work?", "idempotency_key": "inv-1"},
            )
            assert inv.status_code == 202
            run_id = inv.json()["run_id"]

            inv_res = await client.get(f"/v1/investigations/{run_id}")
            assert inv_res.status_code == 200
            assert inv_res.json()["answer"]["status"] == "answered"

            ev = await client.get(
                "/v1/evidence/66666666-6666-6666-6666-666666666666",
                params={"generation_id": "33333333-3333-3333-3333-333333333333"},
            )
            assert ev.status_code == 200
            assert ev.json()["relative_path"] == "auth.py"

            graph = await client.get("/v1/graphs", params={"query": "decode_complete"})
            assert graph.status_code == 200
            assert len(graph.json()["result"]["paths"]) == 1

            exps = await client.get("/v1/experiments")
            assert exps.status_code == 200
            assert exps.json()[0]["status"] == "PASS_INTERNAL_SYNTHETIC_ONLY"

            bad = await client.post("/v1/investigations", json={"query": "q", "unknown_field": 1})
            assert bad.status_code == 422
            assert bad.json()["code"] == "SCHEMA_INVALID"

            legacy_policy = await client.post(
                "/v1/investigations",
                json={"query": "q", "idempotency_key": "legacy-p", "policy": "fixed"},
            )
            assert legacy_policy.status_code == 422
            assert legacy_policy.json()["code"] == "SCHEMA_INVALID"

            deleted = await client.request(
                "DELETE",
                f"/v1/sources/{source_id}",
                json={"idempotency_key": "del-1"},
            )
            assert deleted.status_code == 202

    proactor = getattr(asyncio, "ProactorEventLoop", None)
    if os.name == "nt" and proactor is not None:
        with asyncio.Runner(loop_factory=proactor) as runner:
            runner.run(_run())
    else:
        asyncio.run(_run())


def test_cli_parser_and_evaluate_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["ui", "--port", "8502", "--api-url", "http://127.0.0.1:8001"])
    assert args.command == "ui"
    assert args.port == 8502
    assert args.api_url == "http://127.0.0.1:8001"

    def _fake_call(method: str, path: str, **kwargs: Any) -> httpx.Response:
        del kwargs
        return httpx.Response(
            200,
            json=[{"evidence_set": "B07 internal Dev", "status": "PASS_INTERNAL_SYNTHETIC_ONLY"}],
            request=httpx.Request(method, f"http://127.0.0.1:8000{path}"),
        )

    monkeypatch.setattr(cli, "_call", _fake_call)
    rc = cli._evaluate(parser.parse_args(["evaluate"]))
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["formal_test_started"] is False


def test_github_and_evolution_routes_historical_evidence_and_source_id_normalization() -> None:
    async def _run() -> None:
        product = _FakeProduct()
        app = create_app(product=product)  # type: ignore[arg-type]
        app.state.product = product
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as client:
            gh = await client.post(
                "/v1/sources/github",
                json={"repo_url": "https://github.com/octocat/demo", "retry_failed": True},
            )
            assert gh.status_code == 201
            gh_id = gh.json()["source"]["id"]

            ref = await client.post(
                f"/v1/sources/{gh_id}/refresh",
                json={"idempotency_key": "ref-1", "corpus_id": "local-default"},
            )
            assert ref.status_code == 202
            assert ref.json()["corpus_id"] == "local-default"

            revs = await client.get(f"/v1/sources/{gh_id}/revisions", params={"limit": 10})
            assert revs.status_code == 200
            assert revs.json()["total_revisions"] == 2

            diff = await client.post(
                f"/v1/sources/{gh_id}/diff",
                json={"detail_level": "full", "include_impact": True},
            )
            assert diff.status_code == 200
            assert diff.json()["detail_level"] == "full"

            outline = await client.get("/v1/outline", params={"source_ids": "s1,s2"})
            assert outline.status_code == 200
            assert outline.json()["params"]["source_ids"] == ["s1", "s2"]

            ctx = await client.post(
                "/v1/context/read", json={"mode": "parent", "evidence_id": "ev-1"}
            )
            assert ctx.status_code == 200
            assert ctx.json()["mode"] == "parent"

            grep = await client.post("/v1/grep", json={"pattern": "HTTP_422"})
            assert grep.status_code == 200
            assert grep.json()["pattern"] == "HTTP_422"

            cg = await client.get(
                "/v1/call-graph",
                params=[("symbol", "fn"), ("source_ids", "s1"), ("source_ids", "s2")],
            )
            assert cg.status_code == 200
            assert cg.json()["params"]["source_ids"] == ["s1", "s2"]

            g = await client.get("/v1/graphs", params={"query": "fn", "source_ids": "s1, s2, s1"})
            assert g.status_code == 200
            assert g.json()["source_ids"] == ["s1", "s2"]

            # Historical evidence allowed by default, rejected when allow_historical=false
            hist_ok = await client.get(
                "/v1/evidence/hist-ev",
                params={"generation_id": "33333333-3333-3333-3333-333333333333"},
            )
            assert hist_ok.status_code == 200
            assert hist_ok.json()["is_historical"] is True

            # Omitting generation_id resolves against the active generation instead of 422
            hist_default_gen = await client.get(
                "/v1/evidence/hist-ev",
                params={"allow_historical": "true"},
            )
            assert hist_default_gen.status_code == 200
            assert hist_default_gen.json()["is_historical"] is True

            hist_strict = await client.get(
                "/v1/evidence/hist-ev",
                params={
                    "generation_id": "33333333-3333-3333-3333-333333333333",
                    "allow_historical": "false",
                },
            )
            assert hist_strict.status_code == 404
            assert hist_strict.json()["code"] == "MISSING_REFERENCE"

    proactor = getattr(asyncio, "ProactorEventLoop", None)
    if os.name == "nt" and proactor is not None:
        with asyncio.Runner(loop_factory=proactor) as runner:
            runner.run(_run())
    else:
        asyncio.run(_run())


def test_github_models_hide_token_in_repr() -> None:
    secret = "ghp_super_secret_token_value_12345"
    create_model = GitHubSourceCreate(repo_url="https://github.com/octocat/demo", token=secret)
    refresh_model = SourceRefreshCreate(idempotency_key="k1", token=secret)
    assert secret not in repr(create_model)
    assert secret not in repr(refresh_model)


def test_cli_new_flags_sources_and_doctor(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []

    def _fake_call(method: str, path: str, **kwargs: Any) -> httpx.Response:
        seen.append((method, path, kwargs))
        if path == "/readyz":
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "services": {"postgres": "healthy", "external_providers": "enabled"},
                },
                request=httpx.Request(method, f"http://127.0.0.1:18082{path}"),
            )
        return httpx.Response(
            200, json={"ok": True}, request=httpx.Request(method, f"http://127.0.0.1:18082{path}")
        )

    monkeypatch.setattr(cli, "_call", _fake_call)
    monkeypatch.setenv("KW_API_URL", "http://127.0.0.1:18082")
    monkeypatch.setenv("KW_DATABASE_URL", "postgresql://kw:pw@127.0.0.1:55432/kw")
    monkeypatch.setenv("KW_QDRANT_URL", "http://127.0.0.1:56333")
    monkeypatch.delenv("KW_QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("KW_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("KW_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("KW_LOCAL_CHAT_URL", raising=False)
    monkeypatch.delenv("KW_LOCAL_CHAT_MODEL", raising=False)

    parser = cli.build_parser()
    rc = cli._doctor(parser.parse_args(["doctor"]))
    assert rc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["api_url"] == "http://127.0.0.1:18082"
    assert doc_out["external_providers"] == "enabled"
    assert doc_out["incomplete_optional_settings"] == []

    # sources subcommand
    assert (
        cli._sources(parser.parse_args(["sources", "--origin-type", "github", "--corpus-id", "c1"]))
        == 0
    )
    capsys.readouterr()
    assert seen[-1][0] == "GET" and seen[-1][1] == "/v1/sources"
    assert seen[-1][2]["params"] == {"corpus_id": "c1", "origin_type": "github"}

    # github-add defaults strict=False, --strict toggles strict=True
    assert (
        cli._github_add(parser.parse_args(["github-add", "https://github.com/octocat/demo"])) == 0
    )
    capsys.readouterr()
    assert seen[-1][2]["json"]["strict"] is False

    assert (
        cli._github_add(
            parser.parse_args(
                ["github-add", "https://github.com/octocat/demo", "--strict", "--corpus-id", "c1"]
            )
        )
        == 0
    )
    capsys.readouterr()
    assert seen[-1][2]["json"]["strict"] is True
    assert seen[-1][2]["json"]["corpus_id"] == "c1"

    # source-refresh forwards --strict, --retry-failed, and --corpus-id
    assert (
        cli._source_refresh(
            parser.parse_args(
                ["source-refresh", "src-1", "--strict", "--retry-failed", "--corpus-id", "c1"]
            )
        )
        == 0
    )
    capsys.readouterr()
    assert seen[-1][2]["json"]["strict"] is True
    assert seen[-1][2]["json"]["retry_failed"] is True
    assert seen[-1][2]["json"]["corpus_id"] == "c1"


def test_local_product_evidence_historical_fallback_and_strict_mode() -> None:
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from knowledge_weaver.models import (
        Chunk,
        ChunkSpan,
        Document,
        Evidence,
        PythonLocator,
        QueryContext,
        StructureType,
    )
    from knowledge_weaver.tools.workspace_reader import DocumentBundle

    async def _run() -> None:
        product = LocalProduct.__new__(LocalProduct)
        corpus_id = "11111111-1111-4111-8111-111111111111"
        active_gen_id = "22222222-2222-4222-8222-222222222222"
        hist_gen_id = "33333333-3333-4333-8333-333333333333"
        src_id = "44444444-4444-4444-8444-444444444444"
        doc_id = "55555555-5555-4555-8555-555555555555"
        chunk_id = "66666666-6666-4666-8666-666666666666"
        ev_id = "77777777-7777-4777-8777-777777777777"
        rev_id = "88888888-8888-4888-8888-888888888888"

        async def _resolve_context(
            cid: str | None,
            gid: str | None,
            sids: list[str] | None,
            rid: str,
            *,
            timeout_seconds: int = 120,
        ) -> QueryContext:
            del cid, sids, timeout_seconds
            return QueryContext(
                corpus_id=corpus_id,
                generation_id=gid or active_gen_id,
                request_id=rid,
                deadline_utc=datetime.now(UTC) + timedelta(seconds=30),
            )

        class _FakeStore:
            def __init__(self) -> None:
                self.released: list[str] = []

            async def get_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
                del ids
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "One or more evidence references are outside the query generation.",
                    request_id=context.request_id,
                )

            async def release_lease(self, request_id: str) -> None:
                self.released.append(request_id)

        loc = PythonLocator(path="app/auth.py", line_start=1, line_end=5, qualname="verify_token")
        quote_text = "def verify_token():"
        ev_obj = Evidence(
            id=ev_id,
            chunk_id=chunk_id,
            start=0,
            end=len(quote_text),
            quote=quote_text,
            locator=loc,
            provenance_id="99999999-9999-4999-8999-999999999999",
        )
        chunk_obj = Chunk(
            id=chunk_id,
            document_id=doc_id,
            parent_id=None,
            is_leaf=True,
            text=quote_text,
            text_hash=hashlib.sha256(quote_text.encode("utf-8")).hexdigest(),
            spans=[
                ChunkSpan(
                    chunk_start=0,
                    chunk_end=len(quote_text),
                    document_start=0,
                    document_end=len(quote_text),
                    locator=loc,
                )
            ],
            structure_type=StructureType.symbol,
            chunker_fingerprint="test-v1",
        )
        doc_obj = Document(
            id=doc_id,
            source_id=src_id,
            relative_path="app/auth.py",
            raw_hash="b" * 64,
            parser_fingerprint="test",
            normalized_text="def verify_token():",
            blocks=[],
            warnings=[],
        )
        bundle = DocumentBundle(
            source_id=src_id,
            source_name="weaver-demo",
            source_kind="python_repo",
            document=doc_obj,
            chunks=[chunk_obj],
            evidences=[ev_obj],
            revision_id=rev_id,
            is_historical=True,
        )

        class _FakeReader:
            async def resolve_evidence_bundle(
                self,
                context: QueryContext,
                evidence_id: str,
            ) -> tuple[DocumentBundle, Chunk, Evidence] | None:
                del context
                return (bundle, chunk_obj, ev_obj) if evidence_id == ev_id else None

        class _FakeScalars:
            def __init__(self, value: Any) -> None:
                self._value = value

            def first(self) -> Any:
                return self._value

        class _FakeSession:
            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *exc: object) -> None:
                del exc

            async def scalars(self, query: Any) -> _FakeScalars:
                del query
                return _FakeScalars(hist_gen_id)

        async def _rev_meta(
            document_id: str, *, preferred_revision_id: str | None = None
        ) -> tuple[str | None, str | None]:
            del document_id
            return preferred_revision_id, "abc1234567890"

        fake_store = _FakeStore()
        product.store = fake_store  # type: ignore[assignment]
        product.workspace_reader = _FakeReader()  # type: ignore[assignment]
        product.database = SimpleNamespace(session=lambda: _FakeSession())  # type: ignore[assignment]
        product.resolve_context = _resolve_context  # type: ignore[method-assign]
        product._revision_metadata_for_document = _rev_meta  # type: ignore[method-assign]

        result = await product.evidence(ev_id, corpus_id, active_gen_id, allow_historical=True)
        assert result["evidence_id"] == ev_id
        assert result["generation_id"] == hist_gen_id
        assert result["source_id"] == src_id
        assert result["is_historical"] is True
        assert result["revision_id"] == rev_id
        assert result["commit_sha"] == "abc1234567890"

        with pytest.raises(KnowledgeWeaverError) as exc_info:
            await product.evidence(ev_id, corpus_id, active_gen_id, allow_historical=False)
        assert exc_info.value.envelope.code is ErrorCode.MISSING_REFERENCE
        assert len(fake_store.released) == 2

    asyncio.run(_run())


def test_local_product_refresh_isolation_and_unindexed_revisions() -> None:
    from types import SimpleNamespace

    async def _run() -> None:
        product = LocalProduct.__new__(LocalProduct)
        corpus_a = "11111111-1111-4111-8111-111111111111"
        corpus_b = "22222222-2222-4222-8222-222222222222"
        src_id = "33333333-3333-4333-8333-333333333333"

        async def _resolve_target(cid: str | None, *, allow_create: bool = False) -> str:
            del allow_create
            return cid or corpus_a

        class _FakeSession:
            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *exc: object) -> None:
                del exc

            async def get(self, model: Any, pk: str) -> Any:
                name = getattr(model, "__name__", "")
                if name == "SourceRow" and pk == src_id:
                    return SimpleNamespace(id=src_id, corpus_id=corpus_a, deleted_at=None)
                if name == "CorpusRow":
                    return SimpleNamespace(id=pk, active_generation_id=None)
                return None

        class _FakeReader:
            async def list_revisions(self, context: Any, **kwargs: Any) -> tuple[str, list[Any]]:
                del context, kwargs
                return "demo-repo", []

        product.config = SimpleNamespace(corpus_id=corpus_a, multi_corpus=True)  # type: ignore[assignment]
        product.database = SimpleNamespace(session=lambda: _FakeSession())  # type: ignore[assignment]
        product.workspace_reader = _FakeReader()  # type: ignore[assignment]
        product._resolve_target_corpus = _resolve_target  # type: ignore[method-assign]

        # Cross-corpus refresh must fail closed with MISSING_REFERENCE
        with pytest.raises(KnowledgeWeaverError) as exc_info:
            await product.refresh_source(
                src_id,
                SourceRefreshCreate(idempotency_key="ref-iso-1", corpus_id=corpus_b),
            )
        assert exc_info.value.envelope.code is ErrorCode.MISSING_REFERENCE

        # list_source_revisions on a corpus without an active generation returns empty list cleanly
        revs = await product.list_source_revisions(src_id, corpus_id=corpus_a)
        assert revs["source_id"] == src_id
        assert revs["total_revisions"] == 0
        assert revs["revisions"] == []

    asyncio.run(_run())


def test_github_refresh_and_register_retry_after_failed_same_commit_ingestion(
    tmp_path: Path,
) -> None:
    """Failed ingestion for commit X must stay retryable via same key or fresh key."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from knowledge_weaver.evolution.github_source import GitSyncResult
    from knowledge_weaver.storage.database import Database
    from knowledge_weaver.storage.schema import (
        Base,
        CorpusRow,
        GitHubSourceRow,
        JobRow,
        SourceRevisionRow,
        SourceRow,
    )

    async def _run() -> None:
        db_url = f"sqlite+aiosqlite:///{(tmp_path / 'retry.sqlite').as_posix()}"
        # Use sync sqlite via SQLAlchemy if aiosqlite is absent; fallback to in-memory fake DB.
        try:
            import aiosqlite  # noqa: F401

            use_sqlite = True
        except ImportError:
            use_sqlite = False

        corpus_id = "11111111-1111-4111-8111-111111111111"
        src_id = "22222222-2222-4222-8222-222222222222"
        sha_v1 = "a" * 40
        sha_v2 = "b" * 40
        snapshot_dir = tmp_path / "snap"
        snapshot_dir.mkdir()

        if use_sqlite:
            db = Database(db_url)
            async with db.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        else:
            db = None

        # Deterministic in-memory session covering SourceRow, GitHubSourceRow, JobRow,
        # and SourceRevisionRow so this runs cleanly even without aiosqlite.
        sources: dict[str, SourceRow] = {
            src_id: SourceRow(
                id=src_id,
                corpus_id=corpus_id,
                kind="python_repo",
                logical_uri=str(snapshot_dir),
                display_name="demo",
                license=None,
                created_at=datetime.now(UTC),
            )
        }
        githubs: dict[str, GitHubSourceRow] = {
            src_id: GitHubSourceRow(
                source_id=src_id,
                repo_url="https://github.com/octocat/demo",
                owner="octocat",
                repo_name="demo",
                ref_kind="branch",
                ref_name="main",
                default_branch="main",
                is_private=False,
                local_checkout_path=str(tmp_path / "mirror"),
                last_commit_sha=sha_v1,
                last_synced_at=datetime.now(UTC),
            )
        }
        jobs: dict[str, JobRow] = {}
        revisions: list[SourceRevisionRow] = []

        class _FakeScalars:
            def __init__(self, items: list[Any]) -> None:
                self._items = items

            def first(self) -> Any:
                return self._items[0] if self._items else None

            def all(self) -> list[Any]:
                return list(self._items)

        class _MemSession:
            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *exc: object) -> None:
                del exc

            async def get(self, model: Any, pk: str) -> Any:
                if model is SourceRow:
                    return sources.get(pk)
                if model is GitHubSourceRow:
                    return githubs.get(pk)
                if model is JobRow:
                    return jobs.get(pk)
                if model is CorpusRow:
                    return SimpleNamespace(id=pk, active_generation_id=None)
                return None

            def add(self, row: Any) -> None:
                if isinstance(row, SourceRow):
                    sources[row.id] = row
                elif isinstance(row, GitHubSourceRow):
                    githubs[row.source_id] = row
                elif isinstance(row, JobRow):
                    jobs[row.id] = row
                elif isinstance(row, SourceRevisionRow):
                    revisions.append(row)

            async def flush(self) -> None:
                return None

            async def commit(self) -> None:
                return None

            async def scalars(self, stmt: Any) -> _FakeScalars:
                text_sql = str(stmt)
                if "source_revisions" in text_sql:
                    ready = [
                        r.id
                        for r in revisions
                        if r.source_id == src_id
                        and r.commit_sha == sha_v2
                        and r.revision_status == "ready"
                    ]
                    return _FakeScalars(ready)
                if "jobs" in text_sql:
                    failed = [j for j in jobs.values() if j.state == "failed"]
                    return _FakeScalars(failed)
                return _FakeScalars([])

        ingest_calls: list[str] = []
        should_fail = {"value": True}

        class _FakePipeline:
            dense = None

            async def ingest(
                self,
                request: Any,
                *,
                revision_metadata: Any = None,
            ) -> Any:
                ingest_calls.append(request.idempotency_key)
                if should_fail["value"]:
                    raise KnowledgeWeaverError(
                        ErrorCode.PROVIDER_UNAVAILABLE,
                        "Qdrant temporarily unavailable",
                        retryable=True,
                    )
                rev_sha = (revision_metadata or {}).get("commit_sha")
                revisions.append(
                    SourceRevisionRow(
                        id=f"rev-{len(revisions) + 1}",
                        source_id=src_id,
                        source_version_id=None,
                        origin_type="github",
                        commit_sha=rev_sha,
                        tree_sha="c" * 40,
                        branch="main",
                        tag=None,
                        parent_commit=sha_v1,
                        parent_revision_id=None,
                        manifest_hash="d" * 64,
                        imported_at=datetime.now(UTC),
                        revision_status="ready",
                        file_count=1,
                        metadata_json={},
                    )
                )
                return SimpleNamespace(model_dump=lambda **_kw: {"ok": True})

        class _FakeSyncer:
            def sync(
                self,
                *,
                source_id: str,
                parsed: Any,
                token: str | None = None,
                previous_commit_sha: str | None = None,
            ) -> GitSyncResult:
                del source_id, parsed, token
                return GitSyncResult(
                    repo_mirror_dir=tmp_path / "mirror",
                    snapshot_dir=snapshot_dir,
                    commit_sha=sha_v2,
                    tree_sha="c" * 40,
                    branch="main",
                    tag=None,
                    parent_commit=sha_v1,
                    default_branch="main",
                    commit_message="v2",
                    author="Dev",
                    synced_at=datetime.now(UTC),
                    changed=previous_commit_sha != sha_v2,
                )

        product = LocalProduct.__new__(LocalProduct)
        product.config = SimpleNamespace(corpus_id=corpus_id, multi_corpus=False)  # type: ignore[assignment]
        product.database = SimpleNamespace(session=lambda: _MemSession())  # type: ignore[assignment]
        product.pipeline = _FakePipeline()  # type: ignore[assignment]
        product.github_syncer = _FakeSyncer()  # type: ignore[assignment]
        product._job_lock = asyncio.Lock()
        product._job_slots = asyncio.Semaphore(1)
        product._tasks = {}

        # 1. First refresh to commit v2 fails during background ingestion.
        first = await product.refresh_source(
            src_id,
            SourceRefreshCreate(idempotency_key="ref-v2-key1"),
        )
        assert first["changed"] is True
        assert first["job"] is not None
        await asyncio.gather(*list(product._tasks.values()))
        first_job = await product.get_job(first["job"]["job_id"])
        assert first_job.state == "failed"
        # Critical: last_commit_sha must NOT advance to sha_v2 after failed ingestion!
        assert githubs[src_id].last_commit_sha == sha_v1

        # 2. Retry with a FRESH idempotency key and retry_failed=False (e.g. UI Refresh button)
        #    must still detect commit v2 as unindexed/changed and succeed!
        should_fail["value"] = False
        second = await product.refresh_source(
            src_id,
            SourceRefreshCreate(idempotency_key="ref-v2-key2", retry_failed=False),
        )
        assert second["changed"] is True
        assert second["job"] is not None
        await asyncio.gather(*list(product._tasks.values()))
        second_job = await product.get_job(second["job"]["job_id"])
        assert second_job.state == "succeeded"
        assert githubs[src_id].last_commit_sha == sha_v2
        assert len(ingest_calls) == 2

        # 3. Subsequent refresh after success sees unchanged commit and submits no job.
        third = await product.refresh_source(
            src_id,
            SourceRefreshCreate(idempotency_key="ref-v2-key3", retry_failed=False),
        )
        assert third["changed"] is False
        assert third["job"] is None
        assert len(ingest_calls) == 2

        # 4. Legacy DB recovery: even if last_commit_sha was prematurely set to sha_v2
        #    with no ready SourceRevisionRow and a failed ingestion job, refresh recovers!
        revisions.clear()
        fourth = await product.refresh_source(
            src_id,
            SourceRefreshCreate(idempotency_key="ref-v2-key1", retry_failed=False),
        )
        assert fourth["job"] is not None
        await asyncio.gather(*list(product._tasks.values()))
        recovered_job = await product.get_job(fourth["job"]["job_id"])
        assert recovered_job.state == "succeeded"
        assert len(ingest_calls) == 3

        if db is not None:
            await db.dispose()

    asyncio.run(_run())


def test_local_product_investigations_run_concurrently_with_slow_mutation() -> None:
    """Investigations must not block behind mutations or mutate shared pipeline.dense.provider."""
    from types import SimpleNamespace

    from knowledge_weaver.storage.schema import JobRow

    async def _run() -> None:
        corpus_id = "11111111-1111-4111-8111-111111111111"
        jobs: dict[str, JobRow] = {}

        class _MemSession:
            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *exc: object) -> None:
                del exc

            async def get(self, model: Any, pk: str) -> Any:
                if model is JobRow:
                    return jobs.get(pk)
                return None

            def add(self, row: Any) -> None:
                if isinstance(row, JobRow):
                    jobs[row.id] = row

            async def commit(self) -> None:
                return None

        ingest_provider = SimpleNamespace(name="ingest-provider")
        fake_dense = SimpleNamespace(provider=ingest_provider, client="shared-qdrant-client")
        product = LocalProduct.__new__(LocalProduct)
        product.config = SimpleNamespace(corpus_id=corpus_id, multi_corpus=False)  # type: ignore[assignment]
        product.database = SimpleNamespace(session=lambda: _MemSession())  # type: ignore[assignment]
        product.pipeline = SimpleNamespace(
            dense=fake_dense,
            graph_store=object(),
            bm25=object(),
            symbol=object(),
            entity=object(),
        )  # type: ignore[assignment]
        product.store = object()  # type: ignore[assignment]
        product._job_lock = asyncio.Lock()
        product._mutation_slots = asyncio.Semaphore(1)
        product._investigation_slots = asyncio.Semaphore(4)
        product._job_slots = product._mutation_slots
        product._tasks = {}

        # 1. Verify _agent_retrievers scopes dense provider without mutating pipeline.dense.
        inv_provider_a = SimpleNamespace(name="inv-provider-a")
        inv_provider_b = SimpleNamespace(name="inv-provider-b")
        providers = iter([inv_provider_a, inv_provider_b])
        product._new_embedding_provider = lambda _ledger: next(providers)  # type: ignore[method-assign,assignment]
        retrievers_a = product._agent_retrievers(product._new_budget())
        retrievers_b = product._agent_retrievers(product._new_budget())
        assert product.pipeline.dense is fake_dense
        assert fake_dense.provider is ingest_provider
        assert retrievers_a["dense"].index is not fake_dense
        assert retrievers_b["dense"].index is not fake_dense
        assert retrievers_a["dense"].index.provider is inv_provider_a
        assert retrievers_b["dense"].index.provider is inv_provider_b
        assert retrievers_a["dense"].index.client == "shared-qdrant-client"

        # 2. Verify 2 investigations run concurrently while slow ingestion holds mutation slot,
        #    and a 2nd mutation (delete) still serializes behind ingestion.
        ingest_started = asyncio.Event()
        release_ingest = asyncio.Event()
        delete_started = asyncio.Event()
        inv1_started = asyncio.Event()
        inv2_started = asyncio.Event()

        async def _slow_ingest() -> dict[str, Any]:
            ingest_started.set()
            await release_ingest.wait()
            return {"report": {"ok": True}}

        async def _queued_delete() -> dict[str, Any]:
            delete_started.set()
            return {"report": {"deleted": True}}

        async def _inv_one() -> dict[str, Any]:
            inv1_started.set()
            await asyncio.wait_for(inv2_started.wait(), timeout=2.0)
            return {"status": "answered"}

        async def _inv_two() -> dict[str, Any]:
            inv2_started.set()
            await asyncio.wait_for(inv1_started.wait(), timeout=2.0)
            return {"status": "answered"}

        ingest_job = await product._submit_job(
            operation="ingestion",
            idempotency_key="ing-slow",
            request_payload={"source_id": "s1"},
            retry_failed=False,
            handler=_slow_ingest,
            corpus_id=corpus_id,
        )
        await asyncio.wait_for(ingest_started.wait(), timeout=2.0)

        delete_job = await product._submit_job(
            operation="delete",
            idempotency_key="del-queued",
            request_payload={"source_id": "s1"},
            retry_failed=False,
            handler=_queued_delete,
            corpus_id=corpus_id,
        )
        inv1_job = await product._submit_job(
            operation="investigation",
            idempotency_key="inv-1",
            request_payload={"query": "q1"},
            retry_failed=False,
            handler=_inv_one,
            corpus_id=corpus_id,
        )
        inv2_job = await product._submit_job(
            operation="investigation",
            idempotency_key="inv-2",
            request_payload={"query": "q2"},
            retry_failed=False,
            handler=_inv_two,
            corpus_id=corpus_id,
        )

        # Both investigations complete in parallel while ingestion is STILL blocked!
        await asyncio.wait_for(
            asyncio.gather(
                product._tasks[inv1_job.job_id],
                product._tasks[inv2_job.job_id],
            ),
            timeout=2.0,
        )
        assert (await product.get_job(inv1_job.job_id)).state == "succeeded"
        assert (await product.get_job(inv2_job.job_id)).state == "succeeded"
        assert not delete_started.is_set()
        assert (await product.get_job(ingest_job.job_id)).state == "running"
        assert delete_job.state == "queued"
        assert (await product.get_job(delete_job.job_id)).state == "queued"

        # Releasing ingestion unblocks queued delete cleanly.
        release_ingest.set()
        await asyncio.wait_for(asyncio.gather(*list(product._tasks.values())), timeout=2.0)
        assert delete_started.is_set()
        assert (await product.get_job(ingest_job.job_id)).state == "succeeded"
        assert (await product.get_job(delete_job.job_id)).state == "succeeded"

    asyncio.run(_run())


def test_finished_job_cannot_unregister_retry() -> None:
    import asyncio

    from knowledge_weaver.api.job_execution import track_job

    async def exercise() -> None:
        tasks: dict[str, asyncio.Task[None]] = {}
        operations: dict[str, str] = {}
        first = asyncio.create_task(asyncio.sleep(0))
        gate = asyncio.Event()

        async def wait_for_release() -> None:
            await gate.wait()

        retry = asyncio.create_task(wait_for_release())
        await first
        # Register a completed task to reproduce delayed callback delivery.
        track_job(tasks, operations, "id", "ingest", first)
        track_job(tasks, operations, "id", "ingest", retry)
        assert tasks["id"] is retry
        await asyncio.sleep(0)
        assert tasks["id"] is retry and operations["id"] == "ingest"
        gate.set()
        await retry
        assert not tasks and not operations

    asyncio.run(exercise())


def test_safe_display_name_allows_owner_repo_and_rejects_unsafe_paths() -> None:
    import pytest

    from knowledge_weaver.api.runtime import _safe_display_name
    from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError

    for valid in (
        "octocat/Hello-World",
        "pallets/itsdangerous",
        "my_org/my.repo-2",
        "Hello-World",
        "计网笔记.pdf",
        "2026 市场报告",
    ):
        assert _safe_display_name(valid, "fallback") == valid

    for invalid in (
        "/etc/passwd",
        "../escape",
        "octocat/..",
        "./Hello-World",
        "octocat/.",
        "a/b/c",
        "octocat//Hello-World",
        "octocat/",
        "/Hello-World",
        "octocat\\Hello-World",
        "C:\\repo\\demo",
        "C:repo",
        "bad\x00name",
        "a" * 121,
    ):
        with pytest.raises(KnowledgeWeaverError) as exc_info:
            _safe_display_name(invalid, "fallback")
        assert exc_info.value.code is ErrorCode.INVALID_INPUT
