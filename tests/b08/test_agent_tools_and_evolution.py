"""Unit, integration, and Scenario A-F E2E tests for B02-B15 Agent tools & evolution."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from knowledge_weaver import cli
from knowledge_weaver.agent import AgentServiceImpl
from knowledge_weaver.api.app import create_app
from knowledge_weaver.api.models import JobView, SourceView
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.ids import deterministic_id, evidence_id, provenance_id, sha256_text
from knowledge_weaver.evolution.call_graph import analyze_version_impact
from knowledge_weaver.evolution.diff_engine import compute_version_diff
from knowledge_weaver.evolution.github_source import GitHubRepoSyncer, parse_github_url
from knowledge_weaver.evolution.models import (
    GitHubRepoMetadata,
    SourceRevisionRecord,
    SourceSummary,
)
from knowledge_weaver.extraction import KnowledgeExtractor
from knowledge_weaver.ingestion import ManifestBuilder, StructuralChunker, StructuralParser
from knowledge_weaver.models import (
    AnswerStatus,
    Block,
    BlockKind,
    Budget,
    Chunk,
    ChunkConfig,
    ChunkSpan,
    CitationCheck,
    CountKind,
    Document,
    DocxLocator,
    Entity,
    Evidence,
    ExtractionRequest,
    IndexChannel,
    InvestigationRequest,
    Language,
    LLMRequest,
    LLMResult,
    ModelTokenUsage,
    ParseLimits,
    ParseRequest,
    PdfLocator,
    PolicyKind,
    ProvenanceMethod,
    Query,
    QueryContext,
    Relation,
    RetrievalQuery,
    RetrievalResult,
    Source,
    SourceKind,
    SubQuestion,
)
from knowledge_weaver.providers import ToolCall, ToolChatRequest, ToolChatResult
from knowledge_weaver.retrieval.hybrid import HybridRetriever
from knowledge_weaver.storage.schema import (
    Base,
    GenerationSourceRevisionRow,
    GitHubSourceRow,
    SourceRevisionRow,
)
from knowledge_weaver.tools import (
    DocumentBundle,
    InMemoryWorkspaceReader,
    RevisionSnapshotData,
    ToolExecutionContext,
    build_default_extended_tools,
)
from knowledge_weaver.ui.app import KwApiClient


def _run_git(args: list[str], cwd: Path) -> str:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", "KW Tester")
    env.setdefault("GIT_AUTHOR_EMAIL", "tester@knowledgeweaver.local")
    env.setdefault("GIT_COMMITTER_NAME", "KW Tester")
    env.setdefault("GIT_COMMITTER_EMAIL", "tester@knowledgeweaver.local")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _create_two_version_git_remote(tmp_path: Path) -> dict[str, Any]:
    """Create a real bare Git remote with v1 and v2 commits for Scenarios A-F."""
    remote_dir = tmp_path / "remote-org" / "weaver-demo.git"
    work_dir = tmp_path / "work"
    remote_dir.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    _run_git(["init", "--bare", str(remote_dir)], cwd=tmp_path)
    _run_git(["init", "-b", "main"], cwd=work_dir)
    _run_git(["remote", "add", "origin", str(remote_dir)], cwd=work_dir)

    # --- Commit v1 ---
    (work_dir / "app").mkdir(parents=True, exist_ok=True)
    (work_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (work_dir / "app" / "auth.py").write_text(
        '"""Authentication helpers."""\n\n'
        "WINOGRAD_MIN_INPUT_SHAPE = 4\n"
        'KW_MULTI_CORPUS = "enabled"\n'
        "HTTP_422 = 422\n\n\n"
        "def legacy_check(token: str) -> bool:\n"
        '    return token.startswith("tok_")\n\n\n'
        "def verify_token(token: str) -> bool:\n"
        "    if not token:\n"
        "        return False\n"
        "    return legacy_check(token)\n",
        encoding="utf-8",
    )
    (work_dir / "app" / "service.py").write_text(
        '"""Request handling service."""\n\n'
        "from app.auth import HTTP_422, verify_token\n\n\n"
        "class RequestRouter:\n"
        "    def dispatch(self, token: str) -> int:\n"
        "        return handle_request(token)\n\n\n"
        "def handle_request(token: str) -> int:\n"
        "    if not verify_token(token):\n"
        "        return HTTP_422\n"
        "    return 200\n",
        encoding="utf-8",
    )
    (work_dir / "app" / "legacy.py").write_text(
        '"""Legacy formatting utilities."""\n\n\n'
        "def format_error(code: int, detail: str) -> str:\n"
        '    return f"ERR-{code}: {detail}"\n\n\n'
        "def build_banner(name: str) -> str:\n"
        '    return f"=== {name} ==="\n',
        encoding="utf-8",
    )
    (work_dir / "README.md").write_text(
        "# Weaver Demo\n\n"
        "## Architecture\n"
        "Core request flow validates tokens using `verify_token`.\n\n"
        "### Auth Rules\n"
        "Use `KW_MULTI_CORPUS` to enable multi-corpus routing and `HTTP_422` "
        "for validation failures.\n",
        encoding="utf-8",
    )
    _run_git(["add", "."], cwd=work_dir)
    _run_git(["commit", "-m", "v1: initial auth and router"], cwd=work_dir)
    _run_git(["tag", "v1.0.0"], cwd=work_dir)
    v1_sha = _run_git(["rev-parse", "HEAD"], cwd=work_dir)
    _run_git(["push", "-u", "origin", "main", "--tags"], cwd=work_dir)

    return {
        "remote_dir": remote_dir,
        "work_dir": work_dir,
        "v1_sha": v1_sha,
    }


def _push_v2_commit(work_dir: Path) -> str:
    """Apply realistic v2 refactor (modify, rename, add file, change calls) and push."""
    (work_dir / "app" / "audit.py").write_text(
        '"""Audit logging module added in v2."""\n\n'
        "class AuditTrail:\n"
        "    def emit(self, event: str) -> str:\n"
        "        return record_audit(event)\n\n\n"
        "def record_audit(event: str) -> str:\n"
        '    return f"AUDIT:{event}"\n',
        encoding="utf-8",
    )
    (work_dir / "app" / "auth.py").write_text(
        '"""Authentication helpers updated in v2 with strict mode and audit."""\n\n'
        "from app.audit import record_audit\n\n"
        "WINOGRAD_MIN_INPUT_SHAPE = 4\n"
        'KW_MULTI_CORPUS = "strict"\n'
        "HTTP_422 = 422\n\n\n"
        "def validate_signature(token: str) -> bool:\n"
        '    return token.startswith("jwt_") and len(token) > 8\n\n\n'
        "def verify_token(token: str, strict: bool = True) -> bool:\n"
        "    if not token:\n"
        '        record_audit("empty_token")\n'
        "        return False\n"
        '    ok = validate_signature(token) if strict else token.startswith("tok_")\n'
        '    record_audit("token_ok" if ok else "token_denied")\n'
        "    return ok\n",
        encoding="utf-8",
    )
    (work_dir / "app" / "service.py").write_text(
        '"""Request handling service updated in v2."""\n\n'
        "from app.auth import HTTP_422, verify_token\n\n\n"
        "class RequestRouter:\n"
        "    def dispatch(self, token: str) -> int:\n"
        "        return handle_request(token)\n\n\n"
        "def handle_request(token: str) -> int:\n"
        "    if not verify_token(token, strict=True):\n"
        "        return HTTP_422\n"
        "    return 200\n",
        encoding="utf-8",
    )
    # Rename legacy.py -> compat.py with tiny edit so similarity rename detection triggers.
    legacy_text = (work_dir / "app" / "legacy.py").read_text(encoding="utf-8")
    (work_dir / "app" / "legacy.py").unlink()
    (work_dir / "app" / "compat.py").write_text(
        legacy_text.replace("Legacy formatting", "Compatibility formatting"),
        encoding="utf-8",
    )
    _run_git(["add", "-A"], cwd=work_dir)
    _run_git(
        ["commit", "-m", "v2: strict token signature verification and audit logging"], cwd=work_dir
    )
    _run_git(["tag", "v2.0.0"], cwd=work_dir)
    v2_sha = _run_git(["rev-parse", "HEAD"], cwd=work_dir)
    _run_git(["push", "origin", "main", "--tags"], cwd=work_dir)
    return v2_sha


async def _parse_snapshot_to_bundles(
    *,
    corpus_id: str,
    source_id: str,
    source_name: str,
    snapshot_dir: Path,
    revision_id: str,
    commit_sha: str,
    is_historical: bool,
) -> tuple[list[DocumentBundle], list[Entity], list[Relation], int]:
    """Run real ManifestBuilder -> StructuralParser -> StructuralChunker -> KnowledgeExtractor."""
    source = Source(
        id=source_id,
        corpus_id=corpus_id,
        kind=SourceKind.python_repo,
        logical_uri=str(snapshot_dir),
        display_name=source_name,
        created_at=datetime.now(UTC),
    )
    limits = ParseLimits()
    manifest = ManifestBuilder().build(source, snapshot_dir, limits, revision=commit_sha)
    assert manifest.source_version is not None
    parser = StructuralParser()
    parsed = await parser.parse_detailed(
        ParseRequest(
            source=source,
            source_version=manifest.source_version,
            allowed_root=str(snapshot_dir),
            limits=limits,
        )
    )
    chunker = StructuralChunker()
    extractor = KnowledgeExtractor()
    chunk_config = ChunkConfig(fingerprint="test-chunker-v1")

    bundles: list[DocumentBundle] = []
    all_entities: list[Entity] = []
    all_relations: list[Relation] = []
    for doc in parsed.parsed_source.documents:
        chunks = chunker.split(doc, chunk_config)
        evidences: list[Evidence] = []
        for chunk in chunks:
            prov_id = provenance_id(
                ProvenanceMethod.PARSER_EXCERPT.value,
                "test-pipeline",
                source_id,
                doc.id,
            )
            for span in chunk.spans:
                start = max(0, min(len(chunk.text), span.chunk_start))
                end = max(start, min(len(chunk.text), span.chunk_end))
                if end <= start:
                    start, end = 0, min(len(chunk.text), 200)
                raw_slice = chunk.text[start:end]
                quote = raw_slice.strip()
                if not quote:
                    continue
                q_start = start + raw_slice.index(quote)
                q_end = q_start + len(quote)
                ev = Evidence(
                    id=evidence_id(chunk.id, q_start, q_end, quote, prov_id),
                    chunk_id=chunk.id,
                    start=q_start,
                    end=q_end,
                    locator=span.locator,
                    quote=quote,
                    provenance_id=prov_id,
                )
                evidences.append(ev)
        ext = await extractor.extract(
            ExtractionRequest(
                document=doc,
                chunks=chunks,
                producer_fingerprint="test-extractor-v1",
            )
        )
        ev_by_id = {ev.id: ev for ev in evidences}
        for ev in ext.evidence:
            ev_by_id.setdefault(ev.id, ev)
        evidences = list(ev_by_id.values())
        all_entities.extend(ext.entities)
        all_relations.extend(ext.relations)
        bundles.append(
            DocumentBundle(
                source_id=source_id,
                source_name=source_name,
                source_kind=SourceKind.python_repo.value,
                document=doc,
                chunks=chunks,
                evidences=evidences,
                revision_id=revision_id,
                is_historical=is_historical,
            )
        )
    return bundles, all_entities, all_relations, len(manifest.source_version.files)


def _make_pdf_and_docx_bundles(source_pdf_id: str, source_docx_id: str) -> list[DocumentBundle]:
    """Build multi-page PDF and multi-section DOCX DocumentBundles for outline/read tests."""
    pdf_text = (
        "Chapter 1 Overview\nKnowledgeWeaver indexes multi-format sources.\n\n"
        "Chapter 2 Architecture\nThe storage layer maintains atomic Generations.\n\n"
        "Chapter 4 Version Evolution\nSourceRevision tracks immutable commits and diffs.\n"
    )
    c1_start = 0
    c1_end = pdf_text.index("Chapter 2")
    c2_start = c1_end
    c2_end = pdf_text.index("Chapter 4")
    c4_start = c2_end
    c4_end = len(pdf_text)

    pdf_doc_id = deterministic_id("doc", {"source": source_pdf_id, "path": "manual.pdf"})
    pdf_blocks = [
        Block(
            id=deterministic_id("blk", {"doc": pdf_doc_id, "p": 1}),
            kind=BlockKind.heading,
            text="Chapter 1 Overview",
            heading_path=["Chapter 1 Overview"],
            start=0,
            end=18,
            locator=PdfLocator(page=1, block=0),
        ),
        Block(
            id=deterministic_id("blk", {"doc": pdf_doc_id, "p": 2}),
            kind=BlockKind.heading,
            text="Chapter 2 Architecture",
            heading_path=["Chapter 2 Architecture"],
            start=c2_start,
            end=c2_start + 22,
            locator=PdfLocator(page=2, block=0),
        ),
        Block(
            id=deterministic_id("blk", {"doc": pdf_doc_id, "p": 4}),
            kind=BlockKind.heading,
            text="Chapter 4 Version Evolution",
            heading_path=["Chapter 4 Version Evolution"],
            start=c4_start,
            end=c4_start + 27,
            locator=PdfLocator(page=4, block=0),
        ),
    ]
    pdf_doc = Document(
        id=pdf_doc_id,
        source_id=source_pdf_id,
        relative_path="manual.pdf",
        raw_hash=sha256_text(pdf_text),
        parser_fingerprint="test-pdf-v1",
        normalized_text=pdf_text,
        blocks=pdf_blocks,
    )
    pdf_chunks = [
        Chunk(
            id=deterministic_id("chk", {"doc": pdf_doc_id, "p": page}),
            document_id=pdf_doc_id,
            text=pdf_text[s:e],
            text_hash=sha256_text(pdf_text[s:e]),
            is_leaf=True,
            structure_type="paragraph",
            heading_path=[f"Page {page}"],
            chunker_fingerprint="test-chunker-v1",
            spans=[
                ChunkSpan(
                    document_start=s,
                    document_end=e,
                    chunk_start=0,
                    chunk_end=e - s,
                    locator=PdfLocator(page=page, block=0),
                )
            ],
        )
        for page, s, e in [(1, c1_start, c1_end), (2, c2_start, c2_end), (4, c4_start, c4_end)]
    ]
    pdf_prov = provenance_id(
        ProvenanceMethod.PARSER_EXCERPT.value, "test-pdf", source_pdf_id, pdf_doc_id
    )
    pdf_evidences: list[Evidence] = []
    for c in pdf_chunks:
        q = c.text.strip()
        qs = c.text.index(q)
        qe = qs + len(q)
        pdf_evidences.append(
            Evidence(
                id=evidence_id(c.id, qs, qe, q, pdf_prov),
                chunk_id=c.id,
                start=qs,
                end=qe,
                locator=c.spans[0].locator,
                quote=q,
                provenance_id=pdf_prov,
            )
        )

    docx_text = "1 Introduction\nOverview paragraph.\n\n1.1 Scope\nDetailed scope notes.\n"
    docx_doc_id = deterministic_id("doc", {"source": source_docx_id, "path": "spec.docx"})
    docx_doc = Document(
        id=docx_doc_id,
        source_id=source_docx_id,
        relative_path="spec.docx",
        raw_hash=sha256_text(docx_text),
        parser_fingerprint="test-docx-v1",
        normalized_text=docx_text,
        blocks=[
            Block(
                id=deterministic_id("blk", {"doc": docx_doc_id, "i": 0}),
                kind=BlockKind.heading,
                text="1 Introduction",
                heading_path=["1 Introduction"],
                start=0,
                end=14,
                locator=DocxLocator(block=0),
            ),
            Block(
                id=deterministic_id("blk", {"doc": docx_doc_id, "i": 1}),
                kind=BlockKind.heading,
                text="1.1 Scope",
                heading_path=["1 Introduction", "1.1 Scope"],
                start=36,
                end=45,
                locator=DocxLocator(block=2),
            ),
        ],
    )
    docx_chunk = Chunk(
        id=deterministic_id("chk", {"doc": docx_doc_id, "i": 0}),
        document_id=docx_doc_id,
        text=docx_text,
        text_hash=sha256_text(docx_text),
        is_leaf=True,
        structure_type="paragraph",
        heading_path=["1 Introduction"],
        chunker_fingerprint="test-chunker-v1",
        spans=[
            ChunkSpan(
                document_start=0,
                document_end=len(docx_text),
                chunk_start=0,
                chunk_end=len(docx_text),
                locator=DocxLocator(block=0),
            )
        ],
    )
    docx_prov = provenance_id(
        ProvenanceMethod.PARSER_EXCERPT.value, "test-docx", source_docx_id, docx_doc_id
    )
    docx_q = docx_text.strip()
    docx_qs = docx_text.index(docx_q)
    docx_qe = docx_qs + len(docx_q)
    docx_ev = Evidence(
        id=evidence_id(docx_chunk.id, docx_qs, docx_qe, docx_q, docx_prov),
        chunk_id=docx_chunk.id,
        start=docx_qs,
        end=docx_qe,
        locator=docx_chunk.spans[0].locator,
        quote=docx_q,
        provenance_id=docx_prov,
    )

    return [
        DocumentBundle(
            source_id=source_pdf_id,
            source_name="Architecture Manual PDF",
            source_kind=SourceKind.pdf.value,
            document=pdf_doc,
            chunks=pdf_chunks,
            evidences=pdf_evidences,
        ),
        DocumentBundle(
            source_id=source_docx_id,
            source_name="Design Spec DOCX",
            source_kind=SourceKind.docx.value,
            document=docx_doc,
            chunks=[docx_chunk],
            evidences=[docx_ev],
        ),
    ]


async def _build_full_evolution_workspace(tmp_path: Path) -> dict[str, Any]:
    """E2E fixture with real 2-version Git repo + PDF + DOCX inside InMemoryWorkspaceReader."""
    corpus_id = deterministic_id("corpus", {"name": "evolution"})
    gen_v1_id = deterministic_id("gen", {"corpus": corpus_id, "v": 1})
    gen_v2_id = deterministic_id("gen", {"corpus": corpus_id, "v": 2})
    repo_source_id = deterministic_id("src", {"name": "weaver-demo"})
    pdf_source_id = deterministic_id("src", {"name": "manual-pdf"})
    docx_source_id = deterministic_id("src", {"name": "spec-docx"})
    pending_source_id = deterministic_id("src", {"name": "pending-notes"})

    git_info = _create_two_version_git_remote(tmp_path)
    syncer = GitHubRepoSyncer(tmp_path / "github_storage")
    parsed_local = parse_github_url(str(git_info["remote_dir"]), allow_local_git_url=True)

    sync_v1 = syncer.sync(source_id=repo_source_id, parsed=parsed_local)
    rev1_id = deterministic_id("rev", {"source": repo_source_id, "sha": sync_v1.commit_sha})
    bundles_v1, ents_v1, rels_v1, fc_v1 = await _parse_snapshot_to_bundles(
        corpus_id=corpus_id,
        source_id=repo_source_id,
        source_name="weaver-demo",
        snapshot_dir=sync_v1.snapshot_dir,
        revision_id=rev1_id,
        commit_sha=sync_v1.commit_sha,
        is_historical=True,
    )

    v2_sha = _push_v2_commit(git_info["work_dir"])
    sync_v2 = syncer.sync(
        source_id=repo_source_id,
        parsed=parsed_local,
        previous_commit_sha=sync_v1.commit_sha,
    )
    assert sync_v2.commit_sha == v2_sha
    rev2_id = deterministic_id("rev", {"source": repo_source_id, "sha": sync_v2.commit_sha})
    bundles_v2, ents_v2, rels_v2, fc_v2 = await _parse_snapshot_to_bundles(
        corpus_id=corpus_id,
        source_id=repo_source_id,
        source_name="weaver-demo",
        snapshot_dir=sync_v2.snapshot_dir,
        revision_id=rev2_id,
        commit_sha=sync_v2.commit_sha,
        is_historical=False,
    )

    t1 = datetime.now(UTC) - timedelta(hours=2)
    t2 = datetime.now(UTC) - timedelta(minutes=10)
    rev1_rec = SourceRevisionRecord(
        revision_id=rev1_id,
        source_id=repo_source_id,
        origin_type="github",
        commit_sha=sync_v1.commit_sha,
        tree_sha=sync_v1.tree_sha,
        branch="main",
        tag="v1.0.0",
        parent_commit=None,
        parent_revision_id=None,
        manifest_hash=sha256_text(sync_v1.commit_sha),
        imported_at=t1,
        revision_status="ready",
        file_count=fc_v1,
        generation_ids=[gen_v1_id],
        is_current=False,
        metadata={"commit_message": sync_v1.commit_message},
    )
    rev2_rec = SourceRevisionRecord(
        revision_id=rev2_id,
        source_id=repo_source_id,
        origin_type="github",
        commit_sha=sync_v2.commit_sha,
        tree_sha=sync_v2.tree_sha,
        branch="main",
        tag="v2.0.0",
        parent_commit=sync_v1.commit_sha,
        parent_revision_id=rev1_id,
        manifest_hash=sha256_text(sync_v2.commit_sha),
        imported_at=t2,
        revision_status="ready",
        file_count=fc_v2,
        generation_ids=[gen_v2_id],
        is_current=True,
        metadata={"commit_message": sync_v2.commit_message},
    )

    md_source_id = deterministic_id("src", {"name": "readme-md"})
    md_doc_path = tmp_path / "md_docs"
    md_doc_path.mkdir(parents=True, exist_ok=True)
    (md_doc_path / "README.md").write_text(
        "# Weaver Demo\n\n"
        "## Architecture\n"
        "Core request flow validates tokens using `verify_token`.\n\n"
        "### Auth Rules\n"
        "Use `KW_MULTI_CORPUS` to enable multi-corpus routing and `HTTP_422` "
        "for validation failures.\n",
        encoding="utf-8",
    )
    md_source = Source(
        id=md_source_id,
        corpus_id=corpus_id,
        kind=SourceKind.markdown,
        logical_uri=str(md_doc_path),
        display_name="Weaver Docs MD",
        created_at=datetime.now(UTC),
    )
    md_manifest = ManifestBuilder().build(md_source, md_doc_path, ParseLimits())
    assert md_manifest.source_version is not None
    md_parsed = await StructuralParser().parse_detailed(
        ParseRequest(
            source=md_source,
            source_version=md_manifest.source_version,
            allowed_root=str(md_doc_path),
            limits=ParseLimits(),
        )
    )
    md_doc = md_parsed.parsed_source.documents[0]
    md_chunks = StructuralChunker().split(md_doc, ChunkConfig(fingerprint="test-chunker-v1"))
    md_prov = provenance_id(
        ProvenanceMethod.PARSER_EXCERPT.value, "test-md", md_source_id, md_doc.id
    )
    md_evs: list[Evidence] = []
    for ch in md_chunks:
        q = ch.text.strip()
        if not q:
            continue
        qs = ch.text.index(q)
        qe = qs + len(q)
        md_evs.append(
            Evidence(
                id=evidence_id(ch.id, qs, qe, q, md_prov),
                chunk_id=ch.id,
                start=qs,
                end=qe,
                locator=ch.spans[0].locator,
                quote=q,
                provenance_id=md_prov,
            )
        )
    md_bundle = DocumentBundle(
        source_id=md_source_id,
        source_name="Weaver Docs MD",
        source_kind=SourceKind.markdown.value,
        document=md_doc,
        chunks=md_chunks,
        evidences=md_evs,
    )

    pdf_docx_bundles = [md_bundle, *_make_pdf_and_docx_bundles(pdf_source_id, docx_source_id)]
    sources = [
        SourceSummary(
            source_id=repo_source_id,
            corpus_id=corpus_id,
            display_name="weaver-demo",
            kind=SourceKind.python_repo.value,
            origin_type="github",
            logical_uri=parsed_local.repo_url,
            index_status="indexed",
            active_generation_id=gen_v2_id,
            document_count=len(bundles_v2),
            file_count=fc_v2,
            revision_count=2,
            latest_revision_id=rev2_id,
            latest_commit_sha=sync_v2.commit_sha,
            github=GitHubRepoMetadata(
                repo_url=parsed_local.repo_url,
                owner=parsed_local.owner,
                repo_name=parsed_local.repo_name,
                ref_kind="branch",
                ref_name="main",
                default_branch="main",
                last_commit_sha=sync_v2.commit_sha,
                last_synced_at=t2,
            ),
        ),
        SourceSummary(
            source_id=pdf_source_id,
            corpus_id=corpus_id,
            display_name="Architecture Manual PDF",
            kind=SourceKind.pdf.value,
            origin_type="local",
            logical_uri="manual.pdf",
            index_status="indexed",
            active_generation_id=gen_v2_id,
            document_count=1,
            file_count=1,
            revision_count=1,
        ),
        SourceSummary(
            source_id=docx_source_id,
            corpus_id=corpus_id,
            display_name="Design Spec DOCX",
            kind=SourceKind.docx.value,
            origin_type="local",
            logical_uri="spec.docx",
            index_status="indexed",
            active_generation_id=gen_v2_id,
            document_count=1,
            file_count=1,
            revision_count=1,
        ),
        SourceSummary(
            source_id=md_source_id,
            corpus_id=corpus_id,
            display_name="Weaver Docs MD",
            kind=SourceKind.markdown.value,
            origin_type="local",
            logical_uri="README.md",
            index_status="indexed",
            active_generation_id=gen_v2_id,
            document_count=1,
            file_count=1,
            revision_count=1,
        ),
        SourceSummary(
            source_id=pending_source_id,
            corpus_id=corpus_id,
            display_name="Unindexed Notes",
            kind=SourceKind.markdown.value,
            origin_type="local",
            logical_uri="notes.md",
            index_status="pending",
            active_generation_id=gen_v2_id,
            document_count=0,
            file_count=0,
            revision_count=0,
        ),
    ]

    reader = InMemoryWorkspaceReader(
        corpus_id=corpus_id,
        active_generation_id=gen_v2_id,
        sources=sources,
        documents=[*bundles_v2, *pdf_docx_bundles],
        revisions={repo_source_id: [rev2_rec, rev1_rec]},
        revision_snapshots={
            (repo_source_id, rev1_id): RevisionSnapshotData(
                revision=rev1_rec,
                source_name="weaver-demo",
                source_kind=SourceKind.python_repo.value,
                documents=bundles_v1,
                entities=ents_v1,
                relations=rels_v1,
                is_historical=True,
            ),
            (repo_source_id, rev2_id): RevisionSnapshotData(
                revision=rev2_rec,
                source_name="weaver-demo",
                source_kind=SourceKind.python_repo.value,
                documents=bundles_v2,
                entities=ents_v2,
                relations=rels_v2,
                is_historical=False,
            ),
        },
        entities=ents_v2,
        relations=rels_v2,
    )
    context = QueryContext(
        corpus_id=corpus_id,
        generation_id=gen_v2_id,
        request_id=deterministic_id("req", {"name": "evolution-test"}),
        deadline_utc=datetime.now(UTC) + timedelta(minutes=5),
    )
    return {
        "corpus_id": corpus_id,
        "gen_v1_id": gen_v1_id,
        "gen_v2_id": gen_v2_id,
        "repo_source_id": repo_source_id,
        "md_source_id": md_source_id,
        "pdf_source_id": pdf_source_id,
        "docx_source_id": docx_source_id,
        "pending_source_id": pending_source_id,
        "rev1_id": rev1_id,
        "rev2_id": rev2_id,
        "sync_v1": sync_v1,
        "sync_v2": sync_v2,
        "syncer": syncer,
        "parsed_local": parsed_local,
        "reader": reader,
        "context": context,
        "bundles_v1": bundles_v1,
        "bundles_v2": bundles_v2,
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b02_extended_tool_registry_validation_and_scope_guard(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    expected_tools = {
        "list_sources",
        "get_document_outline",
        "read_context",
        "grep_text",
        "list_source_revisions",
        "diff_versions",
        "trace_call_graph",
    }
    assert set(registry.names()) == expected_tools

    tool_ctx = ToolExecutionContext(
        query_context=ws["context"],
        request_id=ws["context"].request_id,
        allowed_source_ids=frozenset({ws["repo_source_id"]}),
    )

    with pytest.raises(KnowledgeWeaverError) as err_unknown:
        await registry.execute("nonexistent_tool", {}, tool_ctx)
    assert err_unknown.value.code is ErrorCode.SCHEMA_INVALID

    # Forbidden scope injection must fail closed.
    for forbidden_key in ("corpus_id", "generation_id", "source_ids"):
        with pytest.raises(KnowledgeWeaverError) as err_scope:
            await registry.execute("list_sources", {forbidden_key: "hijack"}, tool_ctx)
        assert err_scope.value.code is ErrorCode.SCHEMA_INVALID

    # Unknown additional property must fail schema validation.
    with pytest.raises(KnowledgeWeaverError) as err_schema:
        await registry.execute("grep_text", {"pattern": "HTTP_422", "bogus_flag": True}, tool_ctx)
    assert err_schema.value.code is ErrorCode.SCHEMA_INVALID

    # Unauthorized source_id outside allowed_source_ids must fail closed.
    with pytest.raises(KnowledgeWeaverError) as err_auth:
        await registry.execute(
            "list_source_revisions", {"source_id": ws["pdf_source_id"]}, tool_ctx
        )
    assert err_auth.value.code is ErrorCode.MISSING_REFERENCE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b03_list_sources_filters_and_pagination(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-b03")

    all_res = await registry.execute("list_sources", {"limit": 10}, tool_ctx)
    assert all_res.payload["total_count"] == 5
    assert all_res.payload["active_generation_id"] == ws["gen_v2_id"]

    gh_res = await registry.execute("list_sources", {"origin_type": "github"}, tool_ctx)
    assert gh_res.payload["total_count"] == 1
    gh_src = gh_res.payload["sources"][0]
    assert gh_src["source_id"] == ws["repo_source_id"]
    assert gh_src["revision_count"] == 2
    assert gh_src["latest_commit_sha"] == ws["sync_v2"].commit_sha
    assert gh_src["github"]["repo_name"] == "weaver-demo"

    pending_res = await registry.execute("list_sources", {"status": "pending"}, tool_ctx)
    assert pending_res.payload["total_count"] == 1
    assert pending_res.payload["sources"][0]["source_id"] == ws["pending_source_id"]

    page_res = await registry.execute("list_sources", {"limit": 2, "offset": 1}, tool_ctx)
    assert len(page_res.payload["sources"]) == 2
    assert page_res.payload["total_count"] == 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b04_get_document_outline_multiformat(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-b04")

    # Python + Markdown outlines from GitHub repo.
    repo_out = await registry.execute(
        "get_document_outline", {"source_id": ws["repo_source_id"]}, tool_ctx
    )
    by_path = {doc["relative_path"]: doc for doc in repo_out.payload["documents"]}
    assert "app/service.py" in by_path
    service_titles = [e["title"] for e in by_path["app/service.py"]["entries"]]
    assert any("RequestRouter" in t for t in service_titles)
    assert any("dispatch" in t for t in service_titles)
    assert any("handle_request" in t for t in service_titles)

    # Markdown heading outline from parsed Markdown source.
    md_out = await registry.execute(
        "get_document_outline", {"source_id": ws["md_source_id"]}, tool_ctx
    )
    md_titles = [e["title"] for e in md_out.payload["documents"][0]["entries"]]
    assert "Weaver Demo" in md_titles
    assert "Architecture" in md_titles
    assert "Auth Rules" in md_titles

    # PDF chapter & page outline.
    pdf_out = await registry.execute(
        "get_document_outline", {"source_id": ws["pdf_source_id"]}, tool_ctx
    )
    pdf_entries = pdf_out.payload["documents"][0]["entries"]
    assert any(e["title"] == "Chapter 4 Version Evolution" and e["page"] == 4 for e in pdf_entries)

    # DOCX section outline.
    docx_out = await registry.execute(
        "get_document_outline", {"source_id": ws["docx_source_id"]}, tool_ctx
    )
    docx_entries = docx_out.payload["documents"][0]["entries"]
    assert any(e["title"] == "1.1 Scope" and e["level"] >= 2 for e in docx_entries)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b05_read_context_parent_surrounding_and_range(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-b05")

    auth_bundle = next(b for b in ws["bundles_v2"] if b.document.relative_path == "app/auth.py")
    target_ev = auth_bundle.evidences[0]

    # mode=parent
    parent_res = await registry.execute(
        "read_context", {"mode": "parent", "evidence_id": target_ev.id}, tool_ctx
    )
    assert parent_res.payload["passages"]
    assert parent_res.evidence_ids
    assert parent_res.payload["passages"][0]["relative_path"] == "app/auth.py"

    # mode=surrounding
    surr_res = await registry.execute(
        "read_context", {"mode": "surrounding", "evidence_id": target_ev.id, "window": 1}, tool_ctx
    )
    assert surr_res.payload["passages"]

    # mode=range by line numbers (Python)
    line_res = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["repo_source_id"],
            "path": "app/auth.py",
            "line_start": 10,
            "line_end": 22,
        },
        tool_ctx,
    )
    joined = "\n".join(p["text"] for p in line_res.payload["passages"])
    assert "def verify_token" in joined
    assert "record_audit" in joined

    # mode=range by PDF page numbers
    pdf_res = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["pdf_source_id"],
            "path": "manual.pdf",
            "page_start": 4,
            "page_end": 4,
        },
        tool_ctx,
    )
    assert pdf_res.payload["passages"]
    assert "SourceRevision tracks immutable commits" in pdf_res.payload["passages"][0]["text"]
    assert pdf_res.evidence_ids

    # max_chars truncation
    trunc_res = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["repo_source_id"],
            "path": "app/auth.py",
            "line_start": 1,
            "line_end": 25,
            "max_chars": 200,
        },
        tool_ctx,
    )
    assert trunc_res.payload["truncated"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b06_grep_text_literal_regex_and_revision_filter(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-b06")

    # Literal constant search across multiple files
    const_res = await registry.execute(
        "grep_text", {"pattern": "HTTP_422", "context_lines": 1}, tool_ctx
    )
    matched_paths = {m["relative_path"] for m in const_res.payload["matches"]}
    assert {"app/auth.py", "app/service.py", "README.md"}.issubset(matched_paths)
    assert const_res.evidence_ids

    # Exact environment/config key search
    winograd_res = await registry.execute(
        "grep_text", {"pattern": "WINOGRAD_MIN_INPUT_SHAPE"}, tool_ctx
    )
    assert winograd_res.payload["total_matches"] == 1
    assert winograd_res.payload["matches"][0]["relative_path"] == "app/auth.py"

    # Regex + path_glob search
    regex_res = await registry.execute(
        "grep_text",
        {"pattern": r"KW_MULTI_\w+", "regex": True, "path_glob": "*.py"},
        tool_ctx,
    )
    assert regex_res.payload["total_matches"] == 1
    assert "strict" in regex_res.payload["matches"][0]["line_text"]

    # Historical revision grep (v1 had legacy_check, v2 removed it!)
    v1_grep = await registry.execute(
        "grep_text",
        {
            "pattern": "legacy_check",
            "source_id": ws["repo_source_id"],
            "revision_id": ws["rev1_id"],
        },
        tool_ctx,
    )
    assert v1_grep.payload["total_matches"] >= 2
    assert v1_grep.historical_evidence_ids

    v2_grep = await registry.execute(
        "grep_text",
        {"pattern": "legacy_check", "source_id": ws["repo_source_id"]},
        tool_ctx,
    )
    assert v2_grep.payload["total_matches"] == 0


@pytest.mark.unit
def test_b07_b09_alembic_0003_migration_and_orm_schema() -> None:
    # Verify ORM metadata contains the 3 new tables.
    assert GitHubSourceRow.__tablename__ in Base.metadata.tables
    assert SourceRevisionRow.__tablename__ in Base.metadata.tables
    assert GenerationSourceRevisionRow.__tablename__ in Base.metadata.tables

    # Dynamically load migration 0003 and execute upgrade -> downgrade -> upgrade against SQLite.
    mig_path = (
        Path(__file__).resolve().parents[2]
        / "migrations"
        / "versions"
        / "0003_source_revisions_and_github.py"
    )
    spec = importlib.util.spec_from_file_location("kw_mig_0003", mig_path)
    assert spec is not None and spec.loader is not None
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)
    assert mig_mod.revision == "0003_source_revisions_and_github"
    assert mig_mod.down_revision == "0002_corpus_active_generation_fk"

    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        # Minimal prerequisite parent tables matching 0001/0002 FK targets.
        conn.execute(sa.text("CREATE TABLE sources (id VARCHAR(36) PRIMARY KEY)"))
        conn.execute(sa.text("CREATE TABLE source_versions (id VARCHAR(36) PRIMARY KEY)"))
        conn.execute(sa.text("CREATE TABLE generations (id VARCHAR(36) PRIMARY KEY)"))

        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            mig_mod.upgrade()
            tables_after_up = set(sa.inspect(conn).get_table_names())
            assert {"github_sources", "source_revisions", "generation_source_revisions"}.issubset(
                tables_after_up
            )
            # Re-running upgrade is idempotent.
            mig_mod.upgrade()
            # Downgrade cleanly removes the new tables.
            mig_mod.downgrade()
            tables_after_down = set(sa.inspect(conn).get_table_names())
            assert "github_sources" not in tables_after_down
            assert "source_revisions" not in tables_after_down
            assert "generation_source_revisions" not in tables_after_down
            # Re-upgrade restores them cleanly.
            mig_mod.upgrade()
            assert "source_revisions" in set(sa.inspect(conn).get_table_names())


@pytest.mark.unit
def test_b08_scenario_a_and_b_github_sync_refresh_and_snapshot_restore(tmp_path: Path) -> None:
    # URL validation rules
    parsed = parse_github_url("https://github.com/octocat/hello-world.git")
    assert parsed.owner == "octocat"
    assert parsed.repo_name == "hello-world"
    assert parsed.repo_url == "https://github.com/octocat/hello-world"

    parsed_tree = parse_github_url("https://github.com/octocat/hello-world/tree/release/v2")
    assert parsed_tree.ref_kind == "branch"
    assert parsed_tree.ref_name == "release/v2"

    with pytest.raises(KnowledgeWeaverError):
        parse_github_url("https://user:secret@github.com/octocat/hello-world")
    with pytest.raises(KnowledgeWeaverError):
        parse_github_url("http://github.com/octocat/hello-world")

    # Real bare Git repo Scenarios A & B
    git_info = _create_two_version_git_remote(tmp_path)
    syncer = GitHubRepoSyncer(tmp_path / "mirrors")
    local_parsed = parse_github_url(str(git_info["remote_dir"]), allow_local_git_url=True)

    # Scenario A: Initial import
    res1 = syncer.sync(source_id="src-gh-1", parsed=local_parsed)
    assert res1.changed is True
    assert res1.commit_sha == git_info["v1_sha"]
    assert res1.branch == "main"
    assert (res1.snapshot_dir / "app" / "legacy.py").exists()

    # Refresh with no remote changes -> changed=False
    res_same = syncer.sync(
        source_id="src-gh-1", parsed=local_parsed, previous_commit_sha=res1.commit_sha
    )
    assert res_same.changed is False
    assert res_same.commit_sha == res1.commit_sha

    # Scenario B: Push v2 commit and refresh -> fetches from origin, detects change!
    v2_sha = _push_v2_commit(git_info["work_dir"])
    res2 = syncer.sync(
        source_id="src-gh-1", parsed=local_parsed, previous_commit_sha=res1.commit_sha
    )
    assert res2.changed is True
    assert res2.commit_sha == v2_sha
    assert res2.parent_commit == res1.commit_sha
    assert (res2.snapshot_dir / "app" / "audit.py").exists()
    assert (res2.snapshot_dir / "app" / "compat.py").exists()
    assert not (res2.snapshot_dir / "app" / "legacy.py").exists()

    # Tag & explicit commit resolution
    tag_parsed = parse_github_url(
        str(git_info["remote_dir"]),
        ref_kind="tag",
        ref_name="v1.0.0",
        allow_local_git_url=True,
    )
    res_tag = syncer.sync(source_id="src-gh-1", parsed=tag_parsed)
    assert res_tag.commit_sha == git_info["v1_sha"]
    assert res_tag.tag == "v1.0.0"

    # Snapshot restoration of older commit
    restored_v1 = syncer.materialize_snapshot(source_id="src-gh-1", commit_sha=git_info["v1_sha"])
    assert (restored_v1 / "app" / "legacy.py").exists()
    assert not (restored_v1 / "app" / "audit.py").exists()

    # Private token scrubbing on git failure
    bad_parsed = parse_github_url(
        str(git_info["remote_dir"]),
        ref_kind="branch",
        ref_name="no-such-branch-xyz",
        allow_local_git_url=True,
    )
    secret_tok = "ghp_SUPERSECRETTOKEN999999"
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        syncer.sync(source_id="src-gh-1", parsed=bad_parsed, token=secret_tok)
    assert secret_tok not in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b10_b11_scenario_c_revisions_and_five_layer_diff(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])

    async def _fake_llm_summary(_system_prompt: str, diff_prompt: str) -> str | None:
        assert "verify_token" in diff_prompt
        return (
            "v2 introduced strict JWT signature verification in verify_token "
            "and added audit logging."
        )

    tool_ctx = ToolExecutionContext(
        query_context=ws["context"],
        request_id="r-b10-b11",
        llm_summarizer=_fake_llm_summary,
    )

    # B10: list_source_revisions
    rev_res = await registry.execute(
        "list_source_revisions", {"source_id": ws["repo_source_id"]}, tool_ctx
    )
    assert rev_res.payload["total_revisions"] == 2
    assert rev_res.payload["current_revision_id"] == ws["rev2_id"]
    revs = rev_res.payload["revisions"]
    assert revs[0]["commit_sha"] == ws["sync_v2"].commit_sha
    assert revs[0]["generation_ids"] == [ws["gen_v2_id"]]
    assert revs[1]["commit_sha"] == ws["sync_v1"].commit_sha
    assert revs[1]["generation_ids"] == [ws["gen_v1_id"]]

    # Prefix lookup
    pref_res = await registry.execute(
        "list_source_revisions",
        {"source_id": ws["repo_source_id"], "commit_prefix": ws["sync_v1"].commit_sha[:7]},
        tool_ctx,
    )
    assert pref_res.payload["total_revisions"] == 1

    # B11 / Scenario C: 5-layer diff_versions (omitting from/to defaults to prev -> latest)
    diff_res = await registry.execute(
        "diff_versions",
        {"source_id": ws["repo_source_id"], "detail_level": "full", "include_impact": True},
        tool_ctx,
    )
    report = diff_res.payload
    # Layer 1: Files
    statuses = {(f["path"], f["change_type"]): f for f in report["file_diffs"]}
    assert ("app/audit.py", "added") in statuses
    assert ("app/auth.py", "modified") in statuses
    assert ("app/service.py", "modified") in statuses
    assert ("app/compat.py", "renamed") in statuses
    assert statuses[("app/compat.py", "renamed")]["previous_path"] == "app/legacy.py"

    # Layer 2: Unified text hunks
    assert any(
        h["path"] == "app/auth.py" and any(ln.startswith("+") for ln in h["lines"])
        for h in report["text_hunks"]
    )

    # Layer 3: Python AST structural diff
    struct_by_sym = {(c["symbol_name"], c["change_type"]): c for c in report["code_changes"]}
    assert ("verify_token", "modified") in struct_by_sym
    assert "strict" in (struct_by_sym[("verify_token", "modified")]["new_signature"] or "")
    assert ("legacy_check", "deleted") in struct_by_sym
    assert ("validate_signature", "added") in struct_by_sym
    assert ("record_audit", "added") in struct_by_sym

    # Layer 4: Call-graph relation diff
    call_keys = {(c["caller"], c["callee"], c["change_type"]) for c in report["call_changes"]}
    assert any(
        caller.endswith("verify_token") and callee.endswith("record_audit") and kind == "added"
        for caller, callee, kind in call_keys
    )
    assert any(
        caller.endswith("verify_token") and callee.endswith("legacy_check") and kind == "deleted"
        for caller, callee, kind in call_keys
    )

    # Layer 5: Semantic summary grounded in dual-version evidence
    sem = report["semantic_summary"]
    assert sem["llm_generated"] is True
    assert "strict JWT signature" in sem["narrative"]
    assert report["evidence_ids"]
    assert diff_res.evidence_ids
    assert diff_res.historical_evidence_ids

    # Deterministic fallback when llm_summarizer is None
    snap_v1 = await ws["reader"].load_revision_snapshot(
        ws["context"], source_id=ws["repo_source_id"], revision_id=ws["rev1_id"]
    )
    snap_v2 = await ws["reader"].load_revision_snapshot(
        ws["context"], source_id=ws["repo_source_id"], revision_id=ws["rev2_id"]
    )
    det_report, _, _ = await compute_version_diff(snap_v1, snap_v2, llm_summarizer=None)
    assert det_report.semantic_summary.llm_generated is False
    assert det_report.semantic_summary.compatibility_risks


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b12_scenarios_d_and_e_call_graph_and_version_impact(tmp_path: Path) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-b12")

    # Scenario D: Complex code analysis (both directions across files, depth=2)
    cg_v2 = await registry.execute(
        "trace_call_graph",
        {
            "symbol": "verify_token",
            "source_id": ws["repo_source_id"],
            "direction": "both",
            "max_depth": 2,
        },
        tool_ctx,
    )
    payload_v2 = cg_v2.payload
    caller_names = {e["caller"] for e in payload_v2["callers"]}
    callee_names = {e["callee"] for e in payload_v2["callees"]}
    assert any("handle_request" in name for name in caller_names)
    assert any("dispatch" in name for name in caller_names)  # 2-hop upstream caller!
    assert any("record_audit" in name for name in callee_names)
    assert any("validate_signature" in name for name in callee_names)
    assert "app/service.py" in payload_v2["affected_modules"]
    assert cg_v2.evidence_ids

    # Historical revision v1 call graph shows legacy_check instead of record_audit
    cg_v1 = await registry.execute(
        "trace_call_graph",
        {
            "symbol": "verify_token",
            "source_id": ws["repo_source_id"],
            "revision_id": ws["rev1_id"],
            "direction": "callees",
            "max_depth": 1,
        },
        tool_ctx,
    )
    v1_callees = {e["callee"] for e in cg_v1.payload["callees"]}
    assert any("legacy_check" in name for name in v1_callees)
    assert not any("record_audit" in name for name in v1_callees)
    assert cg_v1.historical_evidence_ids

    # Scenario E: Cross-version impact analysis
    snap_v1 = await ws["reader"].load_revision_snapshot(
        ws["context"], source_id=ws["repo_source_id"], revision_id=ws["rev1_id"]
    )
    snap_v2 = await ws["reader"].load_revision_snapshot(
        ws["context"], source_id=ws["repo_source_id"], revision_id=ws["rev2_id"]
    )
    diff_report, _, _ = await compute_version_diff(snap_v1, snap_v2)
    impact, _, _ = analyze_version_impact(diff_report=diff_report, to_snap=snap_v2)
    assert "verify_token" in impact.changed_symbols
    assert any("handle_request" in c.caller for c in impact.direct_callers)
    assert "app/service.py" in impact.affected_modules
    assert impact.added_dependencies
    assert impact.removed_dependencies
    assert impact.summary


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b13_scenario_f_autonomous_multi_tool_agent_collaboration(tmp_path: Path) -> None:
    """Scenario F: Agent orchestrates discovery, revisions, diff, call graph, and read_context."""
    ws = await _build_full_evolution_workspace(tmp_path)
    active_evidence: dict[str, Evidence] = {
        ev.id: ev for bundle in ws["bundles_v2"] for ev in bundle.evidences
    }
    active_chunks: dict[str, Chunk] = {
        ch.id: ch for bundle in ws["bundles_v2"] for ch in bundle.chunks
    }

    class _FakeStore:
        async def resolve_context(self, corpus_id: str, request_id: str) -> QueryContext:
            del corpus_id, request_id
            return ws["context"]

        async def get_evidence(
            self, evidence_ids: list[str], context: QueryContext
        ) -> list[Evidence]:
            del context
            return [active_evidence[eid] for eid in evidence_ids if eid in active_evidence]

        async def get_chunks(self, chunk_ids: list[str], context: QueryContext) -> list[Chunk]:
            del context
            return [active_chunks[cid] for cid in chunk_ids if cid in active_chunks]

        async def validate_citations(
            self, evidence_ids: list[str], context: QueryContext
        ) -> CitationCheck:
            del context
            valid = [eid for eid in evidence_ids if eid in active_evidence]
            return CitationCheck(valid_ids=valid, invalid=[])

    class _EmptyRetriever:
        async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
            return RetrievalResult(
                context=query.context,
                channel=IndexChannel.bm25,
                hits=[],
                paths=[],
            )

    def _tc_result(
        *,
        tool_calls: list[ToolCall] | None = None,
        parsed_json: dict[str, Any] | None = None,
        input_tokens: int = 80,
        output_tokens: int = 25,
        model: str = "mock-fc-13tools",
    ) -> ToolChatResult:
        tcs = tool_calls or []
        content = json.dumps(parsed_json, ensure_ascii=False) if parsed_json is not None else None
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tcs:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw},
                }
                for tc in tcs
            ]
        return ToolChatResult(
            tool_calls=tcs,
            content=content,
            parsed_json=parsed_json,
            assistant_message=assistant_msg,
            finish_reason="tool_calls" if tcs else "stop",
            usage=ModelTokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                count_kind=CountKind.exact,
            ),
            provider_request_id="req-mock",
            model=model,
            revision="v1",
        )

    class _ScenarioFProvider:
        def __init__(self) -> None:
            self.turn = 0
            self.seen_tool_names: list[str] = []

        async def generate(self, request: LLMRequest) -> LLMResult:
            del request
            raise AssertionError("Native tool calling should use generate_tool_turn")

        async def generate_tool_turn(self, request: ToolChatRequest) -> ToolChatResult:
            self.turn += 1
            if self.turn == 1:
                self.seen_tool_names = [t.name for t in request.tools]
                return _tc_result(
                    tool_calls=[
                        ToolCall(id="call_1", name="list_sources", arguments={}, arguments_raw="{}")
                    ],
                )
            if self.turn == 2:
                args2 = {"source_id": ws["repo_source_id"]}
                return _tc_result(
                    tool_calls=[
                        ToolCall(
                            id="call_2",
                            name="list_source_revisions",
                            arguments=args2,
                            arguments_raw=json.dumps(args2),
                        )
                    ],
                )
            if self.turn == 3:
                args3a = {
                    "source_id": ws["repo_source_id"],
                    "from_revision_id": ws["rev1_id"],
                    "to_revision_id": ws["rev2_id"],
                }
                args3b = {
                    "symbol": "verify_token",
                    "source_id": ws["repo_source_id"],
                    "direction": "both",
                    "max_depth": 2,
                }
                return _tc_result(
                    tool_calls=[
                        ToolCall(
                            id="call_3a",
                            name="diff_versions",
                            arguments=args3a,
                            arguments_raw=json.dumps(args3a),
                        ),
                        ToolCall(
                            id="call_3b",
                            name="trace_call_graph",
                            arguments=args3b,
                            arguments_raw=json.dumps(args3b),
                        ),
                    ],
                )
            if self.turn == 4:
                args4 = {
                    "mode": "range",
                    "source_id": ws["repo_source_id"],
                    "path": "app/auth.py",
                    "line_start": 10,
                    "line_end": 22,
                }
                return _tc_result(
                    tool_calls=[
                        ToolCall(
                            id="call_4",
                            name="read_context",
                            arguments=args4,
                            arguments_raw=json.dumps(args4),
                        )
                    ],
                )

            diff_msg = next(m for m in request.messages if m.get("tool_call_id") == "call_3a")
            diff_payload = json.loads(str(diff_msg["content"]))
            ev_ids = diff_payload["evidence_ids"][:2]
            assert len(ev_ids) >= 2
            final_json = {
                "status": "answered",
                "claims": [
                    {
                        "text": (
                            "verify_token now defaults to strict=True and emits audit logs "
                            "via record_audit."
                        ),
                        "evidence_ids": [ev_ids[0]],
                        "relation_ids": [],
                    },
                    {
                        "text": (
                            "handle_request in app/service.py calls verify_token and is "
                            "impacted by the signature update."
                        ),
                        "evidence_ids": [ev_ids[1]],
                        "relation_ids": [],
                    },
                ],
                "unanswered": [],
            }
            return _tc_result(parsed_json=final_json, input_tokens=300, output_tokens=110)

    provider = _ScenarioFProvider()
    base_retrievers = {
        "bm25": _EmptyRetriever(),
        "dense": _EmptyRetriever(),
        "symbol": _EmptyRetriever(),
        "entity": _EmptyRetriever(),
    }
    retrievers = {
        **base_retrievers,
        "graph": _EmptyRetriever(),
        "hybrid": HybridRetriever(base_retrievers),  # type: ignore[arg-type]
    }
    agent = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: provider,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    query = Query(
        id=deterministic_id("query", {"name": "scenario-f"}),
        text="分析这个仓库最近两个版本的主要架构变化，以及可能影响的模块。",
        context=ws["context"],
        subquestions=[
            SubQuestion(
                id=deterministic_id("sq", {"name": "scenario-f-1"}),
                text="分析架构变化与影响模块",
            )
        ],
    )
    budget = Budget(
        deadline_utc=datetime.now(UTC) + timedelta(minutes=2),
        max_steps=8,
        max_tool_calls=10,
        max_llm_calls=8,
        max_total_tokens=20_000,
    )
    answer = await agent.investigate(
        InvestigationRequest(
            query=query,
            context=ws["context"],
            budget=budget,
            policy=PolicyKind.llm,
            language=Language.zh,
        )
    )

    # All 13 tools registered!
    assert len(provider.seen_tool_names) == 13
    assert set(provider.seen_tool_names) == {
        "bm25",
        "dense",
        "symbol",
        "entity",
        "graph",
        "hybrid",
        "list_sources",
        "get_document_outline",
        "read_context",
        "grep_text",
        "list_source_revisions",
        "diff_versions",
        "trace_call_graph",
    }
    assert answer.status is AnswerStatus.answered
    assert len(answer.claims) == 2
    assert all(c.evidence_ids for c in answer.claims)

    trace = agent.get_trace(answer.investigation_id)
    executed_tools = [step["tool_call"]["name"] for step in trace if step.get("tool_call")]
    assert executed_tools == [
        "list_sources",
        "list_source_revisions",
        "diff_versions",
        "trace_call_graph",
        "read_context",
    ]
    assert answer.usage.tool_calls == 5

    # Catalog-only question ("当前知识库有哪些资料？") succeeds cleanly via list_sources.
    class _CatalogOnlyProvider:
        def __init__(self) -> None:
            self.turn = 0

        async def generate(self, request: LLMRequest) -> LLMResult:
            del request
            raise AssertionError("unexpected")

        async def generate_tool_turn(self, request: ToolChatRequest) -> ToolChatResult:
            del request
            self.turn += 1
            if self.turn == 1:
                return _tc_result(
                    tool_calls=[
                        ToolCall(id="c1", name="list_sources", arguments={}, arguments_raw="{}")
                    ],
                    model="mock-catalog",
                )
            return _tc_result(
                parsed_json={
                    "status": "answered",
                    "claims": [
                        {
                            "text": (
                                "weaver-demo 是已索引的 GitHub Python 仓库，"
                                "包含 2 个历史版本。"
                            ),
                            "evidence_ids": [],
                            "relation_ids": [],
                        }
                    ],
                    "unanswered": [],
                },
                model="mock-catalog",
            )

    cat_agent = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: _CatalogOnlyProvider(),  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    cat_answer = await cat_agent.investigate(
        InvestigationRequest(
            query=Query(
                id=deterministic_id("query", {"name": "catalog"}),
                text="当前知识库有哪些资料？",
                context=ws["context"],
                subquestions=[
                    SubQuestion(
                        id=deterministic_id("sq", {"name": "catalog-1"}),
                        text="列出知识库资料",
                    )
                ],
            ),
            context=ws["context"],
            budget=budget,
            policy=PolicyKind.llm,
            language=Language.zh,
        )
    )
    assert cat_answer.status is AnswerStatus.answered
    assert any("weaver-demo" in c.text for c in cat_answer.claims)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_b14_fastapi_routes_cli_and_ui_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])

    class _EvolutionFakeProduct:
        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def list_sources(
            self,
            *,
            corpus_id: str | None = None,
            kind: str | None = None,
            status: str | None = None,
            origin_type: str | None = None,
        ) -> list[SourceView]:
            del corpus_id
            items, _, _ = await ws["reader"].list_sources(
                ws["context"], kind=kind, status=status, origin_type=origin_type
            )
            return [
                SourceView(
                    id=s.source_id,
                    corpus_id=s.corpus_id,
                    kind=SourceKind(s.kind),
                    display_name=s.display_name,
                    indexed=s.index_status == "indexed",
                    origin_type=s.origin_type,
                    revision_count=s.revision_count,
                    latest_revision_id=s.latest_revision_id,
                    latest_commit_sha=s.latest_commit_sha,
                )
                for s in items
            ]

        async def register_github_source(self, body: Any) -> dict[str, Any]:
            return {
                "source": {
                    "id": ws["repo_source_id"],
                    "corpus_id": ws["corpus_id"],
                    "kind": body.kind.value,
                    "display_name": body.display_name or "weaver-demo",
                    "origin_type": "github",
                },
                "sync": {"commit_sha": ws["sync_v2"].commit_sha, "changed": True},
                "job": JobView(job_id="job-gh-1", operation="ingestion", state="queued").model_dump(
                    mode="json"
                ),
            }

        async def refresh_source(self, source_id: str, body: Any) -> dict[str, Any]:
            del body
            return {
                "source_id": source_id,
                "changed": True,
                "previous_commit_sha": ws["sync_v1"].commit_sha,
                "commit_sha": ws["sync_v2"].commit_sha,
                "job": JobView(job_id="job-gh-2", operation="ingestion", state="queued").model_dump(
                    mode="json"
                ),
            }

        async def list_source_revisions(self, source_id: str, **kwargs: Any) -> dict[str, Any]:
            args = {
                "source_id": source_id,
                **{k: v for k, v in kwargs.items() if v is not None and k != "corpus_id"},
            }
            res = await registry.execute(
                "list_source_revisions",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

        async def diff_source_versions(self, source_id: str, body: Any) -> dict[str, Any]:
            args: dict[str, Any] = {
                "source_id": source_id,
                "detail_level": body.detail_level,
                "include_impact": body.include_impact,
            }
            if body.from_revision_id:
                args["from_revision_id"] = body.from_revision_id
            if body.to_revision_id:
                args["to_revision_id"] = body.to_revision_id
            if body.path:
                args["path"] = body.path
            res = await registry.execute(
                "diff_versions",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

        async def get_outline(self, **kwargs: Any) -> dict[str, Any]:
            args = {
                k: v
                for k, v in kwargs.items()
                if v is not None and k not in {"corpus_id", "generation_id", "source_ids"}
            }
            res = await registry.execute(
                "get_document_outline",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

        async def read_context(self, body: Any) -> dict[str, Any]:
            args = {
                k: getattr(body, k)
                for k in (
                    "mode",
                    "evidence_id",
                    "source_id",
                    "path",
                    "revision_id",
                    "line_start",
                    "line_end",
                    "page_start",
                    "page_end",
                    "window",
                    "max_chars",
                )
                if getattr(body, k) is not None
            }
            res = await registry.execute(
                "read_context",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

        async def grep_text(self, body: Any) -> dict[str, Any]:
            args = {
                k: getattr(body, k)
                for k in (
                    "pattern",
                    "regex",
                    "case_sensitive",
                    "source_id",
                    "path_glob",
                    "revision_id",
                    "context_lines",
                    "max_matches",
                )
                if getattr(body, k) is not None
            }
            res = await registry.execute(
                "grep_text",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

        async def trace_call_graph(self, **kwargs: Any) -> dict[str, Any]:
            args = {
                k: v
                for k, v in kwargs.items()
                if v is not None and k not in {"corpus_id", "generation_id", "source_ids"}
            }
            res = await registry.execute(
                "trace_call_graph",
                args,
                ToolExecutionContext(query_context=ws["context"], request_id="api"),
            )
            return res.payload

    product = _EvolutionFakeProduct()
    app = create_app(product=product)  # type: ignore[arg-type]

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        r_src = await client.get("/v1/sources", params={"origin_type": "github"})
        assert r_src.status_code == 200
        assert len(r_src.json()) == 1

        r_gh = await client.post(
            "/v1/sources/github",
            json={"repo_url": "https://github.com/octocat/weaver-demo"},
        )
        assert r_gh.status_code == 201
        assert r_gh.json()["sync"]["changed"] is True

        r_ref = await client.post(
            f"/v1/sources/{ws['repo_source_id']}/refresh",
            json={"idempotency_key": "ref-key-1"},
        )
        assert r_ref.status_code == 202
        assert r_ref.json()["changed"] is True

        r_revs = await client.get(f"/v1/sources/{ws['repo_source_id']}/revisions")
        assert r_revs.status_code == 200
        assert r_revs.json()["total_revisions"] == 2

        r_diff = await client.post(
            f"/v1/sources/{ws['repo_source_id']}/diff",
            json={"from_revision_id": ws["rev1_id"], "to_revision_id": ws["rev2_id"]},
        )
        assert r_diff.status_code == 200
        assert r_diff.json()["file_diffs"]

        r_out = await client.get("/v1/outline", params={"source_id": ws["repo_source_id"]})
        assert r_out.status_code == 200
        assert r_out.json()["documents"]

        r_ctx = await client.post(
            "/v1/context/read",
            json={
                "mode": "range",
                "source_id": ws["repo_source_id"],
                "path": "app/auth.py",
                "line_start": 1,
                "line_end": 12,
            },
        )
        assert r_ctx.status_code == 200
        assert r_ctx.json()["passages"]

        r_grep = await client.post("/v1/grep", json={"pattern": "HTTP_422"})
        assert r_grep.status_code == 200
        assert r_grep.json()["total_matches"] >= 2

        r_cg = await client.get(
            "/v1/call-graph",
            params={
                "symbol": "verify_token",
                "source_id": ws["repo_source_id"],
                "direction": "both",
            },
        )
        assert r_cg.status_code == 200
        assert r_cg.json()["callers"]
        assert r_cg.json()["callees"]

    # Verify CLI subcommands parse & dispatch cleanly through cli.main with mocked HTTP _call.
    def _fake_cli_call(method: str, path: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={"ok": True, "method": method, "path": path, "kwargs_keys": sorted(kwargs.keys())},
            request=httpx.Request(method, f"http://127.0.0.1:8000{path}"),
        )

    monkeypatch.setattr(cli, "_call", _fake_cli_call)
    parser = cli.build_parser()
    for argv in (
        ["github-add", "https://github.com/octocat/weaver-demo"],
        ["source-refresh", ws["repo_source_id"]],
        ["revisions", ws["repo_source_id"]],
        ["diff", ws["repo_source_id"], "--from-rev", ws["rev1_id"], "--to-rev", ws["rev2_id"]],
        ["outline", "--source-id", ws["repo_source_id"]],
        [
            "read-context",
            "--mode",
            "range",
            "--source-id",
            ws["repo_source_id"],
            "--path",
            "app/auth.py",
            "--line-start",
            "1",
            "--line-end",
            "10",
        ],
        ["grep", "HTTP_422"],
        ["call-graph", "verify_token", "--source-id", ws["repo_source_id"]],
    ):
        parsed_args = parser.parse_args(argv)
        rc = parsed_args.handler(parsed_args)
        assert rc == 0
        out = capsys.readouterr().out.strip()
        assert json.loads(out)["ok"] is True

    # Verify KwApiClient exposes all new UI helper methods cleanly.
    ui_client = KwApiClient("http://127.0.0.1:8000")
    for method_name in (
        "register_github_source",
        "refresh_source",
        "list_revisions",
        "diff_versions",
        "get_outline",
        "read_context",
        "grep_text",
        "trace_call_graph",
    ):
        assert callable(getattr(ui_client, method_name))


@pytest.mark.unit
def test_github_url_and_sync_edge_cases(tmp_path: Path) -> None:
    """Audit edge cases: release tag URLs, dot-traversal, file:///, moved tags, broken mirror."""
    import base64

    from knowledge_weaver.evolution.github_source import _run_git as sync_run_git

    parsed_tag = parse_github_url("https://github.com/octocat/hello-world/releases/tag/v1.2.3")
    assert parsed_tag.ref_kind == "tag"
    assert parsed_tag.ref_name == "v1.2.3"

    for bad_url in (
        "https://github.com/../hello-world",
        "https://github.com/octocat/..",
        "https://github.com/./repo",
    ):
        with pytest.raises(KnowledgeWeaverError) as err:
            parse_github_url(bad_url)
        assert err.value.code is ErrorCode.INVALID_INPUT

    git_info = _create_two_version_git_remote(tmp_path)
    remote_uri = git_info["remote_dir"].as_uri()
    parsed_uri = parse_github_url(remote_uri, allow_local_git_url=True)
    assert Path(parsed_uri.clone_url).resolve() == git_info["remote_dir"].resolve()

    syncer = GitHubRepoSyncer(tmp_path / "mirrors")
    res1 = syncer.sync(source_id="src-edge-1", parsed=parsed_uri)
    assert res1.commit_sha == git_info["v1_sha"]

    # Missing ref_name for tag/commit must fail with INVALID_INPUT.
    for kind_val in ("tag", "commit"):
        bad_ref = parse_github_url(
            remote_uri,
            ref_kind=kind_val,  # type: ignore[arg-type]
            ref_name=None,
            allow_local_git_url=True,
        )
        with pytest.raises(KnowledgeWeaverError) as err_kind:
            syncer.sync(source_id="src-edge-1", parsed=bad_ref)
        assert err_kind.value.code is ErrorCode.INVALID_INPUT

    # Force-moved tag on remote refreshes cleanly without clobber error.
    v2_sha = _push_v2_commit(git_info["work_dir"])
    _run_git(["tag", "-f", "v1.0.0", "HEAD"], cwd=git_info["work_dir"])
    _run_git(["push", "-f", "origin", "refs/tags/v1.0.0"], cwd=git_info["work_dir"])
    moved_tag_parsed = parse_github_url(
        remote_uri,
        ref_kind="tag",
        ref_name="v1.0.0",
        allow_local_git_url=True,
    )
    res_moved = syncer.sync(source_id="src-edge-1", parsed=moved_tag_parsed)
    assert res_moved.commit_sha == v2_sha

    # Corrupt/partial mirror directory (missing HEAD) automatically recovers via re-clone.
    mirror_head = res_moved.repo_mirror_dir / "HEAD"
    mirror_head.unlink()
    res_recovered = syncer.sync(source_id="src-edge-1", parsed=parsed_uri)
    assert res_recovered.commit_sha == v2_sha
    assert (res_recovered.repo_mirror_dir / "HEAD").is_file()

    # Both raw and base64-encoded tokens are scrubbed from error messages.
    raw_secret = "ghp_SUPERSECRET_B64_CHECK_98765"
    b64_secret = base64.b64encode(f"x-access-token:{raw_secret}".encode()).decode("ascii")
    with pytest.raises(KnowledgeWeaverError) as err_tok:
        sync_run_git(
            ["rev-parse", "--verify", f"refs/heads/{b64_secret}"],
            cwd=res_recovered.repo_mirror_dir,
            token=raw_secret,
        )
    assert raw_secret not in str(err_tok.value)
    assert b64_secret not in str(err_tok.value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_diff_engine_and_call_graph_cross_module_edge_cases() -> None:
    """Audit edge cases: relative imports, ambiguous calls, empty files, hunks, resilient LLM."""
    from knowledge_weaver.evolution.call_graph import trace_symbol_call_graph
    from knowledge_weaver.evolution.diff_engine import analyze_python_file
    from knowledge_weaver.models import PythonLocator

    # 1. Relative imports resolve to package-qualified targets (never "..auth").
    rel_analysis = analyze_python_file(
        "app/sub/service.py",
        "from . import helper\n"
        "from ..auth import verify_token\n\n"
        "class Runner:\n"
        "    timeout: int = 10\n"
        "    def run(self, tok: str) -> bool:\n"
        "        helper.ping()\n"
        "        return verify_token(tok)\n",
    )
    assert rel_analysis is not None
    assert "app.sub.helper" in rel_analysis.imports
    assert "app.auth.verify_token" in rel_analysis.imports
    assert "Runner.timeout" in rel_analysis.symbols
    assert ("Runner.run", "app.auth.verify_token") in rel_analysis.calls
    assert ("Runner.run", "app.sub.helper.ping") in rel_analysis.calls

    # 2. Ambiguous short symbol names resolve to local/imported module, not last-write-wins.
    def _py_bundle(src_id: str, path: str, text: str, *, is_hist: bool = False) -> DocumentBundle:
        doc_id = deterministic_id("doc", {"s": src_id, "p": path, "h": sha256_text(text)})
        lines = text.splitlines()
        loc = PythonLocator(path=path, line_start=1, line_end=max(1, len(lines)))
        chunks_list: list[Chunk] = []
        evs: list[Evidence] = []
        if text:
            chunk = Chunk(
                id=deterministic_id("chk", {"d": doc_id, "i": 0}),
                document_id=doc_id,
                text=text,
                text_hash=sha256_text(text),
                is_leaf=True,
                structure_type="code",
                chunker_fingerprint="edge-v1",
                spans=[
                    ChunkSpan(
                        document_start=0,
                        document_end=len(text),
                        chunk_start=0,
                        chunk_end=len(text),
                        locator=loc,
                    )
                ],
            )
            chunks_list.append(chunk)
            prov = provenance_id(ProvenanceMethod.PARSER_EXCERPT.value, "edge", src_id, doc_id)
            if text.strip():
                q = text.strip()
                qs = text.index(q)
                evs.append(
                    Evidence(
                        id=evidence_id(chunk.id, qs, qs + len(q), q, prov),
                        chunk_id=chunk.id,
                        start=qs,
                        end=qs + len(q),
                        locator=loc,
                        quote=q,
                        provenance_id=prov,
                    )
                )
        return DocumentBundle(
            source_id=src_id,
            source_name="edge-repo",
            source_kind=SourceKind.python_repo.value,
            document=Document(
                id=doc_id,
                source_id=src_id,
                relative_path=path,
                raw_hash=sha256_text(text),
                parser_fingerprint="edge-v1",
                normalized_text=text,
                blocks=[],
            ),
            chunks=chunks_list,
            evidences=evs,
            is_historical=is_hist,
        )

    src_id = deterministic_id("src", {"edge": "cg"})
    b_a = _py_bundle(
        src_id,
        "pkg/mod_a.py",
        "def run() -> int:\n    return 1\n\ndef caller_a() -> int:\n    return run()\n",
    )
    b_b = _py_bundle(
        src_id,
        "pkg/mod_b.py",
        "def run() -> int:\n    return 2\n\ndef caller_b() -> int:\n    return run()\n",
    )
    b_c = _py_bundle(
        src_id,
        "pkg/mod_c.py",
        "from .mod_a import run\n\ndef caller_c() -> int:\n    return run()\n",
    )
    ev_map = {e.id: e for b in (b_a, b_b, b_c) for e in b.evidences}
    cg_a, _, _ = trace_symbol_call_graph(
        symbol="pkg.mod_a.run",
        bundles=[b_a, b_b, b_c],
        entities=[],
        relations=[],
        ev_map=ev_map,
        direction="callers",
        max_depth=1,
    )
    callers_a = {edge.caller for edge in cg_a.callers}
    assert "pkg.mod_a.caller_a" in callers_a
    assert "pkg.mod_c.caller_c" in callers_a
    assert "pkg.mod_b.caller_b" not in callers_a

    # 3. Empty files not falsely paired as renames; all hunk evidences kept; LLM errors fall back.
    now = datetime.now(UTC)
    v1_rev = SourceRevisionRecord(
        revision_id="rev-e1",
        source_id=src_id,
        manifest_hash="1" * 64,
        imported_at=now - timedelta(minutes=5),
    )
    v2_rev = SourceRevisionRecord(
        revision_id="rev-e2",
        source_id=src_id,
        manifest_hash="2" * 64,
        imported_at=now,
    )
    old_snap = RevisionSnapshotData(
        revision=v1_rev,
        source_name="edge-repo",
        source_kind=SourceKind.python_repo.value,
        documents=[
            _py_bundle(src_id, "pkg_old/__init__.py", "", is_hist=True),
            _py_bundle(
                src_id,
                "pkg/worker.py",
                "def old_target() -> None:\n    pass\n\ndef entry() -> None:\n    old_target()\n",
                is_hist=True,
            ),
        ],
        is_historical=True,
    )
    new_snap = RevisionSnapshotData(
        revision=v2_rev,
        source_name="edge-repo",
        source_kind=SourceKind.python_repo.value,
        documents=[
            _py_bundle(src_id, "pkg_new/__init__.py", "", is_hist=False),
            _py_bundle(
                src_id,
                "pkg/added.py",
                "def brand_new(x: int) -> int:\n    return x + 1\n",
                is_hist=False,
            ),
            _py_bundle(
                src_id,
                "pkg/worker.py",
                "def new_target() -> None:\n    pass\n\ndef entry() -> None:\n    new_target()\n",
                is_hist=False,
            ),
        ],
        is_historical=False,
    )

    async def _failing_summarizer(_sys: str, _prompt: str) -> str | None:
        raise RuntimeError("transient provider fault")

    report, evs, _hist = await compute_version_diff(
        old_snap,
        new_snap,
        detail_level="full",
        llm_summarizer=_failing_summarizer,
    )
    assert report.files_renamed == 0
    assert report.files_added == 2
    assert report.files_deleted == 1
    assert report.semantic_summary.llm_generated is False
    assert report.semantic_summary.narrative

    collected_ids = {ev.id for ev in evs}
    for hunk in report.text_hunks:
        if hunk.from_evidence_id:
            assert hunk.from_evidence_id in collected_ids
        if hunk.to_evidence_id:
            assert hunk.to_evidence_id in collected_ids

    # Impact analysis captures target_changed in added & removed dependencies.
    impact, _, _ = analyze_version_impact(diff_report=report, to_snap=new_snap)
    assert any("new_target" in dep for dep in impact.added_dependencies)
    assert any("old_target" in dep for dep in impact.removed_dependencies)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_discovery_outline_read_grep_and_evolution_tool_edge_cases(tmp_path: Path) -> None:
    """Audit edge cases: Markdown in python_repo, swapped range, no synthetic IDs, revisions."""
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(
        query_context=ws["context"], request_id=ws["context"].request_id
    )

    # 1. Markdown README inside python_repo gets real Markdown heading entries (no ast failure).
    md_bundle_in_py_repo = DocumentBundle(
        source_id=ws["repo_source_id"],
        source_name="weaver-demo",
        source_kind=SourceKind.python_repo.value,
        document=Document(
            id=deterministic_id("doc", {"s": ws["repo_source_id"], "p": "README.md"}),
            source_id=ws["repo_source_id"],
            relative_path="README.md",
            raw_hash=sha256_text("# Weaver Demo\n\n## Architecture\nBody\n"),
            parser_fingerprint="md-v1",
            normalized_text="# Weaver Demo\n\n## Architecture\nBody\n",
            blocks=[],
        ),
        chunks=[],
        evidences=[],
    )
    mixed_reader = InMemoryWorkspaceReader(
        corpus_id=ws["corpus_id"],
        active_generation_id=ws["gen_v2_id"],
        sources=ws["reader"].sources,
        documents=[md_bundle_in_py_repo],
    )
    md_in_repo = await build_default_extended_tools(mixed_reader).execute(
        "get_document_outline",
        {"source_id": ws["repo_source_id"], "path": "README.md"},
        tool_ctx,
    )
    assert md_in_repo.payload["documents"]
    readme_titles = [e["title"] for e in md_in_repo.payload["documents"][0]["entries"]]
    assert "Weaver Demo" in readme_titles
    assert "Architecture" in readme_titles

    # 2. Swapped line_start > line_end normalizes cleanly.
    swapped_read = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["repo_source_id"],
            "path": "app/auth.py",
            "line_start": 20,
            "line_end": 12,
        },
        tool_ctx,
    )
    assert swapped_read.payload["passages"]
    assert swapped_read.payload["passages"][0]["locator"]["line_start"] == 12
    assert swapped_read.payload["passages"][0]["locator"]["line_end"] == 20

    # 3. Mismatched evidence_id + source_id fails closed.
    auth_bundle = next(b for b in ws["bundles_v2"] if b.document.relative_path == "app/auth.py")
    with pytest.raises(KnowledgeWeaverError) as err_mismatch:
        await registry.execute(
            "read_context",
            {
                "mode": "surrounding",
                "evidence_id": auth_bundle.evidences[0].id,
                "source_id": ws["pdf_source_id"],
            },
            tool_ctx,
        )
    assert err_mismatch.value.code is ErrorCode.MISSING_REFERENCE

    # 4. read_context(mode='range') never fabricates unpersisted synthetic evidence IDs.
    empty_ev_bundle = DocumentBundle(
        source_id=ws["repo_source_id"],
        source_name="weaver-demo",
        source_kind=SourceKind.python_repo.value,
        document=auth_bundle.document,
        chunks=auth_bundle.chunks,
        evidences=[],
    )
    no_ev_reader = InMemoryWorkspaceReader(
        corpus_id=ws["corpus_id"],
        active_generation_id=ws["gen_v2_id"],
        sources=ws["reader"].sources,
        documents=[empty_ev_bundle],
    )
    no_ev_reg = build_default_extended_tools(no_ev_reader)
    no_ev_res = await no_ev_reg.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["repo_source_id"],
            "path": "app/auth.py",
            "line_start": 1,
            "line_end": 5,
        },
        tool_ctx,
    )
    assert no_ev_res.evidence_ids == []
    assert no_ev_res.payload["passages"][0]["evidence_id"] is None

    # 5. grep_text normalizes Windows backslash path_glob and rejects oversized patterns.
    win_glob = await registry.execute(
        "grep_text",
        {"pattern": "HTTP_422", "path_glob": r"app\*.py"},
        tool_ctx,
    )
    assert win_glob.payload["total_matches"] >= 2
    with pytest.raises(KnowledgeWeaverError) as err_pat:
        await registry.execute("grep_text", {"pattern": "a" * 501}, tool_ctx)
    assert err_pat.value.code is ErrorCode.INVALID_INPUT

    # 6. trace_call_graph with revision_id WITHOUT source_id still loads historical revision!
    cg_hist_no_src = await registry.execute(
        "trace_call_graph",
        {
            "symbol": "verify_token",
            "revision_id": ws["rev1_id"],
            "direction": "callees",
            "max_depth": 1,
        },
        tool_ctx,
    )
    callees_hist = {e["callee"] for e in cg_hist_no_src.payload["callees"]}
    assert any("legacy_check" in name for name in callees_hist)
    assert not any("record_audit" in name for name in callees_hist)
    assert cg_hist_no_src.historical_evidence_ids

    # 7. diff_versions with only to_revision_id resolves parent_revision_id cleanly.
    diff_to_only = await registry.execute(
        "diff_versions",
        {"source_id": ws["repo_source_id"], "to_revision_id": ws["rev2_id"]},
        tool_ctx,
    )
    assert diff_to_only.payload["from_revision_id"] == ws["rev1_id"]
    assert diff_to_only.payload["to_revision_id"] == ws["rev2_id"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_postgres_workspace_reader_and_pipeline_revision_linkage_sqlite(
    tmp_path: Path,
) -> None:
    """Exercise PostgresWorkspaceReader SQLAlchemy queries and PipelineService linkage on SQLite."""
    from contextlib import asynccontextmanager

    from sqlalchemy.dialects.postgresql import JSONB
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.orm import Session

    from knowledge_weaver.models import MarkdownLocator, SourceVersion
    from knowledge_weaver.storage.pipeline import PipelineService
    from knowledge_weaver.storage.schema import (
        ChunkRow,
        CorpusRow,
        DocumentRow,
        EvidenceRow,
        GenerationChunkRow,
        GenerationDocumentRow,
        GenerationEvidenceRow,
        GenerationRow,
        ProvenanceRow,
        SourceRow,
        SourceVersionDocumentRow,
        SourceVersionRow,
    )
    from knowledge_weaver.tools.workspace_reader import PostgresWorkspaceReader

    @compiles(JSONB, "sqlite")
    def _compile_jsonb_sqlite(_type: Any, _compiler: Any, **_kw: Any) -> str:
        return "JSON"

    engine = sa.create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    class _AsyncSessionAdapter:
        def __init__(self, sync_session: Session) -> None:
            self._s = sync_session

        def add(self, obj: Any) -> None:
            self._s.add(obj)

        async def get(self, entity: Any, ident: Any) -> Any:
            return self._s.get(entity, ident)

        async def scalars(self, stmt: Any) -> Any:
            return self._s.scalars(stmt)

        async def execute(self, stmt: Any) -> Any:
            return self._s.execute(stmt)

        async def flush(self) -> None:
            self._s.flush()

        async def commit(self) -> None:
            self._s.commit()

        async def rollback(self) -> None:
            self._s.rollback()

    class _FakeAsyncDatabase:
        @asynccontextmanager
        async def session(self) -> Any:
            with Session(engine, expire_on_commit=False) as sync_sess:
                yield _AsyncSessionAdapter(sync_sess)

    db = _FakeAsyncDatabase()
    pipeline = PipelineService(db, data_dir=tmp_path / "data", allowed_roots=[tmp_path])  # type: ignore[arg-type]
    reader = PostgresWorkspaceReader(db)  # type: ignore[arg-type]

    now = datetime.now(UTC)
    corpus_id = deterministic_id("pg_corpus", "1")
    other_corpus_id = deterministic_id("pg_corpus", "2")
    gen1_id = deterministic_id("pg_gen", "1")
    gen2_id = deterministic_id("pg_gen", "2")
    src_id = deterministic_id("pg_src", "1")
    deleted_src_id = deterministic_id("pg_src", "del")

    sv1_id = deterministic_id("pg_sv", "1")
    sv2_id = deterministic_id("pg_sv", "2")
    sv3_id = deterministic_id("pg_sv", "3")
    doc1_id = deterministic_id("pg_doc", "1")
    doc2_id = deterministic_id("pg_doc", "2")
    chunk1_id = deterministic_id("pg_chk", "1")
    chunk2_id = deterministic_id("pg_chk", "2")
    prov1_id = provenance_id(ProvenanceMethod.PARSER_EXCERPT.value, "pg", src_id, doc1_id)
    prov2_id = provenance_id(ProvenanceMethod.PARSER_EXCERPT.value, "pg", src_id, doc2_id)
    loc1 = MarkdownLocator(path="notes.md", line_start=1, line_end=1)
    chunk1 = Chunk(
        id=chunk1_id,
        document_id=doc1_id,
        is_leaf=True,
        text="v1 historical text",
        text_hash=sha256_text("v1 historical text"),
        spans=[
            ChunkSpan(chunk_start=0, chunk_end=18, document_start=0, document_end=18, locator=loc1)
        ],
        structure_type="paragraph",
        chunker_fingerprint="pg-v1",
    )
    chunk2 = Chunk(
        id=chunk2_id,
        document_id=doc2_id,
        is_leaf=True,
        text="v2 current text",
        text_hash=sha256_text("v2 current text"),
        spans=[
            ChunkSpan(chunk_start=0, chunk_end=15, document_start=0, document_end=15, locator=loc1)
        ],
        structure_type="paragraph",
        chunker_fingerprint="pg-v1",
    )
    ev1 = Evidence(
        id=evidence_id(chunk1_id, 0, 18, "v1 historical text", prov1_id),
        chunk_id=chunk1_id,
        start=0,
        end=18,
        quote="v1 historical text",
        locator=loc1,
        provenance_id=prov1_id,
    )
    ev2 = Evidence(
        id=evidence_id(chunk2_id, 0, 15, "v2 current text", prov2_id),
        chunk_id=chunk2_id,
        start=0,
        end=15,
        quote="v2 current text",
        locator=loc1,
        provenance_id=prov2_id,
    )

    async with db.session() as session:
        session.add(CorpusRow(id=corpus_id, active_generation_id=gen2_id, created_at=now))
        session.add(CorpusRow(id=other_corpus_id, active_generation_id=None, created_at=now))
        session.add(
            SourceRow(
                id=src_id,
                corpus_id=corpus_id,
                kind="markdown",
                logical_uri="/repo",
                display_name="Docs Repo",
                created_at=now,
            )
        )
        session.add(
            SourceRow(
                id=deleted_src_id,
                corpus_id=corpus_id,
                kind="markdown",
                logical_uri="/deleted",
                display_name="Deleted Repo",
                created_at=now,
                deleted_at=now,
            )
        )
        session.add(
            GenerationRow(
                id=gen1_id,
                corpus_id=corpus_id,
                state="RETIRED",
                source_version_ids=[sv1_id],
                index_manifest={},
                embedding_fingerprint="none",
                generation_hash="a" * 64,
                created_at=now - timedelta(hours=2),
                published_at=now - timedelta(hours=2),
            )
        )
        session.add(
            GenerationRow(
                id=gen2_id,
                corpus_id=corpus_id,
                state="READY",
                source_version_ids=[sv2_id],
                index_manifest={},
                embedding_fingerprint="none",
                generation_hash="b" * 64,
                created_at=now - timedelta(hours=1),
                published_at=now - timedelta(hours=1),
            )
        )
        for sv_id, mh, rev_sha in (
            (sv1_id, "1" * 64, "aaaa1111"),
            (sv2_id, "2" * 64, "bbbb2222"),
            (sv3_id, "3" * 64, "cccc3333"),
        ):
            session.add(
                SourceVersionRow(
                    id=sv_id,
                    source_id=src_id,
                    manifest_hash=mh,
                    revision=rev_sha,
                    dirty=False,
                    files=[],
                )
            )
        session.add(
            DocumentRow(
                id=doc1_id,
                source_id=src_id,
                relative_path="notes.md",
                raw_hash=sha256_text("v1 historical text"),
                parser_fingerprint="pg-v1",
                normalized_text="v1 historical text",
                blocks=[],
                warnings=[],
            )
        )
        session.add(
            DocumentRow(
                id=doc2_id,
                source_id=src_id,
                relative_path="notes.md",
                raw_hash=sha256_text("v2 current text"),
                parser_fingerprint="pg-v1",
                normalized_text="v2 current text",
                blocks=[],
                warnings=[],
            )
        )
        session.add(SourceVersionDocumentRow(source_version_id=sv1_id, document_id=doc1_id))
        session.add(SourceVersionDocumentRow(source_version_id=sv2_id, document_id=doc2_id))
        session.add(
            ChunkRow(
                id=chunk1_id,
                document_id=doc1_id,
                parent_id=None,
                is_leaf=True,
                text=chunk1.text,
                text_hash=chunk1.text_hash,
                payload=chunk1.model_dump(mode="json"),
            )
        )
        session.add(
            ChunkRow(
                id=chunk2_id,
                document_id=doc2_id,
                parent_id=None,
                is_leaf=True,
                text=chunk2.text,
                text_hash=chunk2.text_hash,
                payload=chunk2.model_dump(mode="json"),
            )
        )
        session.add(
            ProvenanceRow(
                id=prov1_id,
                source_id=src_id,
                document_id=doc1_id,
                method="parser_excerpt",
                payload={},
            )
        )
        session.add(
            ProvenanceRow(
                id=prov2_id,
                source_id=src_id,
                document_id=doc2_id,
                method="parser_excerpt",
                payload={},
            )
        )
        session.add(
            EvidenceRow(
                id=ev1.id,
                chunk_id=chunk1_id,
                provenance_id=prov1_id,
                start=ev1.start,
                end=ev1.end,
                quote=ev1.quote,
                payload=ev1.model_dump(mode="json"),
            )
        )
        session.add(
            EvidenceRow(
                id=ev2.id,
                chunk_id=chunk2_id,
                provenance_id=prov2_id,
                start=ev2.start,
                end=ev2.end,
                quote=ev2.quote,
                payload=ev2.model_dump(mode="json"),
            )
        )
        session.add(GenerationDocumentRow(generation_id=gen1_id, document_id=doc1_id))
        session.add(GenerationDocumentRow(generation_id=gen2_id, document_id=doc2_id))
        session.add(GenerationChunkRow(generation_id=gen1_id, chunk_id=chunk1_id))
        session.add(GenerationChunkRow(generation_id=gen2_id, chunk_id=chunk2_id))
        session.add(GenerationEvidenceRow(generation_id=gen1_id, evidence_id=ev1.id))
        session.add(GenerationEvidenceRow(generation_id=gen2_id, evidence_id=ev2.id))
        await session.flush()

        # Persist revisions via PipelineService; verify secret scrubbing & parent_commit matching.
        rev1 = await pipeline._persist_source_revision(
            session,
            SourceVersion(
                id=sv1_id,
                source_id=src_id,
                manifest_hash="1" * 64,
                revision="aaaa1111",
                dirty=False,
                files=[],
            ),
            revision_metadata={
                "commit_sha": "aaaa1111",
                "github_token": "SECRET_TOK",
                "authorization": "Bearer XYZ",
            },
        )
        # Re-persist rev1 to verify backfill of branch/tag metadata.
        rev1_again = await pipeline._persist_source_revision(
            session,
            SourceVersion(
                id=sv1_id,
                source_id=src_id,
                manifest_hash="1" * 64,
                revision="aaaa1111",
                dirty=False,
                files=[],
            ),
            revision_metadata={"commit_sha": "aaaa1111", "branch": "main", "tag": "v1.0.0"},
        )
        assert rev1_again.id == rev1.id
        assert rev1_again.branch == "main"
        assert rev1_again.tag == "v1.0.0"
        assert "github_token" not in rev1_again.metadata_json
        assert "authorization" not in rev1_again.metadata_json

        # Persist an unrelated branch revision, then rev2 whose parent_commit is aaaa1111 (rev1!).
        rev3_unindexed = await pipeline._persist_source_revision(
            session,
            SourceVersion(
                id=sv3_id,
                source_id=src_id,
                manifest_hash="3" * 64,
                revision="cccc3333",
                dirty=False,
                files=[],
            ),
            revision_metadata={"commit_sha": "cccc3333", "branch": "feature"},
        )
        rev2 = await pipeline._persist_source_revision(
            session,
            SourceVersion(
                id=sv2_id,
                source_id=src_id,
                manifest_hash="2" * 64,
                revision="bbbb2222",
                dirty=False,
                files=[],
            ),
            revision_metadata={
                "commit_sha": "bbbb2222",
                "branch": "main",
                "parent_commit": "aaaa1111",
            },
        )
        assert rev2.parent_revision_id == rev1.id
        # Force rev3_unindexed to have newest imported_at to verify is_current picks gen2's rev2!
        rev3_unindexed.imported_at = now + timedelta(minutes=5)

        await pipeline._link_generation_revisions(session, gen1_id, {sv1_id})
        await pipeline._link_generation_revisions(session, gen2_id, {sv2_id})
        await session.commit()

    ctx = QueryContext(
        corpus_id=corpus_id,
        generation_id=gen2_id,
        request_id=deterministic_id("pg_req", "1"),
        deadline_utc=now + timedelta(minutes=5),
    )

    # 1. list_sources excludes deleted by default, includes deleted when status="deleted".
    active_sources, active_total, _ = await reader.list_sources(ctx)
    assert active_total == 1
    assert active_sources[0].source_id == src_id
    deleted_sources, del_total, _ = await reader.list_sources(ctx, status="deleted")
    assert del_total == 1
    assert deleted_sources[0].source_id == deleted_src_id

    # 2. list_revisions guarantees exactly ONE is_current=True (rev2 linked to active gen2).
    _name, all_revs = await reader.list_revisions(ctx, source_id=src_id)
    current_revs = [r for r in all_revs if r.is_current]
    assert len(current_revs) == 1
    assert current_revs[0].revision_id == rev2.id
    _name, feat_revs = await reader.list_revisions(ctx, source_id=src_id, branch="feature")
    assert len(feat_revs) == 1
    assert feat_revs[0].is_current is False

    # 3. load_documents & load_relations resolve revision_id (and commit prefix) without source_id.
    docs_by_prefix = await reader.load_documents(ctx, revision_id="aaaa")
    assert len(docs_by_prefix) == 1
    assert docs_by_prefix[0].document.normalized_text == "v1 historical text"
    assert docs_by_prefix[0].is_historical is True
    assert docs_by_prefix[0].commit_sha == "aaaa1111"

    _ents, _rels, rel_ev_map, _bmap = await reader.load_relations(ctx, revision_id=rev1.id)
    assert ev1.id in rel_ev_map
    assert ev2.id not in rel_ev_map

    # Cross-corpus revision lookup must fail closed.
    other_ctx = QueryContext(
        corpus_id=other_corpus_id,
        generation_id=gen2_id,
        request_id=deterministic_id("pg_req", "other"),
        deadline_utc=now + timedelta(minutes=5),
    )
    with pytest.raises(KnowledgeWeaverError) as err_cross:
        await reader.load_documents(other_ctx, revision_id=rev1.id)
    assert err_cross.value.code is ErrorCode.MISSING_REFERENCE

    # 4. resolve_evidence_bundle hydrates active and historical evidence with revision metadata.
    resolved_hist = await reader.resolve_evidence_bundle(ctx, ev1.id)
    assert resolved_hist is not None
    hist_bundle, _hist_chunk, hist_ev = resolved_hist
    assert hist_ev.id == ev1.id
    assert hist_bundle.is_historical is True
    assert hist_bundle.revision_id == rev1.id
    assert hist_bundle.commit_sha == "aaaa1111"

    resolved_curr = await reader.resolve_evidence_bundle(ctx, ev2.id)
    assert resolved_curr is not None
    curr_bundle, _curr_chunk, curr_ev = resolved_curr
    assert curr_ev.id == ev2.id
    assert curr_bundle.is_historical is False
    assert curr_bundle.revision_id == rev2.id
    assert curr_bundle.commit_sha == "bbbb2222"

    # Unauthorized corpus gets None from resolve_evidence_bundle.
    assert await reader.resolve_evidence_bundle(other_ctx, ev1.id) is None

    # 5. Soft-deleted sources (deleted_at is not None) must fail closed in PostgresWorkspaceReader.
    del_sv_id = deterministic_id("pg_sv", "del")
    del_doc_id = deterministic_id("pg_doc", "del")
    del_chunk_id = deterministic_id("pg_chk", "del")
    del_prov_id = provenance_id(
        ProvenanceMethod.PARSER_EXCERPT.value, "pg", deleted_src_id, del_doc_id
    )
    del_loc = MarkdownLocator(path="secret_deleted.md", line_start=1, line_end=1)
    del_chunk = Chunk(
        id=del_chunk_id,
        document_id=del_doc_id,
        is_leaf=True,
        text="deleted confidential text",
        text_hash=sha256_text("deleted confidential text"),
        spans=[
            ChunkSpan(
                chunk_start=0, chunk_end=25, document_start=0, document_end=25, locator=del_loc
            )
        ],
        structure_type="paragraph",
        chunker_fingerprint="pg-v1",
    )
    del_ev = Evidence(
        id=evidence_id(del_chunk_id, 0, 25, "deleted confidential text", del_prov_id),
        chunk_id=del_chunk_id,
        start=0,
        end=25,
        quote="deleted confidential text",
        locator=del_loc,
        provenance_id=del_prov_id,
    )
    async with db.session() as session:
        session.add(
            SourceVersionRow(
                id=del_sv_id,
                source_id=deleted_src_id,
                manifest_hash="d" * 64,
                revision="dddd4444",
                dirty=False,
                files=[],
            )
        )
        session.add(
            DocumentRow(
                id=del_doc_id,
                source_id=deleted_src_id,
                relative_path="secret_deleted.md",
                raw_hash=sha256_text("deleted confidential text"),
                parser_fingerprint="pg-v1",
                normalized_text="deleted confidential text",
                blocks=[],
                warnings=[],
            )
        )
        session.add(SourceVersionDocumentRow(source_version_id=del_sv_id, document_id=del_doc_id))
        session.add(
            ChunkRow(
                id=del_chunk_id,
                document_id=del_doc_id,
                parent_id=None,
                is_leaf=True,
                text=del_chunk.text,
                text_hash=del_chunk.text_hash,
                payload=del_chunk.model_dump(mode="json"),
            )
        )
        session.add(
            ProvenanceRow(
                id=del_prov_id,
                source_id=deleted_src_id,
                document_id=del_doc_id,
                method="parser_excerpt",
                payload={},
            )
        )
        session.add(
            EvidenceRow(
                id=del_ev.id,
                chunk_id=del_chunk_id,
                provenance_id=del_prov_id,
                start=del_ev.start,
                end=del_ev.end,
                quote=del_ev.quote,
                payload=del_ev.model_dump(mode="json"),
            )
        )
        # Even if a generation still references the soft-deleted source, reader must fail closed!
        session.add(GenerationDocumentRow(generation_id=gen2_id, document_id=del_doc_id))
        session.add(GenerationChunkRow(generation_id=gen2_id, chunk_id=del_chunk_id))
        session.add(GenerationEvidenceRow(generation_id=gen2_id, evidence_id=del_ev.id))
        await session.flush()
        del_rev = await pipeline._persist_source_revision(
            session,
            SourceVersion(
                id=del_sv_id,
                source_id=deleted_src_id,
                manifest_hash="d" * 64,
                revision="dddd4444",
                dirty=False,
                files=[],
            ),
            revision_metadata={"commit_sha": "dddd4444", "branch": "main"},
        )
        await pipeline._link_generation_revisions(session, gen2_id, {del_sv_id})
        await session.commit()

    # PostgresWorkspaceReader: load_documents, resolve_evidence_bundle, list_revisions,
    # load_revision_snapshot, _resolve_source_id_for_revision
    assert await reader.load_documents(ctx, source_id=deleted_src_id) == []
    assert all(b.source_id != deleted_src_id for b in await reader.load_documents(ctx))
    assert await reader.resolve_evidence_bundle(ctx, del_ev.id) is None
    for call_coro in (
        reader.load_documents(ctx, revision_id=del_rev.id),
        reader.load_documents(ctx, revision_id=del_sv_id),
        reader.load_documents(ctx, revision_id="dddd"),
        reader.list_revisions(ctx, source_id=deleted_src_id),
        reader.load_revision_snapshot(ctx, source_id=deleted_src_id, revision_id=del_rev.id),
        reader.load_relations(ctx, revision_id=del_rev.id),
    ):
        with pytest.raises(KnowledgeWeaverError) as err_del:
            await call_coro
        assert err_del.value.code is ErrorCode.MISSING_REFERENCE

    # 6. InMemoryWorkspaceReader rejects deleted sources fail-closed (list_sources allows deleted).
    del_bundle = DocumentBundle(
        source_id=deleted_src_id,
        source_name="Deleted Repo",
        source_kind="markdown",
        document=Document(
            id=del_doc_id,
            source_id=deleted_src_id,
            relative_path="secret_deleted.md",
            raw_hash=sha256_text("deleted confidential text"),
            parser_fingerprint="pg-v1",
            normalized_text="deleted confidential text",
            blocks=[],
        ),
        chunks=[del_chunk],
        evidences=[del_ev],
        revision_id=del_rev.id,
        commit_sha="dddd4444",
    )
    del_rev_rec = SourceRevisionRecord(
        revision_id=del_rev.id,
        source_id=deleted_src_id,
        commit_sha="dddd4444",
        manifest_hash="d" * 64,
        imported_at=now,
    )
    mem_reader = InMemoryWorkspaceReader(
        corpus_id=corpus_id,
        active_generation_id=gen2_id,
        sources=[
            SourceSummary(
                source_id=deleted_src_id,
                corpus_id=corpus_id,
                display_name="Deleted Repo",
                kind="markdown",
                logical_uri="/deleted",
                index_status="deleted",
            )
        ],
        documents=[del_bundle],
        revisions={deleted_src_id: [del_rev_rec]},
        revision_snapshots={
            (deleted_src_id, del_rev.id): RevisionSnapshotData(
                revision=del_rev_rec,
                source_name="Deleted Repo",
                source_kind="markdown",
                documents=[del_bundle],
            )
        },
    )
    listed_del, listed_del_total, _ = await mem_reader.list_sources(ctx, status="deleted")
    assert listed_del_total == 1 and listed_del[0].source_id == deleted_src_id
    assert await mem_reader.load_documents(ctx, source_id=deleted_src_id) == []
    assert await mem_reader.load_documents(ctx) == []
    assert await mem_reader.resolve_evidence_bundle(ctx, del_ev.id) is None
    for mem_coro in (
        mem_reader.load_documents(ctx, revision_id=del_rev.id),
        mem_reader.load_documents(ctx, revision_id="dddd"),
        mem_reader.list_revisions(ctx, source_id=deleted_src_id),
        mem_reader.load_revision_snapshot(ctx, source_id=deleted_src_id, revision_id=del_rev.id),
        mem_reader.load_relations(ctx, revision_id=del_rev.id),
    ):
        with pytest.raises(KnowledgeWeaverError) as err_mem_del:
            await mem_coro
        assert err_mem_del.value.code is ErrorCode.MISSING_REFERENCE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agent_service_diff_summarizer_wiring_and_dead_legacy_cleanup(tmp_path: Path) -> None:
    """Verify diff_summarizer wiring (explicit & budgeted opt-in) and dead legacy removal."""
    import knowledge_weaver.agent.policies as policies_mod
    import knowledge_weaver.agent.service as service_mod
    from knowledge_weaver.agent.evidence import EvidenceLedger

    # Dead legacy helpers removed cleanly.
    assert not hasattr(EvidenceLedger, "set_ranked_hits")
    assert not hasattr(EvidenceLedger, "support_evidence")
    assert not hasattr(EvidenceLedger, "relation_ids")
    assert not hasattr(policies_mod, "_StatePolicy")
    assert not hasattr(service_mod, "_active_paths")
    assert not hasattr(service_mod, "_path_model")

    ws = await _build_full_evolution_workspace(tmp_path)
    active_evidence = {ev.id: ev for b in ws["bundles_v2"] for ev in b.evidences}
    active_chunks = {ch.id: ch for b in ws["bundles_v2"] for ch in b.chunks}

    class _FakeStore:
        async def get_evidence(self, ids: list[str], _ctx: QueryContext) -> list[Evidence]:
            return [active_evidence[i] for i in ids if i in active_evidence]

        async def get_chunks(self, ids: list[str], _ctx: QueryContext) -> list[Chunk]:
            return [active_chunks[i] for i in ids if i in active_chunks]

        async def validate_citations(self, ids: list[str], _ctx: QueryContext) -> CitationCheck:
            return CitationCheck(valid_ids=[i for i in ids if i in active_evidence], invalid=[])

    class _EmptyRetriever:
        async def retrieve(self, q: RetrievalQuery) -> RetrievalResult:
            return RetrievalResult(context=q.context, channel=IndexChannel.bm25, hits=[], paths=[])

    retrievers = {
        name: _EmptyRetriever() for name in ("bm25", "dense", "symbol", "entity", "graph")
    }

    class _DiffToolProvider:
        def __init__(self) -> None:
            self.turn = 0
            self.generate_calls = 0
            self.seen_diff_payload: dict[str, Any] = {}

        async def generate(self, _req: LLMRequest) -> LLMResult:
            self.generate_calls += 1
            return LLMResult(
                parsed_json={"summary": "Budgeted LLM summary of verify_token strict mode change."},
                usage=ModelTokenUsage(
                    input_tokens=40, output_tokens=15, count_kind=CountKind.exact
                ),
                model="mock-summary",
                revision="v1",
            )

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.turn += 1
            if self.turn == 1:
                args = {
                    "source_id": ws["repo_source_id"],
                    "from_revision_id": ws["rev1_id"],
                    "to_revision_id": ws["rev2_id"],
                }
                tc = ToolCall(
                    id="call_diff",
                    name="diff_versions",
                    arguments=args,
                    arguments_raw=json.dumps(args),
                )
                return ToolChatResult(
                    tool_calls=[tc],
                    content="",
                    parsed_json=None,
                    assistant_message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                    usage=ModelTokenUsage(
                        input_tokens=60, output_tokens=20, count_kind=CountKind.exact
                    ),
                    provider_request_id="d1",
                    model="mock-fc",
                    revision="v1",
                )
            diff_msg = next(m for m in req.messages if m.get("tool_call_id") == "call_diff")
            self.seen_diff_payload = json.loads(str(diff_msg["content"]))
            ev_id = self.seen_diff_payload["evidence_ids"][0]
            final = {
                "status": "answered",
                "claims": [
                    {
                        "text": "verify_token added strict mode.",
                        "evidence_ids": [ev_id],
                        "relation_ids": [],
                    }
                ],
                "unanswered": [],
            }
            return ToolChatResult(
                tool_calls=[],
                content=json.dumps(final),
                parsed_json=final,
                assistant_message={"role": "assistant", "content": json.dumps(final)},
                finish_reason="stop",
                usage=ModelTokenUsage(
                    input_tokens=80, output_tokens=25, count_kind=CountKind.exact
                ),
                provider_request_id="d2",
                model="mock-fc",
                revision="v1",
            )

    def _make_req(
        *, max_llm_calls: int = 6, features: dict[str, Any] | None = None
    ) -> InvestigationRequest:
        return InvestigationRequest(
            query=Query(
                id=deterministic_id("q_diff_sum", str(max_llm_calls)),
                text="Compare v1 and v2 of weaver-demo.",
                context=ws["context"],
                subquestions=[
                    SubQuestion(id=deterministic_id("sq_diff_sum", "1"), text="Compare v1 and v2")
                ],
            ),
            context=ws["context"],
            budget=Budget(
                deadline_utc=datetime.now(UTC) + timedelta(minutes=2),
                max_steps=4,
                max_tool_calls=6,
                max_llm_calls=max_llm_calls,
                max_total_tokens=20_000,
            ),
            policy=PolicyKind.llm,
            language=Language.en,
            features=features or {},
        )

    # 1. Explicit diff_summarizer callback is wired into diff_versions.
    p_explicit = _DiffToolProvider()

    async def _explicit_summarizer(_sys: str, diff_text: str) -> str | None:
        assert "verify_token" in diff_text
        return "Explicit callback summary: strict signature added."

    agent_explicit = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: p_explicit,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
        diff_summarizer=_explicit_summarizer,
    )
    ans1 = await agent_explicit.investigate(_make_req())
    assert ans1.status is AnswerStatus.answered
    assert p_explicit.seen_diff_payload["semantic_summary"]["llm_generated"] is True
    assert (
        "Explicit callback summary" in p_explicit.seen_diff_payload["semantic_summary"]["narrative"]
    )

    # 2. Opt-in enable_diff_llm_summary uses budgeted generator.generate when headroom exists.
    p_budgeted = _DiffToolProvider()
    agent_budgeted = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: p_budgeted,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    ans2 = await agent_budgeted.investigate(
        _make_req(max_llm_calls=6, features={"enable_diff_llm_summary": True})
    )
    assert ans2.status is AnswerStatus.answered
    assert p_budgeted.generate_calls == 1
    assert p_budgeted.seen_diff_payload["semantic_summary"]["llm_generated"] is True
    assert "Budgeted LLM summary" in p_budgeted.seen_diff_payload["semantic_summary"]["narrative"]

    # 3. Tight max_llm_calls=2 skips diff LLM summary so final synthesis turn is never starved.
    p_tight = _DiffToolProvider()
    agent_tight = AgentServiceImpl(
        _FakeStore(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: p_tight,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    ans3 = await agent_tight.investigate(
        _make_req(max_llm_calls=2, features={"enable_diff_llm_summary": True})
    )
    assert ans3.status is AnswerStatus.answered
    assert p_tight.generate_calls == 0
    assert p_tight.seen_diff_payload["semantic_summary"]["llm_generated"] is False


@pytest.mark.unit
def test_evolution_and_tools_standalone_imports_have_no_circular_cycles() -> None:
    """Every evolution/* and tools/* submodule must import cleanly in fresh Python processes."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    import_statements = [
        "import knowledge_weaver.evolution",
        "import knowledge_weaver.evolution.models",
        "import knowledge_weaver.evolution.github_source",
        "import knowledge_weaver.evolution.diff_engine",
        "import knowledge_weaver.evolution.call_graph",
        "import knowledge_weaver.tools",
        "import knowledge_weaver.tools.workspace_reader",
        "import knowledge_weaver.tools.discovery_and_reading",
        "import knowledge_weaver.tools.evolution_tools",
        (
            "import knowledge_weaver.evolution.call_graph; "
            "import knowledge_weaver.tools.evolution_tools"
        ),
        (
            "import knowledge_weaver.tools.workspace_reader; "
            "import knowledge_weaver.evolution.diff_engine"
        ),
    ]
    for stmt in import_statements:
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{stmt} failed: {proc.stderr}"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ast_diff_detects_parameter_default_value_changes_and_compatibility_risks(
    tmp_path: Path,
) -> None:
    """Default-only edits across posonly/regular/kwonly/method params must report signature diff."""
    from knowledge_weaver.evolution.diff_engine import analyze_python_file

    v1_code = (
        "def verify(token: str, *, strict: bool = False) -> bool:\n"
        "    return bool(token) and not strict\n\n"
        "def connect(host: str = 'localhost', /, port: int = 5432, timeout: float = 5.0) -> str:\n"
        "    return f'{host}:{port}/{timeout}'\n\n"
        "def helper(x: int) -> int:\n"
        "    return x\n\n"
        "def strict_fn(mode: str = 'fast') -> str:\n"
        "    return mode\n\n"
        "class Auth:\n"
        "    def check(self, token: str, *, strict: bool = False) -> bool:\n"
        "        return bool(token) and not strict\n"
    )
    v2_code = (
        "def verify(token: str, *, strict: bool = True) -> bool:\n"
        "    return bool(token) and not strict\n\n"
        "def connect(host: str = '127.0.0.1', /, port: int = 5432, timeout: float = 30.0) -> str:\n"
        "    return f'{host}:{port}/{timeout}'\n\n"
        "def helper(x: int = 0) -> int:\n"
        "    return x\n\n"
        "def strict_fn(mode: str) -> str:\n"
        "    return mode\n\n"
        "class Auth:\n"
        "    def check(self, token: str, *, strict: bool = True) -> bool:\n"
        "        return bool(token) and not strict\n"
    )

    ast_v1 = analyze_python_file("app/defaults.py", v1_code)
    ast_v2 = analyze_python_file("app/defaults.py", v2_code)
    assert ast_v1 is not None and ast_v2 is not None
    assert "strict: bool=False" in ast_v1.symbols["verify"].signature
    assert "strict: bool=True" in ast_v2.symbols["verify"].signature
    assert "host: str='localhost', /" in ast_v1.symbols["connect"].signature
    assert "host: str='127.0.0.1', /" in ast_v2.symbols["connect"].signature

    src_id = deterministic_id("src", "defaults-test")
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    (v1_dir / "app").mkdir(parents=True)
    (v2_dir / "app").mkdir(parents=True)
    (v1_dir / "app" / "defaults.py").write_text(v1_code, encoding="utf-8")
    (v2_dir / "app" / "defaults.py").write_text(v2_code, encoding="utf-8")

    corpus_id = deterministic_id("corpus", "defaults-test")
    b_v1, e_v1, r_v1, _ = await _parse_snapshot_to_bundles(
        corpus_id=corpus_id,
        source_id=src_id,
        source_name="defaults-repo",
        snapshot_dir=v1_dir,
        revision_id=deterministic_id("rev", "defaults-v1"),
        commit_sha="1" * 40,
        is_historical=True,
    )
    b_v2, e_v2, r_v2, _ = await _parse_snapshot_to_bundles(
        corpus_id=corpus_id,
        source_id=src_id,
        source_name="defaults-repo",
        snapshot_dir=v2_dir,
        revision_id=deterministic_id("rev", "defaults-v2"),
        commit_sha="2" * 40,
        is_historical=False,
    )
    snap_v1 = RevisionSnapshotData(
        source_name="defaults-repo",
        source_kind="python_repo",
        revision=SourceRevisionRecord(
            revision_id=deterministic_id("rev", "defaults-v1"),
            source_id=src_id,
            origin_type="local",
            manifest_hash=sha256_text("defaults-v1"),
            imported_at=datetime.now(UTC) - timedelta(hours=1),
            revision_status="ready",
            file_count=1,
            is_current=False,
        ),
        documents=b_v1,
        entities=e_v1,
        relations=r_v1,
    )
    snap_v2 = RevisionSnapshotData(
        source_name="defaults-repo",
        source_kind="python_repo",
        revision=SourceRevisionRecord(
            revision_id=deterministic_id("rev", "defaults-v2"),
            source_id=src_id,
            origin_type="local",
            manifest_hash=sha256_text("defaults-v2"),
            imported_at=datetime.now(UTC),
            revision_status="ready",
            file_count=1,
            is_current=True,
        ),
        documents=b_v2,
        entities=e_v2,
        relations=r_v2,
    )

    report, _evs, hist_ids = await compute_version_diff(snap_v1, snap_v2, detail_level="standard")
    by_sym = {c.symbol_name: c for c in report.code_changes}
    for sym_name in ("verify", "connect", "helper", "strict_fn", "Auth.check"):
        assert sym_name in by_sym
        chg = by_sym[sym_name]
        assert chg.change_type == "modified"
        assert chg.old_signature is not None and chg.new_signature is not None
        assert chg.old_signature != chg.new_signature
        assert "Signature changed" in chg.detail
        assert chg.from_evidence_id in hist_ids
        assert chg.to_evidence_id is not None

    assert "strict: bool=False" in (by_sym["verify"].old_signature or "")
    assert "strict: bool=True" in (by_sym["verify"].new_signature or "")
    assert "x: int=0" in (by_sym["helper"].new_signature or "")
    assert "mode: str='fast'" in (by_sym["strict_fn"].old_signature or "")
    assert "mode: str)" in (by_sym["strict_fn"].new_signature or "")
    risks_blob = "\n".join(report.semantic_summary.compatibility_risks)
    assert "verify" in risks_blob and "strict_fn" in risks_blob


@pytest.mark.unit
def test_sequential_alembic_0001_0002_0003_and_downgrade_table_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0001/0002 never create evolution tables and 0003 owns create/drop cleanly."""
    from alembic import command
    from alembic.config import Config

    from knowledge_weaver.storage.schema import Base

    repo_root = Path(__file__).resolve().parents[2]
    evolution_tables = {"github_sources", "source_revisions", "generation_source_revisions"}
    url = f"sqlite:///{(tmp_path / 'seq_alembic.sqlite').as_posix()}"
    monkeypatch.setenv("KW_DATABASE_URL", url)

    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "migrations"))
    engine = sa.create_engine(url)
    try:
        command.upgrade(cfg, "0001_b03_fact_store")
        tables_0001 = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
        assert {"corpora", "sources", "generations"} <= tables_0001
        assert not (tables_0001 & evolution_tables)

        command.upgrade(cfg, "0002_corpus_active_generation_fk")
        tables_0002 = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
        assert tables_0002 == tables_0001
        assert not (tables_0002 & evolution_tables)

        command.upgrade(cfg, "0003_source_revisions_and_github")
        tables_0003 = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
        assert evolution_tables <= tables_0003
        assert tables_0003 == set(Base.metadata.tables)

        command.downgrade(cfg, "0002_corpus_active_generation_fk")
        tables_after_down = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
        assert tables_after_down == tables_0002
        assert not (tables_after_down & evolution_tables)

        command.upgrade(cfg, "head")
        tables_reup = set(sa.inspect(engine).get_table_names()) - {"alembic_version"}
        assert tables_reup == set(Base.metadata.tables)
    finally:
        engine.dispose()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_agent_local_model_compaction_synthesis_headroom_overflow_and_loop_break(
    tmp_path: Path,
) -> None:
    """Cover all root causes behind local-model insufficient responses deterministically."""
    from knowledge_weaver.agent.service import _format_extended_tool_message_content
    from knowledge_weaver.core.errors import ProviderUnavailable
    from knowledge_weaver.providers.http import HttpxJsonTransport

    ws = await _build_full_evolution_workspace(tmp_path)
    ext_registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(
        query_context=ws["context"],
        request_id=ws["context"].request_id,
    )

    # 1. Extended-tool diff payload compaction preserves structure & dual citations without mutating
    #    the raw payload returned to REST/CLI callers.
    diff_res = await ext_registry.execute(
        "diff_versions",
        {
            "source_id": ws["repo_source_id"],
            "from_revision_id": ws["rev1_id"],
            "to_revision_id": ws["rev2_id"],
            "detail_level": "full",
            "include_impact": True,
        },
        tool_ctx,
    )
    raw_before = json.dumps(diff_res.payload, ensure_ascii=False)
    compact_str = _format_extended_tool_message_content("diff_versions", diff_res.payload)
    raw_after = json.dumps(diff_res.payload, ensure_ascii=False)
    assert raw_before == raw_after
    assert len(compact_str) < len(raw_before) * 0.65
    compact_obj = json.loads(compact_str)
    assert compact_obj["evidence_ids"]
    assert compact_obj["code_changes"]
    assert compact_obj["impact_analysis"]["direct_callers"]
    assert compact_obj.get("text_hunks") and any(
        h.get("lines") for h in compact_obj["text_hunks"]
    )

    # 2. HttpxJsonTransport classifies llama.cpp context-window 400 as context_length_exceeded
    #    (not tool_calling_unsupported).
    async def _ctx_overflow_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": (
                        "request (9008 tokens) exceeds the available context size (8192 tokens)"
                    )
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ctx_overflow_handler)) as client:
        transport = HttpxJsonTransport(client)
        with pytest.raises(ProviderUnavailable) as exc_info:
            await transport.post_json(
                "http://127.0.0.1:55678/v1/chat/completions",
                {"model": "qwen3.5-4b-local", "messages": [], "tools": []},
                {},
                timeout_seconds=10.0,
                local_only=True,
            )
    assert exc_info.value.category == "context_length_exceeded"

    active_evidence = {ev.id: ev for b in ws["bundles_v2"] for ev in b.evidences}
    active_chunks = {ch.id: ch for b in ws["bundles_v2"] for ch in b.chunks}

    class _Store:
        async def get_evidence(self, ids: list[str], _ctx: QueryContext) -> list[Evidence]:
            return [active_evidence[i] for i in ids if i in active_evidence]

        async def get_chunks(self, ids: list[str], _ctx: QueryContext) -> list[Chunk]:
            return [active_chunks[i] for i in ids if i in active_chunks]

        async def validate_citations(self, ids: list[str], _ctx: QueryContext) -> CitationCheck:
            return CitationCheck(valid_ids=[i for i in ids if i in active_evidence], invalid=[])

    class _EmptyRetriever:
        async def retrieve(self, q: RetrievalQuery) -> RetrievalResult:
            return RetrievalResult(context=q.context, channel=IndexChannel.bm25, hits=[], paths=[])

    retrievers = {
        name: _EmptyRetriever() for name in ("bm25", "dense", "symbol", "entity", "graph")
    }

    def _make_tool_result(
        tc: ToolCall, *, in_tok: int = 3000, out_tok: int = 60
    ) -> ToolChatResult:
        return ToolChatResult(
            tool_calls=[tc],
            content="",
            parsed_json=None,
            assistant_message={
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_raw},
                    }
                ],
            },
            finish_reason="tool_calls",
            usage=ModelTokenUsage(
                input_tokens=in_tok, output_tokens=out_tok, count_kind=CountKind.exact
            ),
            provider_request_id=f"req-{tc.id}",
            model="qwen3.5-4b-local",
            revision="v1",
        )

    def _make_final_from_grep(req: ToolChatRequest) -> ToolChatResult:
        grep_msg = next(m for m in req.messages if m.get("tool_call_id") == "call_grep_1")
        ev_id = json.loads(str(grep_msg["content"]))["matches"][0]["evidence_id"]
        final = {
            "status": "answered",
            "claims": [
                {"text": "HTTP_422 is defined as 422.", "evidence_ids": [ev_id], "relation_ids": []}
            ],
            "unanswered": [],
        }
        return ToolChatResult(
            tool_calls=[],
            content=json.dumps(final),
            parsed_json=final,
            assistant_message={"role": "assistant", "content": json.dumps(final)},
            finish_reason="stop",
            usage=ModelTokenUsage(input_tokens=600, output_tokens=80, count_kind=CountKind.exact),
            provider_request_id="req-final",
            model="qwen3.5-4b-local",
            revision="v1",
        )

    def _make_req(*, max_total_tokens: int = 20_000) -> InvestigationRequest:
        return InvestigationRequest(
            query=Query(
                id=deterministic_id("q_local_fix", str(max_total_tokens)),
                text="Find HTTP_422 with grep_text.",
                context=ws["context"],
                subquestions=[
                    SubQuestion(
                        id=deterministic_id("sq_local_fix", str(max_total_tokens)),
                        text="Find HTTP_422 with grep_text.",
                    )
                ],
            ),
            context=ws["context"],
            budget=Budget(
                deadline_utc=datetime.now(UTC) + timedelta(minutes=2),
                max_steps=8,
                max_tool_calls=10,
                max_llm_calls=8,
                max_total_tokens=max_total_tokens,
            ),
            policy=PolicyKind.llm,
            language=Language.en,
        )

    # 3. Tight token budget reserves headroom for final synthesis instead of starving it.
    class _TightBudgetModel:
        def __init__(self) -> None:
            self.choices: list[str] = []

        async def generate(self, _req: LLMRequest) -> LLMResult:
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.choices.append(req.tool_choice)
            if req.tool_choice == "none":
                assert req.tools == []
                return _make_final_from_grep(req)
            tc = ToolCall(
                id="call_grep_1",
                name="grep_text",
                arguments={"pattern": "HTTP_422"},
                arguments_raw='{"pattern":"HTTP_422"}',
            )
            return _make_tool_result(tc, in_tok=6_200, out_tok=60)

    tight_model = _TightBudgetModel()
    tight_agent = AgentServiceImpl(
        _Store(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: tight_model,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    ans_tight = await tight_agent.investigate(_make_req(max_total_tokens=9_500))
    assert ans_tight.status is AnswerStatus.answered
    assert tight_model.choices == ["required", "none"]

    # 4. Context-window overflow on a tool turn transitions gracefully to tool-free synthesis.
    class _ContextOverflowModel:
        def __init__(self) -> None:
            self.choices: list[str] = []

        async def generate(self, _req: LLMRequest) -> LLMResult:
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.choices.append(req.tool_choice)
            if len(self.choices) == 1:
                tc = ToolCall(
                    id="call_grep_1",
                    name="grep_text",
                    arguments={"pattern": "HTTP_422"},
                    arguments_raw='{"pattern":"HTTP_422"}',
                )
                return _make_tool_result(tc, in_tok=1_500, out_tok=40)
            if req.tool_choice == "auto":
                raise ProviderUnavailable(
                    "provider request exceeded model context window",
                    category="context_length_exceeded",
                    retryable=False,
                    http_status=400,
                )
            assert req.tool_choice == "none" and req.tools == []
            return _make_final_from_grep(req)

    overflow_model = _ContextOverflowModel()
    overflow_agent = AgentServiceImpl(
        _Store(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: overflow_model,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    ans_overflow = await overflow_agent.investigate(_make_req(max_total_tokens=20_000))
    assert ans_overflow.status is AnswerStatus.answered
    assert overflow_model.choices == ["required", "auto", "none"]

    # 5. Exact duplicate tool calls break immediately into synthesis without re-executing tools.
    class _DuplicateLoopModel:
        def __init__(self) -> None:
            self.choices: list[str] = []

        async def generate(self, _req: LLMRequest) -> LLMResult:
            raise AssertionError

        async def generate_tool_turn(self, req: ToolChatRequest) -> ToolChatResult:
            self.choices.append(req.tool_choice)
            if req.tool_choice == "none":
                return _make_final_from_grep(req)
            cid = f"call_grep_{len(self.choices)}"
            tc = ToolCall(
                id=cid,
                name="grep_text",
                arguments={"pattern": "HTTP_422"},
                arguments_raw='{"pattern":"HTTP_422"}',
            )
            return _make_tool_result(tc, in_tok=500, out_tok=30)

    dup_model = _DuplicateLoopModel()
    dup_agent = AgentServiceImpl(
        _Store(),  # type: ignore[arg-type]
        lambda _ledger: retrievers,  # type: ignore[arg-type,return-value]
        lambda _ledger: dup_model,  # type: ignore[arg-type,return-value]
        extended_tools=lambda _ledger: build_default_extended_tools(ws["reader"]),
    )
    ans_dup = await dup_agent.investigate(_make_req(max_total_tokens=20_000))
    assert ans_dup.status is AnswerStatus.answered
    assert dup_model.choices == ["required", "auto", "none"]
    assert ans_dup.usage.tool_calls == 1


@pytest.mark.unit
def test_format_tool_result_payload_prioritizes_multihop_paths_within_slice() -> None:
    """Multi-hop paths must not be starved out of the top-8 tool payload by 1-hop paths."""
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.agent.service import _format_tool_result_payload
    from knowledge_weaver.models import Path as GraphPath
    from knowledge_weaver.models import PathStep, PythonLocator, Usage

    ctx = QueryContext(
        corpus_id=deterministic_id("corpus", "multihop-order"),
        generation_id=deterministic_id("gen", "multihop-order"),
        request_id=deterministic_id("req", "multihop-order"),
        deadline_utc=datetime.now(UTC) + timedelta(seconds=60),
    )
    ledger = EvidenceLedger()

    def _add_ev(tag: str, line: int) -> str:
        eid = deterministic_id("ev", f"multihop-{tag}")
        cid = deterministic_id("chunk", f"multihop-{tag}")
        pid = deterministic_id("prov", f"multihop-{tag}")
        quote = f"def fn_{tag}():"
        ev = Evidence(
            id=eid,
            chunk_id=cid,
            start=0,
            end=len(quote),
            quote=quote,
            locator=PythonLocator(path="app.py", line_start=line, line_end=line),
            provenance_id=pid,
        )
        ledger.entries[eid] = EvidenceEntry(evidence=ev, chunk=None, duplicate_key=eid)
        return eid

    one_hop_paths: list[GraphPath] = []
    for idx in range(12):
        e_from = deterministic_id("ent", f"from-{idx}")
        e_to = deterministic_id("ent", f"to-{idx}")
        rel_id = deterministic_id("rel", f"one-hop-{idx}")
        ev_id = _add_ev(f"one-{idx}", idx + 1)
        one_hop_paths.append(
            GraphPath(
                id=deterministic_id("path", f"one-{idx}"),
                entity_ids=[e_from, e_to],
                steps=[
                    PathStep(
                        relation_id=rel_id,
                        from_id=e_from,
                        to_id=e_to,
                        evidence_ids=[ev_id],
                    )
                ],
            )
        )

    ent_a = deterministic_id("ent", "chain-a")
    ent_b = deterministic_id("ent", "chain-b")
    ent_c = deterministic_id("ent", "chain-c")
    rel_ab = deterministic_id("rel", "chain-ab")
    rel_bc = deterministic_id("rel", "chain-bc")
    ev_ab = _add_ev("chain-ab", 100)
    ev_bc = _add_ev("chain-bc", 101)
    two_hop_path = GraphPath(
        id=deterministic_id("path", "two-hop-chain"),
        entity_ids=[ent_a, ent_b, ent_c],
        steps=[
            PathStep(relation_id=rel_ab, from_id=ent_a, to_id=ent_b, evidence_ids=[ev_ab]),
            PathStep(relation_id=rel_bc, from_id=ent_b, to_id=ent_c, evidence_ids=[ev_bc]),
        ],
    )

    result = RetrievalResult(
        context=ctx,
        hits=[],
        paths=[*one_hop_paths, two_hop_path],
        usage=Usage(tool_calls=1, count_kind=CountKind.exact),
    )
    payload, offered = _format_tool_result_payload(
        tool_name="graph",
        query_text="chain",
        top_k=8,
        result=result,
        evidence_ledger=ledger,
    )
    assert len(payload["paths"]) == 8
    assert payload["paths"][0]["path_id"] == two_hop_path.id
    assert len(payload["paths"][0]["steps"]) == 2
    assert {ev_ab, ev_bc} <= set(offered)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_source_revisions_time_range_filtering_and_pagination() -> None:
    """Verify list_source_revisions supports ISO since/until date filters and full pagination."""
    from datetime import UTC, datetime

    from knowledge_weaver.evolution.models import SourceRevisionRecord, SourceSummary
    from knowledge_weaver.tools.evolution_tools import ListSourceRevisionsTool
    from knowledge_weaver.tools.workspace_reader import InMemoryWorkspaceReader

    corpus_id = "11111111-1111-4111-8111-111111111111"
    src_id = "22222222-2222-4222-8222-222222222222"
    ctx = QueryContext(
        corpus_id=corpus_id,
        generation_id="33333333-3333-4333-8333-333333333333",
        request_id="44444444-4444-4444-8444-444444444444",
        deadline_utc=datetime(2099, 1, 1, tzinfo=UTC),
    )
    revs = [
        SourceRevisionRecord(
            revision_id=f"rev-{day:02d}",
            source_id=src_id,
            origin_type="github",
            commit_sha=f"{day:02d}" * 20,
            branch="main",
            manifest_hash=f"{day:02d}" * 32,
            imported_at=datetime(2026, 12, day, 12, 0, 0, tzinfo=UTC),
            file_count=day,
            is_current=(day == 5),
        )
        for day in (1, 2, 3, 4, 5)
    ]
    reader = InMemoryWorkspaceReader(
        corpus_id=corpus_id,
        sources=[
            SourceSummary(
                source_id=src_id,
                corpus_id=corpus_id,
                display_name="Repo History",
                kind="python_repo",
                origin_type="github",
                logical_uri="https://github.com/org/repo",
                index_status="indexed",
            )
        ],
        revisions={src_id: revs},
    )
    tool = ListSourceRevisionsTool(reader)
    tctx = ToolExecutionContext(query_context=ctx, request_id=ctx.request_id)

    # 1. Paginate through all 5 revisions with limit=2, preserving current_revision_id.
    p1 = (await tool.execute({"source_id": src_id, "limit": 2, "offset": 0}, tctx)).payload
    assert p1["total_revisions"] == 5
    assert p1["offset"] == 0
    assert p1["limit"] == 2
    assert p1["has_more"] is True
    assert p1["next_offset"] == 2
    assert p1["current_revision_id"] == "rev-05"
    assert [r["revision_id"] for r in p1["revisions"]] == ["rev-05", "rev-04"]

    p2 = (await tool.execute({"source_id": src_id, "limit": 2, "offset": 2}, tctx)).payload
    assert p2["total_revisions"] == 5
    assert p2["has_more"] is True
    assert p2["next_offset"] == 4
    assert p2["current_revision_id"] == "rev-05"
    assert [r["revision_id"] for r in p2["revisions"]] == ["rev-03", "rev-02"]

    p3 = (await tool.execute({"source_id": src_id, "limit": 2, "offset": 4}, tctx)).payload
    assert p3["total_revisions"] == 5
    assert p3["has_more"] is False
    assert p3["next_offset"] is None
    assert [r["revision_id"] for r in p3["revisions"]] == ["rev-01"]

    # 2. Inclusive date-only range filtering (since=2026-12-02, until=2026-12-04).
    ranged = (
        await tool.execute(
            {
                "source_id": src_id,
                "since": "2026-12-02",
                "until": "2026-12-04",
                "limit": 10,
            },
            tctx,
        )
    ).payload
    assert ranged["total_revisions"] == 3
    assert [r["revision_id"] for r in ranged["revisions"]] == ["rev-04", "rev-03", "rev-02"]

    # 3. Invalid reversed bounds raise INVALID_INPUT cleanly.
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        await tool.execute(
            {"source_id": src_id, "since": "2026-12-05", "until": "2026-12-01"},
            tctx,
        )
    assert exc_info.value.envelope.code is ErrorCode.INVALID_INPUT


@pytest.mark.unit
@pytest.mark.asyncio
async def test_shrink_diff_versions_and_read_context_revision_metadata(tmp_path: Path) -> None:
    from knowledge_weaver.agent.service import _shrink_tool_message_content

    diff_payload = {
        "source_id": "src-1",
        "from_revision_id": "rev-v1",
        "to_revision_id": "rev-v2",
        "from_commit_sha": "1111111111",
        "to_commit_sha": "2222222222",
        "code_changes": [
            {
                "relative_path": "src/pricing.py",
                "qualname": "calculate_total",
                "change_type": "signature_changed",
                "before_signature": "def calculate_total(price: float, qty: int) -> float",
                "after_signature": "def calculate_total(price: float, qty: int, vip: bool = False)",
                "from_evidence_id": "ev-v1",
                "to_evidence_id": "ev-v2",
            }
        ],
        "call_changes": [
            {
                "change_type": "added",
                "caller": "pricing.calculate_total",
                "callee": "apply_tiered_discount",
                "evidence_id": "ev-v2",
            }
        ],
        "text_hunks": [
            {
                "relative_path": "src/pricing.py",
                "lines": [f"+line {i} " + ("x" * 120) for i in range(40)],
            }
        ],
        "evidence_ids": ["ev-v1", "ev-v2"],
    }
    raw = json.dumps(diff_payload, ensure_ascii=False)
    # Compact under tight target_chars without a "tool" field: must still preserve diff metadata.
    compacted = json.loads(_shrink_tool_message_content(raw, target_chars=900))
    assert compacted["from_revision_id"] == "rev-v1"
    assert compacted["to_revision_id"] == "rev-v2"
    assert compacted["code_changes"][0]["qualname"] == "calculate_total"
    assert compacted["call_changes"][0]["callee"] == "apply_tiered_discount"

    # Also verify read_context exposes revision_id, commit_sha, and is_historical.
    ws = await _build_full_evolution_workspace(tmp_path)
    registry = build_default_extended_tools(ws["reader"])
    tool_ctx = ToolExecutionContext(query_context=ws["context"], request_id="r-ctx-rev")
    hist_read = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": ws["repo_source_id"],
            "path": "app/auth.py",
            "revision_id": ws["rev1_id"],
            "line_start": 1,
            "line_end": 12,
        },
        tool_ctx,
    )
    assert hist_read.payload["revision_id"] == ws["rev1_id"]
    assert hist_read.payload["is_historical"] is True
    assert hist_read.payload["commit_sha"] is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_markdown_outline_section_expansion_and_body_line_citation_preference(
    tmp_path: Path,
) -> None:
    """Short Markdown outline expands section body, read_context separates body evidence, and QA cites body lines."""
    from knowledge_weaver.agent.evidence import EvidenceEntry, EvidenceLedger
    from knowledge_weaver.agent.service import _prefer_body_evidence_for_claim

    corpus_id = deterministic_id("corpus", {"name": "team-brief-test"})
    gen_id = deterministic_id("gen", {"corpus": corpus_id, "v": 1})
    src_id = deterministic_id("src", {"name": "team-brief"})
    md_dir = tmp_path / "md_doc"
    md_dir.mkdir(parents=True, exist_ok=True)
    md_path = md_dir / "team_brief.md"
    md_path.write_text(
        "# Team Harbor SOP\n\n"
        "Team emergency radio channel is VHF-16.\n"
        "Authorized team dock code is DOCK-884.\n",
        encoding="utf-8",
    )

    source = Source(
        id=src_id,
        corpus_id=corpus_id,
        kind=SourceKind.markdown,
        logical_uri=str(md_path),
        display_name="team_brief.md",
        created_at=datetime.now(UTC),
    )
    limits = ParseLimits()
    manifest = ManifestBuilder().build(source, md_dir, limits, revision="rev-1")
    assert manifest.source_version is not None
    parsed = await StructuralParser().parse_detailed(
        ParseRequest(
            source=source,
            source_version=manifest.source_version,
            allowed_root=str(md_dir),
            limits=limits,
        )
    )
    doc = parsed.parsed_source.documents[0]
    chunks = StructuralChunker().split(doc, ChunkConfig(fingerprint="test-chunker-v1"))
    prov_id = provenance_id(
        ProvenanceMethod.PARSER_EXCERPT.value,
        "test-pipeline",
        src_id,
        doc.id,
    )
    evidences: list[Evidence] = []
    for chunk in chunks:
        for span in chunk.spans:
            q = chunk.text[span.chunk_start : span.chunk_end].strip()
            if not q:
                continue
            qs = chunk.text.index(q)
            qe = qs + len(q)
            evidences.append(
                Evidence(
                    id=evidence_id(chunk.id, qs, qe, q, prov_id),
                    chunk_id=chunk.id,
                    start=qs,
                    end=qe,
                    locator=span.locator,
                    quote=q,
                    provenance_id=prov_id,
                )
            )

    bundle = DocumentBundle(
        source_id=src_id,
        source_name="team_brief.md",
        source_kind=SourceKind.markdown.value,
        document=doc,
        chunks=chunks,
        evidences=evidences,
        revision_id="rev-1",
    )
    reader = InMemoryWorkspaceReader(
        corpus_id=corpus_id,
        active_generation_id=gen_id,
        sources=[
            SourceSummary(
                source_id=src_id,
                corpus_id=corpus_id,
                display_name="team_brief.md",
                kind=SourceKind.markdown.value,
                origin_type="local",
                logical_uri=str(md_path),
                index_status="indexed",
                active_generation_id=gen_id,
                document_count=1,
                file_count=1,
                revision_count=1,
            )
        ],
        documents=[bundle],
    )
    registry = build_default_extended_tools(reader)
    req_id = deterministic_id("req", {"name": "md-section"})
    tool_ctx = ToolExecutionContext(
        query_context=QueryContext(
            corpus_id=corpus_id,
            generation_id=gen_id,
            request_id=req_id,
            deadline_utc=datetime.now(UTC) + timedelta(minutes=5),
        ),
        request_id=req_id,
    )

    # 1. Document outline preserves heading line_start=1 and expands line_end=4 to cover the section.
    outline_res = await registry.execute("get_document_outline", {"source_id": src_id}, tool_ctx)
    entry = outline_res.payload["documents"][0]["entries"][0]
    assert entry["title"] == "Team Harbor SOP"
    assert entry["line_start"] == 1
    assert entry["line_end"] == 4

    # 2. Reading that outline range exposes BOTH heading and body passages with their own evidence_ids.
    range_res = await registry.execute(
        "read_context",
        {
            "mode": "range",
            "source_id": src_id,
            "path": doc.relative_path,
            "line_start": entry["line_start"],
            "line_end": entry["line_end"],
        },
        tool_ctx,
    )
    passages = range_res.payload["passages"]
    assert len(passages) == 2
    assert passages[0]["text"] == "# Team Harbor SOP"
    assert passages[0]["locator"]["line_start"] == 1
    assert passages[0]["locator"]["line_end"] == 1
    assert "VHF-16" in passages[1]["text"]
    assert "DOCK-884" in passages[1]["text"]
    assert passages[1]["locator"]["line_start"] == 3
    assert passages[1]["locator"]["line_end"] == 4
    heading_ev_id = passages[0]["evidence_id"]
    body_ev_id = passages[1]["evidence_id"]
    assert heading_ev_id and body_ev_id and heading_ev_id != body_ev_id

    # 3. mode='parent' on the heading evidence expands the Markdown section body.
    parent_res = await registry.execute(
        "read_context", {"mode": "parent", "evidence_id": heading_ev_id}, tool_ctx
    )
    parent_joined = "\n".join(p["text"] for p in parent_res.payload["passages"])
    assert "VHF-16" in parent_joined
    assert body_ev_id in parent_res.evidence_ids

    # 4. grep_text matching the heading also registers the context_after body evidence.
    grep_res = await registry.execute(
        "grep_text", {"pattern": "Harbor", "context_lines": 2}, tool_ctx
    )
    assert heading_ev_id in grep_res.evidence_ids
    assert body_ev_id in grep_res.evidence_ids

    # 5. Claim grounding upgrades heading-only citations to verified body-line evidence when factual.
    ledger = EvidenceLedger()
    chunks_by_id = {c.id: c for c in chunks}
    for ev in evidences:
        ledger.entries[ev.id] = EvidenceEntry(
            evidence=ev,
            chunk=chunks_by_id.get(ev.chunk_id),
            duplicate_key=ev.chunk_id,
        )
    upgraded = _prefer_body_evidence_for_claim(
        "Team Harbor SOP 规定紧急无线电频道为 VHF-16，授权码头代号为 DOCK-884。",
        [heading_ev_id],
        valid_ids={heading_ev_id, body_ev_id},
        evidence_ledger=ledger,
        historical_allowed=set(),
    )
    assert upgraded == [body_ev_id]

    # A claim purely about the heading itself retains the heading citation.
    heading_only_claim = _prefer_body_evidence_for_claim(
        "文档标题为 Team Harbor SOP。",
        [heading_ev_id],
        valid_ids={heading_ev_id, body_ev_id},
        evidence_ledger=ledger,
        historical_allowed=set(),
    )
    assert heading_only_claim == [heading_ev_id]


def test_long_git_snapshot_root_keeps_sha_and_removes_scratch_files(tmp_path: Path) -> None:
    git_info = _create_two_version_git_remote(tmp_path)
    parsed = parse_github_url(str(git_info["remote_dir"]), allow_local_git_url=True)
    # At roughly 205 UTF-16 units before the leaf, a second SHA in a
    # temporary file would exceed the legacy Windows path limit.
    pad = max(1, 155 - len(str(tmp_path).encode("utf-16-le")) // 2)
    syncer = GitHubRepoSyncer(tmp_path / ("s" * pad))
    result = syncer.sync(source_id="e8adaa09-04e7-562c-91f4-ecf8945661dc", parsed=parsed)
    assert result.snapshot_dir.name == git_info["v1_sha"]
    assert (result.snapshot_dir / "app" / "legacy.py").is_file()
    assert list(result.snapshot_dir.parent.iterdir()) == [result.snapshot_dir]



@pytest.mark.parametrize("failures", [2, 5])
def test_snapshot_publish_windows_sharing_retry_is_bounded(tmp_path, monkeypatch, failures):
    from knowledge_weaver.evolution import github_source

    stage = tmp_path / "stage"
    stage.mkdir()
    dest = tmp_path / "snapshot"
    original = Path.replace
    attempts = []

    def flaky(path, target):
        attempts.append(path)
        if len(attempts) <= failures:
            err = PermissionError("busy")
            err.winerror = 5
            raise err
        return original(path, target)

    monkeypatch.setattr(Path, "replace", flaky)
    monkeypatch.setattr(github_source.time, "sleep", lambda _: None)
    if failures == 5:
        with pytest.raises(PermissionError):
            github_source._publish_snapshot(stage, dest)
        assert stage.exists() and not dest.exists() and len(attempts) == 5
    else:
        github_source._publish_snapshot(stage, dest)
        assert dest.exists() and not stage.exists() and len(attempts) == 3
