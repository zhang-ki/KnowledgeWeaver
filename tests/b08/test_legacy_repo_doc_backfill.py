"""Regression tests for Round 8 Boundary 3: legacy python_repo doc backfill on refresh/re-ingest."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from knowledge_weaver.api.models import GrepCreate, IngestionCreate, SourceRefreshCreate
from knowledge_weaver.api.runtime import LocalProduct
from knowledge_weaver.core.ids import deterministic_id, document_id, sha256_text, source_version_id
from knowledge_weaver.evolution.github_source import GitSyncResult
from knowledge_weaver.ingestion.paths import sha256_file
from knowledge_weaver.models import (
    FileManifestEntry,
    QueryContext,
    Source,
    SourceKind,
    SourceVersion,
)
from knowledge_weaver.storage.pipeline import PipelineService
from knowledge_weaver.storage.schema import (
    Base,
    CorpusRow,
    DocumentRow,
    GenerationDocumentRow,
    GenerationRow,
    GenerationSourceRevisionRow,
    GenerationSourceVersionRow,
    GitHubSourceRow,
    SourceRevisionRow,
    SourceRow,
    SourceVersionDocumentRow,
    SourceVersionRow,
)
from knowledge_weaver.tools.workspace_reader import PostgresWorkspaceReader


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


class _AsyncSessionAdapter:
    """Thin async adapter over a sync SQLAlchemy SQLite session for offline E2E tests."""

    def __init__(self, sync_session: Session) -> None:
        self._s = sync_session

    def add(self, obj: Any) -> None:
        self._s.add(obj)

    async def get(self, entity: Any, ident: Any) -> Any:
        return self._s.get(entity, ident)

    async def merge(self, obj: Any) -> Any:
        return self._s.merge(obj)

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


class _SqliteAsyncDatabase:
    def __init__(self, db_path: Path) -> None:
        self.engine = sa.create_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)

    @asynccontextmanager
    async def session(self) -> Any:
        with Session(self.engine, expire_on_commit=False) as sync_sess:
            yield _AsyncSessionAdapter(sync_sess)

    def dispose_sync(self) -> None:
        self.engine.dispose()


def _legacy_py_only_fingerprint() -> str:
    return "b01-structural-parser-v1:python_repo:" + ("0" * 64)


def _build_product(
    *,
    db: _SqliteAsyncDatabase,
    corpus_id: str,
    data_dir: Path,
    allowed_roots: list[Path],
    github_syncer: Any = None,
) -> LocalProduct:
    pipeline = PipelineService(
        db,  # type: ignore[arg-type]
        data_dir=data_dir,
        allowed_roots=allowed_roots,
    )
    product = LocalProduct.__new__(LocalProduct)
    product.config = SimpleNamespace(corpus_id=corpus_id, multi_corpus=False)  # type: ignore[assignment]
    product.database = db  # type: ignore[assignment]
    product.pipeline = pipeline
    product.store = pipeline.knowledge_store
    product.workspace_reader = PostgresWorkspaceReader(db)  # type: ignore[arg-type]
    product.github_syncer = github_syncer
    product._job_lock = asyncio.Lock()
    product._mutation_slots = asyncio.Semaphore(1)
    product._investigation_slots = asyncio.Semaphore(4)
    product._job_slots = product._mutation_slots
    product._tasks = {}
    return product


async def _seed_legacy_py_only_state(
    *,
    db: _SqliteAsyncDatabase,
    pipeline: PipelineService,
    corpus_id: str,
    source_id: str,
    snapshot_dir: Path,
    py_rel_path: str,
    commit_sha: str | None,
    parent_commit_sha: str | None = None,
    origin_type: str = "github",
    github_url: str | None = None,
    dirty: bool = False,
) -> dict[str, str]:
    """Seed a pre-upgrade active generation that indexed only .py files with an old fingerprint."""
    now = datetime.now(UTC)
    legacy_fp = _legacy_py_only_fingerprint()
    py_file = snapshot_dir / py_rel_path
    py_hash = sha256_file(py_file)
    py_text = py_file.read_text(encoding="utf-8")
    doc_id = document_id(source_id, py_rel_path, py_hash, legacy_fp)
    entry = FileManifestEntry(relative_path=py_rel_path, raw_hash=py_hash, document_id=doc_id)
    legacy_manifest_payload = {
        "source_id": source_id,
        "source_kind": SourceKind.python_repo.value,
        "revision": commit_sha,
        "dirty": dirty,
        "parser_fingerprint": legacy_fp,
        "files": [entry.model_dump(mode="json")],
    }
    legacy_manifest_hash = sha256_text(
        json.dumps(
            legacy_manifest_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    sv_legacy_id = source_version_id(source_id, legacy_manifest_hash)
    gen_legacy_id = deterministic_id(
        "gen", {"source_id": source_id, "legacy": legacy_manifest_hash}
    )
    rev_legacy_id = deterministic_id(
        "source_revision", {"source_id": source_id, "manifest_hash": legacy_manifest_hash}
    )

    spec = Source(
        id=source_id,
        corpus_id=corpus_id,
        kind=SourceKind.python_repo,
        logical_uri=str(snapshot_dir),
        display_name="legacy-py-repo",
        created_at=now,
    )
    extraction_profile = pipeline.extraction_profile_sha256_for_source(spec)

    prev_rev_id: str | None = None
    async with db.session() as session:
        session.add(CorpusRow(id=corpus_id, active_generation_id=None, created_at=now))
        session.add(
            SourceRow(
                id=source_id,
                corpus_id=corpus_id,
                kind=SourceKind.python_repo.value,
                logical_uri=str(snapshot_dir),
                display_name="legacy-py-repo",
                license=None,
                created_at=now,
            )
        )
        await session.flush()

        if github_url is not None:
            session.add(
                GitHubSourceRow(
                    source_id=source_id,
                    repo_url=github_url,
                    owner="octocat",
                    repo_name="legacy-py-repo",
                    ref_kind="branch",
                    ref_name="main",
                    default_branch="main",
                    is_private=False,
                    local_checkout_path=str(snapshot_dir.parent / "mirror.git"),
                    last_commit_sha=commit_sha,
                    last_synced_at=now - timedelta(hours=1),
                )
            )

        if parent_commit_sha is not None:
            prev_mh = sha256_text(f"prev:{source_id}:{parent_commit_sha}")
            prev_sv_id = source_version_id(source_id, prev_mh)
            prev_rev_id = deterministic_id(
                "source_revision", {"source_id": source_id, "manifest_hash": prev_mh}
            )
            session.add(
                SourceVersionRow(
                    id=prev_sv_id,
                    source_id=source_id,
                    manifest_hash=prev_mh,
                    revision=parent_commit_sha,
                    dirty=False,
                    files=[entry.model_dump(mode="json")],
                )
            )
            await session.flush()
            session.add(
                SourceRevisionRow(
                    id=prev_rev_id,
                    source_id=source_id,
                    source_version_id=prev_sv_id,
                    origin_type=origin_type,
                    commit_sha=parent_commit_sha,
                    tree_sha="1" * 40,
                    branch="main",
                    tag=None,
                    parent_commit=None,
                    parent_revision_id=None,
                    manifest_hash=prev_mh,
                    imported_at=now - timedelta(hours=2),
                    revision_status="ready",
                    file_count=1,
                    metadata_json={"commit_message": "v1 initial"},
                )
            )

        session.add(
            SourceVersionRow(
                id=sv_legacy_id,
                source_id=source_id,
                manifest_hash=legacy_manifest_hash,
                revision=commit_sha,
                dirty=dirty,
                files=[entry.model_dump(mode="json")],
            )
        )
        session.add(
            DocumentRow(
                id=doc_id,
                source_id=source_id,
                relative_path=py_rel_path,
                raw_hash=py_hash,
                parser_fingerprint=legacy_fp,
                normalized_text=py_text,
                blocks=[],
                warnings=[],
            )
        )
        await session.flush()
        session.add(SourceVersionDocumentRow(source_version_id=sv_legacy_id, document_id=doc_id))
        session.add(
            SourceRevisionRow(
                id=rev_legacy_id,
                source_id=source_id,
                source_version_id=sv_legacy_id,
                origin_type=origin_type,
                commit_sha=commit_sha,
                tree_sha="2" * 40 if origin_type == "github" else None,
                branch="main" if origin_type == "github" else None,
                tag=None,
                parent_commit=parent_commit_sha,
                parent_revision_id=prev_rev_id,
                manifest_hash=legacy_manifest_hash,
                imported_at=now - timedelta(hours=1),
                revision_status="ready",
                file_count=1,
                metadata_json={"commit_message": "v2 pre-upgrade"},
            )
        )
        session.add(
            GenerationRow(
                id=gen_legacy_id,
                corpus_id=corpus_id,
                state="READY",
                source_version_ids=[sv_legacy_id],
                index_manifest={"extraction_profiles_by_source": {source_id: extraction_profile}},
                embedding_fingerprint="none",
                generation_hash=sha256_text(gen_legacy_id),
                created_at=now - timedelta(hours=1),
                published_at=now - timedelta(hours=1),
            )
        )
        await session.flush()
        session.add(
            GenerationSourceVersionRow(generation_id=gen_legacy_id, source_version_id=sv_legacy_id)
        )
        session.add(GenerationDocumentRow(generation_id=gen_legacy_id, document_id=doc_id))
        session.add(
            GenerationSourceRevisionRow(generation_id=gen_legacy_id, revision_id=rev_legacy_id)
        )
        corpus = await session.get(CorpusRow, corpus_id)
        assert corpus is not None
        corpus.active_generation_id = gen_legacy_id
        await session.commit()

    return {
        "sv_legacy_id": sv_legacy_id,
        "gen_legacy_id": gen_legacy_id,
        "rev_legacy_id": rev_legacy_id,
        "prev_rev_id": prev_rev_id or "",
        "legacy_manifest_hash": legacy_manifest_hash,
    }


@pytest.mark.asyncio
async def test_github_same_commit_refresh_backfills_legacy_py_only_repo_docs_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Same-commit refresh must backfill README/docs for legacy .py-only repos, then no-op."""
    corpus_id = "11111111-1111-4111-8111-111111111111"
    source_id = "22222222-2222-4222-8222-222222222222"
    commit_v1 = "1" * 40
    commit_v2 = "2" * 40

    snap_dir = tmp_path / "snapshot"
    (snap_dir / "src").mkdir(parents=True)
    (snap_dir / "docs").mkdir(parents=True)
    (snap_dir / "src" / "app.py").write_text(
        'def compute_total(price: int) -> int:\n    """Compute order total."""\n    return price\n',
        encoding="utf-8",
    )
    (snap_dir / "README.md").write_text(
        "# Billing Service\n\nOverview with README_BACKFILL_TOKEN_42.\n",
        encoding="utf-8",
    )
    (snap_dir / "docs" / "design.md").write_text(
        "# Architecture Design\n\n## Pricing Rules\n\nUses DESIGN_BACKFILL_TOKEN_99.\n",
        encoding="utf-8",
    )

    class _SameCommitSyncer:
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
                repo_mirror_dir=tmp_path / "mirror.git",
                snapshot_dir=snap_dir,
                commit_sha=commit_v2,
                tree_sha="3" * 40,
                branch="main",
                tag=None,
                parent_commit=commit_v1,
                default_branch="main",
                commit_message="v2 pre-upgrade",
                author="Dev",
                synced_at=datetime.now(UTC),
                changed=previous_commit_sha != commit_v2,
            )

    db = _SqliteAsyncDatabase(tmp_path / "backfill.sqlite")
    try:
        product = _build_product(
            db=db,
            corpus_id=corpus_id,
            data_dir=tmp_path / "data",
            allowed_roots=[tmp_path],
            github_syncer=_SameCommitSyncer(),
        )
        seeded = await _seed_legacy_py_only_state(
            db=db,
            pipeline=product.pipeline,
            corpus_id=corpus_id,
            source_id=source_id,
            snapshot_dir=snap_dir,
            py_rel_path="src/app.py",
            commit_sha=commit_v2,
            parent_commit_sha=commit_v1,
            origin_type="github",
            github_url="https://github.com/octocat/legacy-py-repo",
        )

        # 1. Normal same-commit refresh (retry_failed=False) must detect legacy manifest & backfill.
        first = await product.refresh_source(
            source_id,
            SourceRefreshCreate(idempotency_key="ref-backfill-1", retry_failed=False),
        )
        assert first["changed"] is False
        assert first["reindex_required"] is True
        assert first["job"] is not None
        await asyncio.gather(*list(product._tasks.values()))
        job1 = await product.get_job(first["job"]["job_id"])
        assert job1.state == "succeeded"

        # Verify active generation advanced and README.md + docs/design.md + src/app.py are indexed.
        async with db.session() as session:
            corpus = await session.get(CorpusRow, corpus_id)
            assert corpus is not None
            new_gen_id = corpus.active_generation_id
            assert new_gen_id is not None and new_gen_id != seeded["gen_legacy_id"]
            rev_rows = list(
                (
                    await session.scalars(
                        select(SourceRevisionRow).where(SourceRevisionRow.source_id == source_id)
                    )
                ).all()
            )
            assert len(rev_rows) == 2

        outline = await product.get_outline(source_id=source_id, corpus_id=corpus_id)
        outlined_paths = {item["relative_path"] for item in outline["documents"]}
        assert outlined_paths == {"README.md", "docs/design.md", "src/app.py"}

        readme_grep = await product.grep_text(
            GrepCreate(pattern="README_BACKFILL_TOKEN_42", source_id=source_id, corpus_id=corpus_id)
        )
        assert readme_grep["total_matches"] >= 1
        assert readme_grep["matches"][0]["relative_path"] == "README.md"

        design_grep = await product.grep_text(
            GrepCreate(pattern="DESIGN_BACKFILL_TOKEN_99", source_id=source_id, corpus_id=corpus_id)
        )
        assert design_grep["total_matches"] >= 1
        assert design_grep["matches"][0]["relative_path"] == "docs/design.md"

        # Revision list stays clean: 2 commits = 2 revisions, commit_v2 updated in place.
        revs = await product.list_source_revisions(source_id, corpus_id=corpus_id)
        assert revs["total_revisions"] == 2
        assert revs["current_revision_id"] == seeded["rev_legacy_id"]
        v2_rev = next(r for r in revs["revisions"] if r["commit_sha"] == commit_v2)
        assert v2_rev["revision_id"] == seeded["rev_legacy_id"]
        assert v2_rev["parent_revision_id"] == seeded["prev_rev_id"]
        assert v2_rev["file_count"] == 3
        assert v2_rev["source_version_id"] != seeded["sv_legacy_id"]
        assert v2_rev["manifest_hash"] != seeded["legacy_manifest_hash"]
        assert v2_rev["is_current"] is True

        # Revision snapshot loader returns all 3 backfilled documents for commit_v2's revision ID.
        snap = await product.workspace_reader.load_revision_snapshot(
            QueryContext(
                corpus_id=corpus_id,
                generation_id=new_gen_id,
                request_id="99999999-9999-4999-8999-999999999999",
                deadline_utc=datetime.now(UTC) + timedelta(seconds=30),
            ),
            source_id=source_id,
            revision_id=seeded["rev_legacy_id"],
        )
        assert {b.document.relative_path for b in snap.documents} == {
            "README.md",
            "docs/design.md",
            "src/app.py",
        }

        # 2. Immediate second normal refresh on the SAME commit must be a clean no-op (job=None).
        second = await product.refresh_source(
            source_id,
            SourceRefreshCreate(idempotency_key="ref-backfill-2", retry_failed=False),
        )
        assert second["changed"] is False
        assert second["reindex_required"] is False
        assert second["job"] is None
        async with db.session() as session:
            corpus = await session.get(CorpusRow, corpus_id)
            assert corpus is not None and corpus.active_generation_id == new_gen_id
    finally:
        db.dispose_sync()


@pytest.mark.asyncio
async def test_github_same_commit_refresh_upgrades_py_only_repo_without_md_files(
    tmp_path: Path,
) -> None:
    """Even with no .md files, a legacy parser_fingerprint refreshes once and then no-ops."""
    corpus_id = "11111111-1111-4111-8111-111111111122"
    source_id = "22222222-2222-4222-8222-222222222233"
    commit_sha = "a" * 40

    snap_dir = tmp_path / "py_only_snap"
    (snap_dir / "pkg").mkdir(parents=True)
    (snap_dir / "pkg" / "core.py").write_text("def ping() -> str:\n    return 'pong'\n", "utf-8")

    class _Syncer:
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
                repo_mirror_dir=tmp_path / "mirror.git",
                snapshot_dir=snap_dir,
                commit_sha=commit_sha,
                tree_sha="b" * 40,
                branch="main",
                tag=None,
                parent_commit=None,
                default_branch="main",
                commit_message="initial",
                author="Dev",
                synced_at=datetime.now(UTC),
                changed=previous_commit_sha != commit_sha,
            )

    db = _SqliteAsyncDatabase(tmp_path / "py_only.sqlite")
    try:
        product = _build_product(
            db=db,
            corpus_id=corpus_id,
            data_dir=tmp_path / "data",
            allowed_roots=[tmp_path],
            github_syncer=_Syncer(),
        )
        seeded = await _seed_legacy_py_only_state(
            db=db,
            pipeline=product.pipeline,
            corpus_id=corpus_id,
            source_id=source_id,
            snapshot_dir=snap_dir,
            py_rel_path="pkg/core.py",
            commit_sha=commit_sha,
            origin_type="github",
            github_url="https://github.com/octocat/py-only",
        )

        first = await product.refresh_source(
            source_id,
            SourceRefreshCreate(idempotency_key="ref-py-1", retry_failed=False),
        )
        assert first["changed"] is False
        assert first["reindex_required"] is True
        assert first["job"] is not None
        await asyncio.gather(*list(product._tasks.values()))
        assert (await product.get_job(first["job"]["job_id"])).state == "succeeded"

        revs = await product.list_source_revisions(source_id, corpus_id=corpus_id)
        assert revs["total_revisions"] == 1
        assert revs["revisions"][0]["revision_id"] == seeded["rev_legacy_id"]
        assert revs["revisions"][0]["file_count"] == 1
        assert revs["revisions"][0]["manifest_hash"] != seeded["legacy_manifest_hash"]

        second = await product.refresh_source(
            source_id,
            SourceRefreshCreate(idempotency_key="ref-py-2", retry_failed=False),
        )
        assert second["changed"] is False
        assert second["reindex_required"] is False
        assert second["job"] is None
    finally:
        db.dispose_sync()


@pytest.mark.asyncio
async def test_local_python_repo_reingestion_backfills_docs_from_legacy_fingerprint(
    tmp_path: Path,
) -> None:
    """Re-ingesting a local python_repo with unchanged files and old fingerprint backfills docs."""
    corpus_id = "11111111-1111-4111-8111-111111111133"
    source_id = "22222222-2222-4222-8222-222222222244"

    repo_dir = tmp_path / "local_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "docs").mkdir(parents=True)
    (repo_dir / "src" / "service.py").write_text(
        "def run_job() -> bool:\n    return True\n", encoding="utf-8"
    )
    (repo_dir / "README.md").write_text("# Local Repo\n\nLOCAL_README_SENTINEL_77\n", "utf-8")
    (repo_dir / "docs" / "runbook.md").write_text(
        "# Runbook\n\nLOCAL_RUNBOOK_SENTINEL_88\n", encoding="utf-8"
    )

    db = _SqliteAsyncDatabase(tmp_path / "local_backfill.sqlite")
    try:
        product = _build_product(
            db=db,
            corpus_id=corpus_id,
            data_dir=tmp_path / "data",
            allowed_roots=[tmp_path],
        )
        seeded = await _seed_legacy_py_only_state(
            db=db,
            pipeline=product.pipeline,
            corpus_id=corpus_id,
            source_id=source_id,
            snapshot_dir=repo_dir,
            py_rel_path="src/service.py",
            commit_sha=None,
            origin_type="local",
            github_url=None,
            dirty=True,
        )

        # 1. Re-ingest via submit_ingestion (POST /v1/ingestions) with unchanged files.
        job1_view = await product.submit_ingestion(
            IngestionCreate(source_id=source_id, idempotency_key="local-backfill-1")
        )
        await asyncio.gather(*list(product._tasks.values()))
        job1 = await product.get_job(job1_view.job_id)
        assert job1.state == "succeeded"
        assert job1.result is not None
        report1 = job1.result["report"]
        assert report1["no_change"] is False
        assert report1["generation_id"] != seeded["gen_legacy_id"]

        outline = await product.get_outline(source_id=source_id, corpus_id=corpus_id)
        assert {item["relative_path"] for item in outline["documents"]} == {
            "README.md",
            "docs/runbook.md",
            "src/service.py",
        }
        grep_res = await product.grep_text(
            GrepCreate(
                pattern="LOCAL_RUNBOOK_SENTINEL_88",
                source_id=source_id,
                corpus_id=corpus_id,
            )
        )
        assert grep_res["total_matches"] >= 1
        assert grep_res["matches"][0]["relative_path"] == "docs/runbook.md"

        # 2. Subsequent re-ingest of unchanged local folder reports no_change=True.
        job2_view = await product.submit_ingestion(
            IngestionCreate(source_id=source_id, idempotency_key="local-backfill-2")
        )
        await asyncio.gather(*list(product._tasks.values()))
        job2 = await product.get_job(job2_view.job_id)
        assert job2.state == "succeeded"
        assert job2.result is not None
        assert job2.result["report"]["no_change"] is True
        assert job2.result["report"]["generation_id"] == report1["generation_id"]
    finally:
        db.dispose_sync()


@pytest.mark.asyncio
async def test_pipeline_keeps_dirty_working_tree_revision_distinct_from_clean_commit(
    tmp_path: Path,
) -> None:
    """Dirty local working-tree snapshots must not overwrite a clean commit's SourceRevision."""
    corpus_id = "11111111-1111-4111-8111-111111111144"
    source_id = "22222222-2222-4222-8222-222222222255"
    commit_sha = "c" * 40
    repo_dir = tmp_path / "dirty_guard"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("X = 1\n", encoding="utf-8")

    db = _SqliteAsyncDatabase(tmp_path / "dirty_guard.sqlite")
    try:
        pipeline = PipelineService(
            db,  # type: ignore[arg-type]
            data_dir=tmp_path / "data",
            allowed_roots=[tmp_path],
        )
        seeded = await _seed_legacy_py_only_state(
            db=db,
            pipeline=pipeline,
            corpus_id=corpus_id,
            source_id=source_id,
            snapshot_dir=repo_dir,
            py_rel_path="mod.py",
            commit_sha=commit_sha,
            origin_type="local",
            github_url=None,
            dirty=False,
        )

        dirty_mh = sha256_text("dirty-manifest-v1")
        dirty_sv = SourceVersion(
            id=source_version_id(source_id, dirty_mh),
            source_id=source_id,
            manifest_hash=dirty_mh,
            revision=commit_sha,
            dirty=True,
            files=[],
        )
        async with db.session() as session:
            await pipeline._persist_version(session, dirty_sv)
            dirty_rev = await pipeline._persist_source_revision(
                session, dirty_sv, revision_metadata={"origin_type": "local"}
            )
            await session.commit()
            assert dirty_rev.id != seeded["rev_legacy_id"]
            all_revs = list(
                (
                    await session.scalars(
                        select(SourceRevisionRow).where(SourceRevisionRow.source_id == source_id)
                    )
                ).all()
            )
            assert len(all_revs) == 2
    finally:
        db.dispose_sync()
